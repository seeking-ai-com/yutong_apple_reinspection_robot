#include "tensorrt_engine_base.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/imgproc.hpp>

#include <array>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <utility>

namespace xj {
namespace {

class TensorRtLogger final : public nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cerr << "Algo TensorRT " << message << '\n';
    }
  }
};

/** @brief 检查 CUDA 返回值并记录失败的操作。 */
bool CudaOk(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << "Algo CUDA " << operation << ": " << cudaGetErrorString(status)
            << '\n';
  return false;
}

struct DeviceDeleter {
  void operator()(void* buffer) const { CudaOk(cudaFree(buffer), "free"); }
};

struct StreamDeleter {
  void operator()(cudaStream_t stream) const {
    CudaOk(cudaStreamDestroy(stream), "destroy stream");
  }
};

}  // namespace

struct TensorrtEngineBase::Resources {
  std::unique_ptr<nvinfer1::IRuntime> runtime;  ///< 引擎运行时。
  std::unique_ptr<nvinfer1::ICudaEngine> engine;  ///< 反序列化后的引擎。
  std::unique_ptr<nvinfer1::IExecutionContext> context;  ///< 独立执行上下文。
  std::vector<std::unique_ptr<void, DeviceDeleter>> buffers;  ///< GPU 缓冲区。
  std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDeleter> stream;
  std::vector<void*> bindings;  ///< 传给 TensorRT 的非持有绑定指针。
  cv::Size input_size;  ///< 单瓦片输入尺寸。
  int input_index = -1;  ///< 输入绑定索引。
  std::vector<float> input;  ///< CPU 侧的 RGB CHW 输入。
  std::vector<int> output_indices;  ///< 输出头对应的绑定索引。
  std::vector<cv::Size> output_sizes;  ///< 各头概率图尺寸。
  std::vector<std::string> output_names;  ///< 各头的输出绑定名。
};

TensorrtEngineBase::TensorrtEngineBase() = default;
TensorrtEngineBase::~TensorrtEngineBase() = default;

bool TensorrtEngineBase::Load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }
  const auto length = file.tellg();
  if (length <= 0 || !file.seekg(0)) {
    return false;
  }
  std::vector<char> data(static_cast<std::size_t>(length));
  if (!file.read(data.data(), static_cast<std::streamsize>(data.size()))) {
    return false;
  }

  static TensorRtLogger logger;
  auto resources = std::make_unique<Resources>();
  resources->runtime.reset(nvinfer1::createInferRuntime(logger));
  if (!resources->runtime) {
    return false;
  }
  resources->engine.reset(
      resources->runtime->deserializeCudaEngine(data.data(), data.size()));
  if (!resources->engine || resources->engine->hasImplicitBatchDimension()) {
    return false;
  }
  resources->context.reset(resources->engine->createExecutionContext());
  if (!resources->context) {
    return false;
  }
  cudaStream_t stream = nullptr;
  if (!CudaOk(cudaStreamCreate(&stream), "create stream")) {
    return false;
  }
  resources->stream.reset(stream);

  const int binding_count = resources->engine->getNbBindings();
  for (int index = 0; index < binding_count; ++index) {
    const auto dims = resources->engine->getBindingDimensions(index);
    if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[2] <= 0 ||
        dims.d[3] <= 0 ||
        resources->engine->getBindingDataType(index) != nvinfer1::DataType::kFLOAT ||
        resources->engine->getBindingFormat(index) != nvinfer1::TensorFormat::kLINEAR ||
        resources->engine->getLocation(index) != nvinfer1::TensorLocation::kDEVICE ||
        resources->engine->isShapeBinding(index)) {
      std::cerr << "Algo SegFormer unsupported binding " << index << " in "
                << path << '\n';
      return false;
    }
    if (resources->engine->bindingIsInput(index)) {
      if (resources->input_index >= 0 || dims.d[1] != 3) {
        return false;
      }
      resources->input_index = index;
      resources->input_size = cv::Size(dims.d[3], dims.d[2]);
    } else {
      if (dims.d[1] != 1) {
        return false;
      }
      resources->output_indices.push_back(index);
      resources->output_sizes.emplace_back(dims.d[3], dims.d[2]);
      resources->output_names.emplace_back(resources->engine->getBindingName(index));
    }
    const auto count = static_cast<std::size_t>(dims.d[1]) * dims.d[2] * dims.d[3];
    void* buffer = nullptr;
    if (!CudaOk(cudaMalloc(&buffer, count * sizeof(float)), "allocate binding")) {
      return false;
    }
    resources->buffers.emplace_back(buffer);
    resources->bindings.push_back(buffer);
    if (index == resources->input_index) {
      resources->input.resize(count);
    }
  }
  if (resources->input_index < 0 || resources->output_names.empty()) {
    return false;
  }

  m_resources = std::move(resources);
  std::vector<cv::Mat> warmup;
  if (!Infer(cv::Mat::zeros(InputSize(), CV_8UC3), warmup)) {
    m_resources.reset();
    return false;
  }
  return true;
}

cv::Size TensorrtEngineBase::InputSize() const {
  return m_resources->input_size;
}

const std::vector<std::string>& TensorrtEngineBase::OutputNames() const {
  return m_resources->output_names;
}

bool TensorrtEngineBase::Infer(const cv::Mat& tile, std::vector<cv::Mat>& probabilities) {
  if (!m_resources || tile.size() != InputSize() ||
      (tile.type() != CV_8UC1 && tile.type() != CV_8UC3)) {
    return false;
  }
  auto& resources = *m_resources;
  cv::Mat rgb;
  cv::cvtColor(tile, rgb, tile.channels() == 1 ? cv::COLOR_GRAY2RGB : cv::COLOR_BGR2RGB);
  cv::Mat normalized;
  rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);
  cv::subtract(normalized, cv::Scalar(0.485, 0.456, 0.406), normalized);
  cv::divide(normalized, cv::Scalar(0.229, 0.224, 0.225), normalized);
  std::array<cv::Mat, 3> channels;
  const auto plane_size = resources.input.size() / channels.size();
  for (std::size_t channel = 0; channel < channels.size(); ++channel) {
    channels.at(channel) = cv::Mat(InputSize(), CV_32FC1,
                                   resources.input.data() + channel * plane_size);
  }
  cv::split(normalized, channels.data());
  if (!CudaOk(cudaMemcpy(resources.bindings.at(resources.input_index),
                         resources.input.data(),
                         resources.input.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "copy input") ||
      !resources.context->enqueueV2(resources.bindings.data(),
                                    resources.stream.get(), nullptr) ||
      !CudaOk(cudaStreamSynchronize(resources.stream.get()), "run inference")) {
    return false;
  }
  probabilities.clear();
  for (std::size_t head = 0; head < resources.output_indices.size(); ++head) {
    cv::Mat probability(resources.output_sizes.at(head), CV_32FC1);
    if (!CudaOk(cudaMemcpy(probability.ptr<float>(),
                           resources.bindings.at(resources.output_indices.at(head)),
                           probability.total() * sizeof(float), cudaMemcpyDeviceToHost),
                "copy probability")) {
      return false;
    }
    probabilities.push_back(std::move(probability));
  }
  return true;
}

}  // namespace xj
