#include "wordop_photo_stereo.h"

#include "mylib.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
constexpr int kImageCount = 4;
constexpr int kOutputCount = 7;
}

namespace wordop {

PhotometricStereoRunner::~PhotometricStereoRunner() {
    release();
}

PhotometricStereoOutputs PhotometricStereoRunner::run(
    const std::vector<cv::Mat>& input_images,
    const RunnerConfig& config) {
    prepare_inputs(input_images, config);
    const BufferCacheKey new_key = build_cache_key(config);
    if (buffers_initialized_ && is_same_cache_key(new_key, active_cache_key_)) {
        std::cout << "Reusing buffers." << std::endl;
    } else {
        if (buffers_initialized_) {
            release();
        }
        active_cache_key_ = new_key;
    }
    initialize_buffers(config);
    process(config);
    return map_outputs(output_images_);
}

std::vector<cv::Mat> PhotometricStereoRunner::splitImageByRowInterleaved(const cv::Mat& merge_image, int n) {
    if (merge_image.empty() || n <= 0) {
        return {};
    }

    const int src_h = merge_image.rows;
    const int src_w = merge_image.cols;
    const int type = merge_image.type();
    const int elem_size = merge_image.elemSize();
    const int small_h = (src_h + n - 1) / n;

    std::vector<cv::Mat> splits(n);
    for (int i = 0; i < n; ++i) {
        splits[i].create(small_h, src_w, type);
        splits[i].setTo(cv::Scalar::all(0));
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < small_h; ++j) {
            const int src_row_idx = i + j * n;
            if (src_row_idx >= src_h) {
                break;
            }
            const uchar* src_row_ptr = merge_image.ptr<uchar>(src_row_idx);
            uchar* dst_row_ptr = splits[i].ptr<uchar>(j);
            std::memcpy(dst_row_ptr, src_row_ptr, static_cast<size_t>(src_w) * elem_size);
        }
    }

    return splits;
}

void PhotometricStereoRunner::prepare_inputs(
    const std::vector<cv::Mat>& input_images,
    const RunnerConfig& config) {
    if (input_images.size() != 1 && input_images.size() != kImageCount) {
        throw std::runtime_error("Input image count must be 1 or 4.");
    }

    std::vector<cv::Mat> source_images;
    if (input_images.size() == 1) {
        cv::Mat merge_gray;
        if (input_images[0].empty()) {
            throw std::runtime_error("Input image is empty.");
        }
        if (input_images[0].type() == CV_8UC1) {
            merge_gray = input_images[0];
        } else {
            cv::cvtColor(input_images[0], merge_gray, cv::COLOR_BGR2GRAY);
        }
        source_images = splitImageByRowInterleaved(merge_gray, kImageCount);
        if (source_images.size() != kImageCount) {
            throw std::runtime_error("Failed to split merged input image into 4 images.");
        }
    } else {
        source_images = input_images;
    }

    input_images_.clear();
    input_images_.reserve(kImageCount);
    for (int i = 0; i < kImageCount; ++i) {
        if (source_images[i].empty()) {
            throw std::runtime_error("Input image is empty at index " + std::to_string(i));
        }
        cv::Mat gray;
        if (source_images[i].type() == CV_8UC1) {
            gray = source_images[i];
        } else {
            cv::cvtColor(source_images[i], gray, cv::COLOR_BGR2GRAY);
        }
        input_images_.push_back(gray);
    }

    const int original_width = input_images_.front().cols;
    const int original_height = input_images_.front().rows;
    const int new_width = original_width - (original_width % config.crop_alignment);
    const int new_height = original_height - (original_height % config.crop_alignment);

    if (new_width <= 0 || new_height <= 0) {
        throw std::runtime_error("Input image size must be at least one crop block.");
    }

    for (auto& image : input_images_) {
        if (image.cols != original_width || image.rows != original_height) {
            throw std::runtime_error("All input images must share the same resolution.");
        }
        image = image(cv::Rect(0, 0, new_width, new_height)).clone();
    }

    std::cout << "Prepared " << input_images_.size() << " images: "
              << new_width << "x" << new_height << std::endl;
}

PhotometricStereoRunner::BufferCacheKey PhotometricStereoRunner::build_cache_key(const RunnerConfig& config) const {
    if (input_images_.empty()) {
        throw std::runtime_error("Cannot build cache key without prepared input images.");
    }

    BufferCacheKey key;
    key.rows = input_images_.front().rows;
    key.cols = input_images_.front().cols;
    key.crop_alignment = config.crop_alignment;
    key.light_modes = {
        config.light_modes[0],
        config.light_modes[1],
        config.light_modes[2],
        config.light_modes[3]
    };
    return key;
}

bool PhotometricStereoRunner::is_same_cache_key(
    const BufferCacheKey& lhs,
    const BufferCacheKey& rhs) const {
    return lhs.rows == rhs.rows &&
           lhs.cols == rhs.cols &&
           lhs.crop_alignment == rhs.crop_alignment &&
           lhs.light_modes == rhs.light_modes;
}

void PhotometricStereoRunner::initialize_buffers(const RunnerConfig& config) {
    const cv::Mat& first = input_images_.front();
    if (!buffers_initialized_) {
        buffers_.rows = first.rows;
        buffers_.cols = first.cols;
        buffers_.elem_size = 1;
        buffers_.size = buffers_.rows * buffers_.cols;
        buffers_.bytes = buffers_.size * buffers_.elem_size;
        buffers_.m = buffers_.rows;
        buffers_.n = buffers_.cols;
        buffers_.row0 = buffers_.rows - (buffers_.rows % config.crop_alignment);
        buffers_.col0 = buffers_.cols - (buffers_.cols % config.crop_alignment);

        allocateHostMemory(&buffers_.datain, buffers_.bytes * kImageCount);
        allocateHostMemory(&buffers_.out_img, buffers_.bytes * 10);

        const size_t color_bytes = static_cast<size_t>(buffers_.rows) * buffers_.cols * 3;
        buffers_.allocated_memory = AllocateMemory(color_bytes);

        AllocateDeviceMemoryuchar(&buffers_.datacudain, buffers_.size * kImageCount * sizeof(uchar));
        AllocateDeviceMemoryfloat(&buffers_.device_data, buffers_.size * 8 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.device_data1, buffers_.size * 8 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.device_data2, buffers_.size * 8 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.device_data3, buffers_.size * 8 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.hgpu_uf, buffers_.size * 2 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.sub_vf, buffers_.size * 2 * sizeof(float));
        AllocateDeviceMemoryfloat(&buffers_.gpu_mat_l_ptr, buffers_.size * sizeof(float));
        AllocateDeviceMemoryuchar3(&buffers_.stereo_8uc, buffers_.size * sizeof(uchar3));
        AllocateDeviceMemoryfloat(&buffers_.stereo_gaussf, buffers_.size * sizeof(float) * 3);
        AllocateDeviceMemoryuchar(&buffers_.gpu_mat0_ptr, buffers_.size * 10 * sizeof(uchar));

        buffers_.light_matrix = new float[buffers_.l_rows * buffers_.l_cols];
        CalculateLH(
            config.light_modes[0],
            config.light_modes[1],
            config.light_modes[2],
            config.light_modes[3],
            buffers_.light_matrix);
        CalculateGH(buffers_.row0 / 2, buffers_.col0 / 2, buffers_.hgpu_uf, buffers_.sub_vf);

        fill_min_max(buffers_.min_max);
        buffers_initialized_ = true;
        std::cout << "Buffers initialized." << std::endl;
    }

    if (first.rows != buffers_.rows || first.cols != buffers_.cols) {
        throw std::runtime_error("Internal buffer shape mismatch.");
    }
    for (int i = 0; i < kImageCount; ++i) {
        std::memcpy(buffers_.datain + buffers_.size * i, input_images_[i].data, buffers_.bytes);
    }
}

void PhotometricStereoRunner::process(const RunnerConfig& config) {
    AllocatecudaMemcpy(buffers_.datacudain, buffers_.datain, buffers_.size * kImageCount);

    const auto load_start = std::chrono::high_resolution_clock::now();
    LoadImagE(
        buffers_.datain,
        buffers_.datacudain,
        buffers_.hgpu_uf,
        buffers_.sub_vf,
        buffers_.stereo_8uc,
        buffers_.stereo_gaussf,
        buffers_.cols,
        buffers_.rows,
        buffers_.out_img,
        buffers_.allocated_memory,
        buffers_.device_data,
        buffers_.device_data1,
        buffers_.device_data2,
        buffers_.device_data3,
        buffers_.gpu_mat0_ptr,
        buffers_.light_matrix,
        buffers_.filter_params,
        &buffers_.lt2,
        buffers_.usemask,
        buffers_.mode,
        buffers_.min_max,
        buffers_.op,
        buffers_.env_flag);
    const auto load_end = std::chrono::high_resolution_clock::now();
    std::cout << "LoadImagE time: "
              << std::chrono::duration<double, std::milli>(load_end - load_start).count()
              << " ms" << std::endl;

    output_images_ = wrap_output_images(
        buffers_.rows,
        buffers_.cols,
        buffers_.out_img,
        buffers_.allocated_memory);

    uchar* reflectance = output_images_[4].ptr();
    uchar* contrast_output = output_images_[6].ptr();

    const auto contrast_start = std::chrono::high_resolution_clock::now();
    contrast(
        config.brightness,
        config.contrast_gain,
        buffers_.m,
        buffers_.n,
        reflectance,
        contrast_output,
        buffers_.device_data);
    const auto contrast_end = std::chrono::high_resolution_clock::now();
    std::cout << "contrast time: "
              << std::chrono::duration<double, std::milli>(contrast_end - contrast_start).count()
              << " ms" << std::endl;

    const auto filter_start = std::chrono::high_resolution_clock::now();
    genshinfilter(
        contrast_output,
        buffers_.device_data2,
        output_images_[4].rows,
        output_images_[4].cols,
        config.filter_radius,
        config.filter_eps,
        buffers_.min_max,
        1);
    const auto filter_end = std::chrono::high_resolution_clock::now();
    std::cout << "genshinfilter time: "
              << std::chrono::duration<double, std::milli>(filter_end - filter_start).count()
              << " ms" << std::endl;
}

void PhotometricStereoRunner::release() {
    if (buffers_.datacudain) {
        CudaFreeMemory(buffers_.datacudain);
    }
    if (buffers_.device_data) {
        CudaFreeMemory(buffers_.device_data);
    }
    if (buffers_.device_data1) {
        CudaFreeMemory(buffers_.device_data1);
    }
    if (buffers_.device_data2) {
        CudaFreeMemory(buffers_.device_data2);
    }
    if (buffers_.device_data3) {
        CudaFreeMemory(buffers_.device_data3);
    }
    if (buffers_.hgpu_uf) {
        CudaFreeMemory(buffers_.hgpu_uf);
    }
    if (buffers_.sub_vf) {
        CudaFreeMemory(buffers_.sub_vf);
    }
    if (buffers_.gpu_mat_l_ptr) {
        CudaFreeMemory(buffers_.gpu_mat_l_ptr);
    }
    if (buffers_.stereo_8uc) {
        CudaFreeMemory(&buffers_.stereo_8uc);
    }
    if (buffers_.stereo_gaussf) {
        CudaFreeMemory(buffers_.stereo_gaussf);
    }
    if (buffers_.gpu_mat0_ptr) {
        CudaFreeMemory(buffers_.gpu_mat0_ptr);
    }
    if (buffers_.allocated_memory) {
        freeHostMemory(buffers_.allocated_memory);
    }
    if (buffers_.out_img) {
        freeHostMemory(buffers_.out_img);
    }
    if (buffers_.datain) {
        freeHostMemory(buffers_.datain);
    }
    if (buffers_.light_matrix) {
        delete[] buffers_.light_matrix;
    }

    buffers_ = Buffers{};
    active_cache_key_ = BufferCacheKey{};
    buffers_initialized_ = false;
    input_images_.clear();
    output_images_.clear();
}

std::vector<cv::Mat> PhotometricStereoRunner::wrap_output_images(
    int rows,
    int cols,
    unsigned char* out_img,
    unsigned char* color_output) {
    std::vector<cv::Mat> outputs(kOutputCount);
    for (int i = 0; i < kOutputCount; ++i) {
        if (i == 2) {
            outputs[i] = cv::Mat(rows, cols, CV_8UC3, color_output).clone();
        } else {
            outputs[i] = cv::Mat(rows, cols, CV_8UC1, out_img + rows * cols * i).clone();
        }
    }
    return outputs;
}

PhotometricStereoOutputs PhotometricStereoRunner::map_outputs(const std::vector<cv::Mat>& raw_outputs) {
    if (raw_outputs.size() != kOutputCount) {
        throw std::runtime_error("Unexpected output image count: " + std::to_string(raw_outputs.size()));
    }

    PhotometricStereoOutputs outputs;
    outputs.dst0 = raw_outputs[0];
    outputs.dst1 = raw_outputs[1];
    outputs.dst2_color = raw_outputs[2];
    outputs.dst3 = raw_outputs[3];
    outputs.dst4_reflectance = raw_outputs[4];
    outputs.dst5 = raw_outputs[5];
    outputs.contrast_output = raw_outputs[6];
    return outputs;
}

void PhotometricStereoRunner::fill_min_max(double (&min_max)[18]) {
    min_max[0] = -0.480865;
    min_max[1] = 0.480865;
    min_max[2] = -0.480865;
    min_max[3] = 0.480865;
    min_max[4] = 0.0;
    min_max[5] = 1.0;
    min_max[6] = 0.0608749;
    min_max[7] = -0.1306;
    min_max[8] = 0.206904;
    min_max[9] = -0.212625;
    min_max[10] = 0.237893;
    min_max[11] = -0.25468;
    min_max[12] = 1.08554;
    min_max[13] = 0.29601;
    min_max[14] = 1270.0;
    min_max[15] = 0.0;
    min_max[16] = 0.995956;
    min_max[17] = 0.0176023;
}

}  // namespace wordop
