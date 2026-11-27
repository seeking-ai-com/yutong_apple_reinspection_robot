#include "tensorrt_engine_base.h"
#include <utility>


using namespace std;
using namespace cv;
using namespace boost::property_tree::json_parser;
using namespace boost::property_tree;
#define INPUT_INDEX 0
#define OUTPUT_INDEX 1

void getFiles(string path, vector<string>& files)  
{
    DIR *pDir;
    struct dirent* ptr;
    if(!(pDir = opendir(path.c_str())))
    {
        cout << "Folder doesn't Exist!" << endl;
    }
    while((ptr = readdir(pDir))!=0)
    {
        if(strcmp(ptr->d_name, ".")!=0 && strcmp(ptr->d_name, "..")!=0)
        {
            files.push_back(path + "/" + ptr->d_name);
        }
    } 
}

namespace xj
{
template <typename _T>
shared_ptr<_T> make_nvshared(_T *ptr)
{
    return shared_ptr<_T>(ptr, [](_T *p)
                          { p->destroy(); });
}

#define CHECK(status)                                          \
    do                                                         \
    {                                                          \
        auto ret = (status);                                   \
        if (ret != 0)                                          \
        {                                                      \
            std::cerr << "Cuda failure: " << ret << std::endl; \
            abort();                                           \
        }                                                      \
    } while (0)


class LoggerNV : public nvinfer1::ILogger
{
public:
    static LoggerNV &instance()
    {
        static LoggerNV instance;
        return instance;
    }

private:
    LoggerNV() {}
    virtual ~LoggerNV() {}

    using Severity = nvinfer1::ILogger::Severity;
    void log(Severity severity, const char *msg) noexcept override
    {
        // suppress info-level messages
        if (severity <= Severity::kWARNING)
        {
            //cout << msg << endl;
        }
    }
};

vector<unsigned char> load_file(const string &file)
{
    vector<uint8_t> data;
    ifstream in(file, ios::in | ios::binary);
    if (!in.is_open())
    {
        return data;
    }

    in.seekg(0, ios::end);
    size_t length = in.tellg();
    if (length > 0)
    {
        in.seekg(0, ios::beg);
        data.resize(length);
        in.read((char *)&data[0], length);
    }
    in.close();

    return data;
}

TensorrtEngineBase::TensorrtEngineBase() : 
                    m_runtime(nullptr),
                    m_engine(nullptr),
                    m_context(nullptr)       
{
}

TensorrtEngineBase::~TensorrtEngineBase()
{
    // m_preProcessGpu->cudaStreamDestroy(m_stream);
    // cudaEventDestroy(m_event);
    for (int i = 0; i < 2; i++)
    {
        if(m_buffers[i]){free(m_buffers[i]);}
        if(m_gpu_buffers[i]){CHECK(cudaFree(m_gpu_buffers[i]));}
        if(m_det_buffers[i]){CHECK(cudaFree(m_det_buffers[i]));}
    }
    //std::cout<<"enginebase release"<<std::endl;
}

void TensorrtEngineBase::argmaxChannel(float *pData, int w, int h, int c, Mat &resImage)
{
    resImage = Mat::zeros(h, w, CV_8UC1);
    for(int i = 0; i < h; i++)
    {
        for(int j = 0; j < w; j++)
        {
            int maxId = 0;
            float maxValue = -1000000.0;
            for(int k=0;k<c;k++)
            {
                float value = pData[k * h * w + i * w + j];
                if(value > maxValue)
                {
                    maxId = k;
                    maxValue = value;
                }
            }
            resImage.at<uchar>(i, j) = maxId;
        }
    }
}

bool TensorrtEngineBase::loadSegModel()
{
    // step1: set gpu device No.
    cudaSetDevice(0);

    // step2:load file
    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        //cout << "engine model is empty!!!" << endl;
        return false;
    }

    // step3:deserialize the engine
    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    m_context.reset(m_engine->createExecutionContext());

    // step4:创建流
    CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));

    // step5:申请输入内存和显存
    m_input_size = m_input_w * m_input_h * m_input_c * m_maxBatchSize * sizeof(float);
    m_buffers[INPUT_INDEX] = (float *)malloc(m_input_size);
    CHECK(cudaMalloc(&m_gpu_buffers[INPUT_INDEX], m_input_size));

    // step6:申请输出内存和显存
    m_output_size = m_output_w * m_output_h * m_output_c *  m_maxBatchSize * sizeof(float);
    m_buffers[OUTPUT_INDEX] = (float *)malloc(m_output_size);
    CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));
    //cout << "warming infer!:" << endl;

    // step7:推理预热
    Mat image = Mat::zeros(Size(m_input_h, m_input_w), CV_8UC3);
    inferenceSeg({image});

    return true;
}

bool TensorrtEngineBase::loadDetModel2()
{
    // step1: set gpu device No.
    cudaSetDevice(0);

    // step2:load file
    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        //cout << "engine model is empty!!!" << endl;
        return false;
    }

    // step3:deserialize the engine
    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    m_context.reset(m_engine->createExecutionContext());

    // step4:创建流
    CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));

    // step5:申请输入内存和显存
    m_input_size = m_input_w * m_input_h * m_input_c * m_maxBatchSize * sizeof(float);
    m_buffers[INPUT_INDEX] = (float *)malloc(m_input_size);
    CHECK(cudaMalloc(&m_gpu_buffers[INPUT_INDEX], m_input_size));

    // step6:申请输出内存和显存
    m_output_size = kOutputSize * m_maxBatchSize * sizeof(float);
    m_buffers[OUTPUT_INDEX] = (float *)malloc(m_output_size);
    CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));
    m_buffers[OUTPUT_INDEX] = new float[m_maxBatchSize * kOutputSize];
    //cout << "warming infer!:" << endl;

    // step7:推理预热
    Mat image = Mat::zeros(Size(m_input_h, m_input_w), CV_8UC3);
    inferenceDet({image});

    return true;
}

bool TensorrtEngineBase::loadDetModel()
{
    cudaSetDevice(0);
    deserialize_engine();
    cudaDeviceSynchronize();
    CUDA_CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));
    m_preProcessGpu=make_shared<PreProcessGpu>(m_MaxInputImageSize);
    // cuda_preprocess_init(m_MaxInputImageSize); 
    prepare_buffers();
    return true;
}

bool TensorrtEngineBase::loadClsModel()
{
    // step1: set gpu device No.
    cudaSetDevice(0);

    // step2:load file
    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        //cout << "engine model is empty!!!" << endl;
        return false;
    }

    // step3:deserialize the engine
    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    m_context.reset(m_engine->createExecutionContext());

    // step4:创建流
    CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));

    // step5:申请输入内存和显存
    m_input_size = m_input_w * m_input_h * m_input_c * m_maxBatchSize * sizeof(float);
    m_buffers[INPUT_INDEX] = (float *)malloc(m_input_size);
    CHECK(cudaMalloc(&m_gpu_buffers[INPUT_INDEX], m_input_size));

    // step6:申请输出内存和显存
    m_output_size = m_numCategory * m_maxBatchSize * sizeof(float);
    m_buffers[OUTPUT_INDEX] = (float *)malloc(m_output_size);
    CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));

    // step7:推理预热
    Mat image = Mat::zeros(Size(m_input_h, m_input_w), CV_8UC3);
    inferenceCls({image});

    return true;
}

bool TensorrtEngineBase::loadEmbModel()
{
    // step1: set gpu device No.
    cudaSetDevice(0);

    // step2:load file
    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        cout << "engine model is empty!!!" << endl;
        return false;
    }

    // step3:deserialize the engine
    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    m_context.reset(m_engine->createExecutionContext());

    // step4:创建流
    CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));

    // step5:申请输入内存和显存
    m_input_size = m_input_w * m_input_h * m_input_c * m_maxBatchSize * sizeof(float);
    m_buffers[INPUT_INDEX] = (float *)malloc(m_input_size);
    CHECK(cudaMalloc(&m_gpu_buffers[INPUT_INDEX], m_input_size));

    // step6:申请输出内存和显存
    m_output_size = m_numCategory * m_maxBatchSize * sizeof(float);
    m_buffers[OUTPUT_INDEX] = (float *)malloc(m_output_size);
    CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));

    // step7:推理预热
    Mat image = Mat::zeros(Size(m_input_h, m_input_w), CV_8UC3);
    inferenceEmb({image});

    return reloadEmbTemplates(m_json_path);
}

bool TensorrtEngineBase::reloadEmbTemplates(const string& jsonPath)
{
    try
    {
        auto templateVec = loadTemplateVec(jsonPath);
        m_templateVec = std::move(templateVec);
        m_json_path = jsonPath;
    }
    catch(const std::exception& e)
    {
        cout << "failed to load embedding templates from " << jsonPath << ": " << e.what() << endl;
        return false;
    }

    return true;
}

bool TensorrtEngineBase::loadYolo8Model()
{
    // step1: set gpu device No.
    cudaSetDevice(0);

    // step2:load file
    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        //cout << "engine model is empty!!!" << endl;
        return false;
    }

    // step3:deserialize the engine
    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    m_context.reset(m_engine->createExecutionContext());

    // step4:创建流
    CHECK(cudaStreamCreate(&m_stream));
    // CUDA_CHECK(cudaEventCreate(&m_event));

    // step5:申请输入内存和显存
    m_input_size = m_input_w * m_input_h * m_input_c * m_maxBatchSize * sizeof(float);
    m_buffers[INPUT_INDEX] = (float *)malloc(m_input_size);
    CHECK(cudaMalloc(&m_gpu_buffers[INPUT_INDEX], m_input_size));

    // step6:申请输出内存和显存
    // m_output_size = m_numCategory * m_maxBatchSize * 5 * (m_input_h*m_input_w/1024+m_input_w*m_input_h/64) * sizeof(float);
    const size_t legacyOutputBytes = static_cast<size_t>(m_numCategory) * m_maxBatchSize * 5 * kMaxNumOutputBbox * sizeof(float);
    nvinfer1::Dims outputDimensions = m_engine->getBindingDimensions(OUTPUT_INDEX);
    size_t engineOutputVolume = 1;
    for(int index = 0; index < outputDimensions.nbDims; ++index)
    {
        int dimension = outputDimensions.d[index];
        if(dimension < 0)
        {
            dimension = index == 0 ? m_maxBatchSize : 1;
        }
        engineOutputVolume *= static_cast<size_t>(dimension);
    }
    const size_t engineOutputBytes = engineOutputVolume * sizeof(float);
    m_output_size = static_cast<int>(std::max(legacyOutputBytes, engineOutputBytes));
    m_buffers[OUTPUT_INDEX] = (float *)malloc(m_output_size);
    CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));
    // m_buffers[OUTPUT_INDEX] = new float[m_maxBatchSize * kOutputSize];
    //cout << "warming infer!:" << endl;

    // step7:推理预热
    Mat image = Mat::zeros(Size(m_input_h, m_input_w), CV_8UC3);
    inferenceYolo8({image});

    return true;
}

void TensorrtEngineBase::setClsParameters(std::string modelPath, const int numCategory, const int inputWidth, const int inputHeight, const int inputChannel, const int maxBatchSize)
{
    m_sModelPath = modelPath;
    m_numCategory = numCategory;
    m_input_w = inputWidth;
    m_input_h = inputHeight;
    m_input_c = inputChannel;
    m_maxBatchSize = maxBatchSize;
}

void TensorrtEngineBase::setEmbParameters(std::string modelPath, const int numCategory, const int inputWidth, const int inputHeight, const int inputChannel, const int maxBatchSize, string jsonPath)
{
    m_sModelPath = modelPath;
    m_numCategory = numCategory;
    m_input_w = inputWidth;
    m_input_h = inputHeight;
    m_input_c = inputChannel;
    m_maxBatchSize = maxBatchSize;
    m_json_path = jsonPath;
}

void TensorrtEngineBase::setSegParameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel, const int outputWidth, const int outputHeight, const int outputChannel, const int maxBatchSize)
{
    m_sModelPath = modelPath;
    m_input_w = inputWidth;
    m_input_h = inputHeight;
    m_input_c = inputChannel;
    m_maxBatchSize = maxBatchSize;
    m_output_w = outputWidth;
    m_output_h = outputHeight;
    m_output_c = outputChannel;
}

void TensorrtEngineBase::setDetParameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel, const int inputBatch, const float NmsThresh, const float ConfThresh)
{
    m_sModelPath = modelPath;
    m_input_w = inputWidth;
    m_input_h = inputHeight;
    m_input_c = inputChannel;
    m_maxBatchSize = inputBatch;
    m_NmsThresh = NmsThresh;
    m_ConfThresh = ConfThresh;
    m_MaxInputImageSize = m_input_w * m_input_h * m_maxBatchSize;
}

void TensorrtEngineBase::setYolo8Parameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel, const int numCategory, const int inputBatch, const float NmsThresh, const float ConfThresh)
{
    m_sModelPath = modelPath;
    m_input_w = inputWidth;
    m_input_h = inputHeight;
    m_input_c = inputChannel;
    m_maxBatchSize = inputBatch;
    m_NmsThresh = NmsThresh;
    m_ConfThresh = ConfThresh;
    m_numCategory = numCategory;
    m_MaxInputImageSize = m_input_w * m_input_h * m_maxBatchSize;
}

void TensorrtEngineBase::setYolo8Thresholds(const float NmsThresh, const float ConfThresh)
{
    m_NmsThresh = NmsThresh;
    m_ConfThresh = ConfThresh;
}

void TensorrtEngineBase::normalizeImage(const Mat &srcImg, Mat &dstImg)
{
    // step1:缩放到模型输入尺寸
    resize(srcImg, dstImg, Size(m_input_w, m_input_h));
    // step2:BGR转RGB
    cvtColor(dstImg, dstImg, COLOR_BGR2RGB);
    // step3:归一化到0-1
    dstImg.convertTo(dstImg, CV_32FC3, 1.0);
    dstImg = dstImg / 255.0;
    // step4:减去均值
    subtract(dstImg, Scalar(0.485, 0.456, 0.406), dstImg);
    // step5:除以方差
    divide(dstImg, Scalar(0.229, 0.224, 0.225), dstImg);
}

bool TensorrtEngineBase::inferenceSeg(const vector<Mat> &vBatchImage)
{
    const int batch_size = vBatchImage.size();
    if (batch_size == 0)
    {
        //cout << "no images input!!!" << endl;
        return false;
    }

    // step1:对图像进行前处理，并将图像拷贝到指针cpu数组m_buffers[0]当中
    for (size_t i = 0; i < vBatchImage.size(); ++i)
    {
        Mat inputImg;
        normalizeImage(vBatchImage[i], inputImg);
        vector<Mat> chw;
        for (size_t j = 0; j < m_input_c; ++j)
        {
            chw.emplace_back(cv::Mat(Size(m_input_w, m_input_h), CV_32FC1, (float *)m_buffers[INPUT_INDEX] + (j + i * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImg, chw);
    }
    m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batch_size, m_input_c, m_input_h, m_input_w));
    // step2:从内存到显存, 从CPU到GPU, 将输入数据拷贝到显存
    CHECK(cudaMemcpyAsync(m_gpu_buffers[INPUT_INDEX],
                          m_buffers[INPUT_INDEX],
                          batch_size*m_input_c*m_input_h*m_input_w*sizeof(float),
                          cudaMemcpyHostToDevice, m_stream));

    // step3:推理
    // m_context->enqueue(1, m_gpu_buffers, m_stream, nullptr);
    m_context->enqueueV2(m_gpu_buffers, m_stream, nullptr);

    // step4:显存拷贝到内存
    CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
                          m_gpu_buffers[OUTPUT_INDEX],
                          batch_size*m_output_c*m_output_h*m_output_w*sizeof(float),
                          cudaMemcpyDeviceToHost, m_stream));

    // step5:这个是为了同步不同的流
    cudaStreamSynchronize(m_stream);

    return true;
}

bool TensorrtEngineBase::inferenceCls(const vector<Mat> &vBatchImage)
{
    const int batch_size = vBatchImage.size();
    if (batch_size == 0)
    {
        //cout << "no images input!!!" << endl;
        return false;
    }

    // step1:对图像进行前处理，并将图像拷贝到指针cpu数组m_buffers[0]当中
    for (size_t i = 0; i < vBatchImage.size(); ++i)
    {
        Mat inputImg;
        normalizeImage(vBatchImage[i], inputImg);
        vector<Mat> chw;
        for (size_t j = 0; j < m_input_c; ++j)
        {
            chw.emplace_back(cv::Mat(Size(m_input_w, m_input_h), CV_32FC1, (float *)m_buffers[INPUT_INDEX] + (j + i * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImg, chw);
    }
    m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batch_size, m_input_c, m_input_h, m_input_w));
    // step2:从内存到显存, 从CPU到GPU, 将输入数据拷贝到显存
    CHECK(cudaMemcpyAsync(m_gpu_buffers[INPUT_INDEX],
                          m_buffers[INPUT_INDEX],
                          batch_size*m_input_c*m_input_h*m_input_w*sizeof(float),
                          cudaMemcpyHostToDevice, m_stream));

    // step3:推理
    // m_context->enqueue(1, m_gpu_buffers, m_stream, nullptr);
    m_context->enqueueV2(m_gpu_buffers, m_stream, nullptr);

    // step4:显存拷贝到内存
    CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
                          m_gpu_buffers[OUTPUT_INDEX],
                          batch_size*m_numCategory*sizeof(float),
                          cudaMemcpyDeviceToHost, m_stream));

    // step5:这个是为了同步不同的流
    cudaStreamSynchronize(m_stream);

    return true;
}

bool TensorrtEngineBase::inferenceEmb(const vector<Mat> &vBatchImage)
{
    const int batch_size = vBatchImage.size();
    if (batch_size == 0)
    {
        cout << "no images input!!!" << endl;
        return false;
    }

    // step1:对图像进行前处理，并将图像拷贝到指针cpu数组m_buffers[0]当中
    for (size_t i = 0; i < vBatchImage.size(); ++i)
    {
        Mat inputImg;
        normalizeImage(vBatchImage[i], inputImg);
        vector<Mat> chw;
        for (size_t j = 0; j < m_input_c; ++j)
        {
            chw.emplace_back(cv::Mat(Size(m_input_w, m_input_h), CV_32FC1, (float *)m_buffers[INPUT_INDEX] + (j + i * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImg, chw);
    }
    m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batch_size, m_input_c, m_input_h, m_input_w));
    // step2:从内存到显存, 从CPU到GPU, 将输入数据拷贝到显存
    CHECK(cudaMemcpyAsync(m_gpu_buffers[INPUT_INDEX],
                          m_buffers[INPUT_INDEX],
                          batch_size*m_input_c*m_input_h*m_input_w*sizeof(float),
                          cudaMemcpyHostToDevice, m_stream));

    // step3:推理
    // m_context->enqueue(1, m_gpu_buffers, m_stream, nullptr);
    m_context->enqueueV2(m_gpu_buffers, m_stream, nullptr);

    // step4:显存拷贝到内存
    CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
                          m_gpu_buffers[OUTPUT_INDEX],
                          batch_size*m_numCategory*sizeof(float),
                          cudaMemcpyDeviceToHost, m_stream));

    // step5:这个是为了同步不同的流
    cudaStreamSynchronize(m_stream);

    return true;
}

bool TensorrtEngineBase::inferenceDet(const vector<Mat> &vBatchImage)
{
    const int batch_size = vBatchImage.size();
    if (batch_size == 0)
    {
        //cout << "no images input!!!" << endl;
        return false;
    }

    // step1:对图像进行前处理，并将图像拷贝到指针cpu数组m_buffers[0]当中
    auto t1 = chrono::high_resolution_clock::now();
    for (size_t i = 0; i < vBatchImage.size(); ++i)
    {
        Mat inputImg;
        // step1:缩放到模型输入尺寸
        resize(vBatchImage[i], inputImg, Size(m_input_w, m_input_h));
        // step2:BGR转RGB
        cvtColor(inputImg, inputImg, COLOR_BGR2RGB);
        // step3:归一化到0-1
        inputImg.convertTo(inputImg, CV_32FC3, 1.0);
        inputImg = inputImg / 255.0;

        vector<Mat> chw;
        for (size_t j = 0; j < m_input_c; ++j)
        {
            chw.emplace_back(cv::Mat(Size(m_input_w, m_input_h), CV_32FC1, (float *)m_buffers[INPUT_INDEX] + (j + i * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImg, chw);
    }
    m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batch_size, m_input_c, m_input_h, m_input_w));

    auto t2 = chrono::high_resolution_clock::now();

    // step2:从内存到显存, 从CPU到GPU, 将输入数据拷贝到显存
    CHECK(cudaMemcpyAsync(m_gpu_buffers[INPUT_INDEX],
                          m_buffers[INPUT_INDEX],
                          batch_size*m_input_c*m_input_h*m_input_w*sizeof(float),
                          cudaMemcpyHostToDevice, m_stream));

    // step3:推理
    auto t3 = chrono::high_resolution_clock::now();
    m_context->enqueue(batch_size, m_gpu_buffers, m_stream, nullptr);
    auto t4 = chrono::high_resolution_clock::now();

    // step4:显存拷贝到内存
    CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
                          m_gpu_buffers[OUTPUT_INDEX],
                          batch_size*kOutputSize*sizeof(float),
                          cudaMemcpyDeviceToHost, m_stream));
    auto t5 = chrono::high_resolution_clock::now();

    // step5:这个是为了同步不同的流
    cudaStreamSynchronize(m_stream);

    return true;
}

bool TensorrtEngineBase::inferenceYolo8(const vector<Mat> &vBatchImage)
{
    const int batch_size = vBatchImage.size();
    if (batch_size == 0)
    {
        cout << "no images input!!!" << endl;
        return false;
    }

    // step1:对图像进行前处理，并将图像拷贝到指针cpu数组m_buffers[0]当中
    auto t1 = chrono::high_resolution_clock::now();
    for (size_t i = 0; i < vBatchImage.size(); ++i)
    {
        Mat inputImg;
        // step1:缩放到模型输入尺寸
        resize(vBatchImage[i], inputImg, Size(m_input_w, m_input_h));
        // step2:BGR转RGB
        cvtColor(inputImg, inputImg, COLOR_BGR2RGB);
        // step3:归一化到0-1
        inputImg.convertTo(inputImg, CV_32FC3, 1.0);
        inputImg = inputImg / 255.0;

        vector<Mat> chw;
        for (size_t j = 0; j < m_input_c; ++j)
        {
            chw.emplace_back(cv::Mat(Size(m_input_w, m_input_h), CV_32FC1, (float *)m_buffers[INPUT_INDEX] + (j + i * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImg, chw);
    }
    auto t2 = chrono::high_resolution_clock::now();
    m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batch_size, m_input_c, m_input_h, m_input_w));

    // step2:从内存到显存, 从CPU到GPU, 将输入数据拷贝到显存
    CHECK(cudaMemcpyAsync(m_gpu_buffers[INPUT_INDEX],
                          m_buffers[INPUT_INDEX],
                          batch_size*m_input_c*m_input_h*m_input_w*sizeof(float),
                          cudaMemcpyHostToDevice, m_stream));

    // step3:推理
    auto t3 = chrono::high_resolution_clock::now();
    m_context->enqueue(batch_size, m_gpu_buffers, m_stream, nullptr);
    auto t4 = chrono::high_resolution_clock::now();

    // step4:显存拷贝到内存
    CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
                          m_gpu_buffers[OUTPUT_INDEX],
                          batch_size * m_numCategory * 5 * kMaxNumOutputBbox *sizeof(float),
                          cudaMemcpyDeviceToHost, m_stream));
    // CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX],
    //                       m_gpu_buffers[OUTPUT_INDEX],
    //                       batch_size * m_numCategory * 5 * (m_input_h*m_input_w/1024+m_input_w*m_input_h/64) *sizeof(float),
    //                       cudaMemcpyDeviceToHost, m_stream));
    auto t5 = chrono::high_resolution_clock::now();

    // step5:这个是为了同步不同的流
    cudaStreamSynchronize(m_stream);

    return true;
}

bool TensorrtEngineBase::inferenceYolo8Raw(const vector<Mat> &vBatchImage)
{
    const int batchSize = static_cast<int>(vBatchImage.size());
    if(batchSize == 0)
    {
        return false;
    }

    for(size_t imageIndex = 0; imageIndex < vBatchImage.size(); ++imageIndex)
    {
        Mat inputImage;
        resize(vBatchImage[imageIndex], inputImage, Size(m_input_w, m_input_h));
        cvtColor(inputImage, inputImage, COLOR_BGR2RGB);
        inputImage.convertTo(inputImage, CV_32FC3, 1.0 / 255.0);

        vector<Mat> channels;
        for(int channel = 0; channel < m_input_c; ++channel)
        {
            channels.emplace_back(Mat(
                Size(m_input_w, m_input_h),
                CV_32FC1,
                m_buffers[INPUT_INDEX] + (channel + imageIndex * m_input_c) * m_input_w * m_input_h));
        }
        split(inputImage, channels);
    }

    if(!m_context->setBindingDimensions(INPUT_INDEX, nvinfer1::Dims4(batchSize, m_input_c, m_input_h, m_input_w)))
    {
        return false;
    }
    const nvinfer1::Dims outputDimensions = m_context->getBindingDimensions(OUTPUT_INDEX);
    if(outputDimensions.nbDims < 3)
    {
        return false;
    }
    size_t outputBytes = sizeof(float);
    for(int index = 0; index < outputDimensions.nbDims; ++index)
    {
        if(outputDimensions.d[index] < 0)
        {
            return false;
        }
        outputBytes *= static_cast<size_t>(outputDimensions.d[index]);
    }

    if(outputBytes > static_cast<size_t>(m_output_size))
    {
        free(m_buffers[OUTPUT_INDEX]);
        CHECK(cudaFree(m_gpu_buffers[OUTPUT_INDEX]));
        m_output_size = static_cast<int>(outputBytes);
        m_buffers[OUTPUT_INDEX] = static_cast<float *>(malloc(m_output_size));
        CHECK(cudaMalloc(&m_gpu_buffers[OUTPUT_INDEX], m_output_size));
    }

    CHECK(cudaMemcpyAsync(
        m_gpu_buffers[INPUT_INDEX],
        m_buffers[INPUT_INDEX],
        batchSize * m_input_c * m_input_h * m_input_w * sizeof(float),
        cudaMemcpyHostToDevice,
        m_stream));
    if(!m_context->enqueue(batchSize, m_gpu_buffers, m_stream, nullptr))
    {
        return false;
    }
    CHECK(cudaMemcpyAsync(
        m_buffers[OUTPUT_INDEX],
        m_gpu_buffers[OUTPUT_INDEX],
        outputBytes,
        cudaMemcpyDeviceToHost,
        m_stream));
    cudaStreamSynchronize(m_stream);
    return true;
}

bool TensorrtEngineBase::getSegmentResult(const vector<Mat> &vBatchImage, vector<vector<Mat>> &vMaskImage, vector<int> maskIndex)
{
    // step1: inference
    if (!inferenceSeg(vBatchImage))
    {
        //cout << "tensorrt dl inference failed!!!" << endl;
        return false;
    }

    // step2: post-process
    float *pOutput = (float*)m_buffers[OUTPUT_INDEX];
    vector<Mat> vMaskImage_;
    for (int i = 0; i < vBatchImage.size(); ++i)
    {
        float *pData = pOutput + i * m_output_c * m_output_h * m_output_w;
        Mat maskImg;
        argmaxChannel(pData, m_output_w, m_output_h, m_output_c, maskImg);
        Mat resultMask;
        for(int j=0; j<maskIndex.size();++j)
        {
            inRange(maskImg, vector<int>({maskIndex[j]}), vector<int>({maskIndex[j]}), resultMask);
            resize(resultMask, resultMask, vBatchImage[i].size());
            vMaskImage_.emplace_back(resultMask);
        }
        vMaskImage.emplace_back(vMaskImage_);
        vMaskImage_.clear();
    }

    return vMaskImage.size() == vBatchImage.size();
}

bool TensorrtEngineBase::getClassifyResult(const vector<Mat> &vBatchImage, vector<int> &vResult, vector<float> &vConfidence, float confidenceThresh)
{
    // step1: inference
    if (!inferenceCls(vBatchImage))
    {
        //cout << "tensorrt dl inference failed!!!" << endl;
        return false;
    }

    // step2: post-process
    for (int i = 0; i < vBatchImage.size(); ++i)
    {
        float max_score = *(m_buffers[OUTPUT_INDEX] + i*m_numCategory);
        int label = 0;
        float good_confidence = *(m_buffers[OUTPUT_INDEX] + i*m_numCategory);
        if(good_confidence >= confidenceThresh)
        {
            label = 0;
            vResult.push_back(label);
            vConfidence.push_back(good_confidence);
            continue;
        }
        else if(m_numCategory==2)
        {
            label = 1;
            vResult.push_back(label);
            vConfidence.push_back(1-good_confidence);
            continue;
        }
        for(int j=0;j<m_numCategory;++j)
        {
            float confidence = *(m_buffers[OUTPUT_INDEX] + i*m_numCategory+j);
            if(confidence > max_score)
            {
                max_score = confidence;
                label = j;
            }
        }
        vConfidence.push_back(max_score);
        vResult.push_back(label);
    }

    return vBatchImage.size() == vResult.size();
}

bool TensorrtEngineBase::getEmbeddingResult(const vector<Mat> &vBatchImage, vector<int> &vResult, vector<string> &vResultLabel)
{
    // step1: inference
    if (!inferenceEmb(vBatchImage))
    {
        cout << "tensorrt dl inference failed!!!" << endl;
        return false;
    }

    // step2: post-process
    float *pOutput = (float*)m_buffers[OUTPUT_INDEX];
    for(int i = 0; i < vBatchImage.size(); ++i)
    {
        float minDistance = FLT_MAX;
        float *pData = pOutput + i * m_numCategory;
        int label = 0;
        string label2;
        Mat resultMat(1, m_numCategory, CV_32FC1, pData);
        int j = 0;
        for(auto e:m_templateVec)
        {

            float distance = getDistance(resultMat, e.second);
            // cout << j << " distance:" << distance << endl;
            if(distance < minDistance)
            {
                minDistance = distance;
                label = j;
                label2 = e.first;
            }
            j += 1;
        }
        vResult.push_back(label);
        vResultLabel.push_back(label2);
        cout << i << " label: " << label2 << " minDistance: " << minDistance << endl;
    }
    return vBatchImage.size() == vResult.size();
}

bool TensorrtEngineBase::getYolo8Result(const vector<Mat>& vBatchImage, vector<vector<Detection>> &vResult)
{
    vResult.clear();
  
    // Run inference
    inferenceYolo8(vBatchImage);
    yolov8_nms(vBatchImage.size(), vResult, m_ConfThresh, m_NmsThresh);

    return true;
}

bool TensorrtEngineBase::getYolo8RawResult(const vector<Mat>& vBatchImage, vector<vector<Detection>> &vResult)
{
    vResult.clear();
    if(!inferenceYolo8Raw(vBatchImage))
    {
        return false;
    }
    yolov8_raw_nms(vBatchImage, vResult, m_ConfThresh, m_NmsThresh);
    return vResult.size() == vBatchImage.size();
}

cv::Rect TensorrtEngineBase::get_rect(cv::Mat& img, float bbox[4]) 
{
  float l, r, t, b;
  float r_w = m_input_w / (img.cols * 1.0);
  float r_h = m_input_h / (img.rows * 1.0);
  if (r_h > r_w) {
    l = bbox[0] - bbox[2] / 2.f;
    r = bbox[0] + bbox[2] / 2.f;
    t = bbox[1] - bbox[3] / 2.f - (m_input_h - r_w * img.rows) / 2;
    b = bbox[1] + bbox[3] / 2.f - (m_input_h - r_w * img.rows) / 2;
    l = l / r_w;
    r = r / r_w;
    t = t / r_w;
    b = b / r_w;
    } 
  else {
    l = bbox[0] - bbox[2] / 2.f - (m_input_w - r_h * img.cols) / 2;
    r = bbox[0] + bbox[2] / 2.f - (m_input_w - r_h * img.cols) / 2;
    t = bbox[1] - bbox[3] / 2.f;
    b = bbox[1] + bbox[3] / 2.f;
    l = l / r_h;
    r = r / r_h;
    t = t / r_h;
    b = b / r_h;
    }
  return cv::Rect(round(l), round(t), round(r - l), round(b - t));
}

void TensorrtEngineBase::draw_bbox(cv::Mat& img, std::vector<Detection>& res_batch, vector<int> target_list, int thickness)
{
    auto& res = res_batch;
    for (size_t j = 0; j < res.size(); j++) 
    {
        if(target_list.size()==0)
        {
            cv::Rect r = get_rect(img, res[j].bbox);
            cv::rectangle(img, r, cv::Scalar(0, 0, 255), thickness);
            continue;
        }
        auto it = std::find(target_list.begin(), target_list.end(), res[j].class_id);
        if(it!=target_list.end())
        {
            cv::Rect r = get_rect(img, res[j].bbox);
            cv::rectangle(img, r, cv::Scalar(0, 0, 255), thickness);
        }
    }
}

float TensorrtEngineBase::iou(float lbox[4], float rbox[4]) 
{
  float interBox[] = {
    (std::max)(lbox[0] - lbox[2] / 2.f , rbox[0] - rbox[2] / 2.f), //left
    (std::min)(lbox[0] + lbox[2] / 2.f , rbox[0] + rbox[2] / 2.f), //right
    (std::max)(lbox[1] - lbox[3] / 2.f , rbox[1] - rbox[3] / 2.f), //top
    (std::min)(lbox[1] + lbox[3] / 2.f , rbox[1] + rbox[3] / 2.f), //bottom
  };

  if (interBox[2] > interBox[3] || interBox[0] > interBox[1])
    return 0.0f;

  float interBoxS = (interBox[1] - interBox[0])*(interBox[3] - interBox[2]);
  return interBoxS / (lbox[2] * lbox[3] + rbox[2] * rbox[3] - interBoxS);
}

bool TensorrtEngineBase::cmp(const Detection& a, const Detection& b) 
{
  return a.conf > b.conf;
}

int TensorrtEngineBase::get_box_area(float w, float h)
{
    int width = cvRound(w); // w
    int height = cvRound(h); // h
    return width * height;
}

void TensorrtEngineBase::prepare_buffers() 
{
    // cout << "m_engine->getNbBindings()" << m_engine->getNbBindings() << endl;
    assert(m_engine->getNbBindings() == 2);
    const int inputIndex = m_engine->getBindingIndex("data");
    const int outputIndex = m_engine->getBindingIndex("prob");
    // const int inputIndex = m_engine->getBindingIndex("images");
    // const int outputIndex = m_engine->getBindingIndex("output");
    assert(inputIndex == 0);
    assert(outputIndex == 1);
    // Create GPU buffers on device
    CUDA_CHECK(cudaMalloc(&m_det_buffers[INPUT_INDEX], m_maxBatchSize * 3 * m_input_h * m_input_w * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m_det_buffers[OUTPUT_INDEX], m_maxBatchSize * kOutputSize * sizeof(float)));

    m_buffers[OUTPUT_INDEX] = new float[m_maxBatchSize * kOutputSize];
}

void TensorrtEngineBase::yolov8_nms(int batchsize, vector<vector<Detection>> &vRes, float conf_thresh, float nms_thresh)
{
    for(int j=0;j<batchsize;j++)
    {
        vector<Detection> res;
        int det_size = 5;
        std::map<float, std::vector<Detection>> m;
        for (int i = 0;i < 1000*m_numCategory;i++) 
        {
            int classId = floor(i/1000);
            int index = i%1000;
            if (m_buffers[OUTPUT_INDEX][4000+classId*5000+index] <= conf_thresh) continue;
            Detection det;
            det.bbox[0] = m_buffers[OUTPUT_INDEX][classId*5000+index];
            det.bbox[1] = m_buffers[OUTPUT_INDEX][classId*5000+1000+index];
            det.bbox[2] = m_buffers[OUTPUT_INDEX][classId*5000+2000+index];
            det.bbox[3] = m_buffers[OUTPUT_INDEX][classId*5000+3000+index];
            det.conf = m_buffers[OUTPUT_INDEX][classId*5000+4000+index];
            det.class_id = classId;
            if (m.count(det.class_id) == 0) m.emplace(det.class_id, std::vector<Detection>());
            m[det.class_id].push_back(det);
        }

        for (auto it = m.begin(); it != m.end(); it++) 
        {
            auto& dets = it->second;
            std::sort(dets.begin(), dets.end(), cmp);

            for (size_t m = 0; m < dets.size(); ++m) 
            {
                auto& item = dets[m];
                res.push_back({item});
                for (size_t n = m + 1; n < dets.size(); ++n) 
                {
                    if (iou(item.bbox, dets[n].bbox) > nms_thresh) 
                    {
                        dets.erase(dets.begin() + n);
                        --n;
                    }
                }
            }
        }
        vRes.push_back(res);
    }
}

void TensorrtEngineBase::yolov8_raw_nms(const vector<Mat> &vBatchImage, vector<vector<Detection>> &vRes, float conf_thresh, float nms_thresh)
{
    const nvinfer1::Dims outputDimensions = m_context->getBindingDimensions(OUTPUT_INDEX);
    if(outputDimensions.nbDims < 3)
    {
        return;
    }

    const int dimensions = outputDimensions.d[1];
    const int rows = outputDimensions.d[2];
    if(dimensions != m_numCategory + 4 || rows <= 0)
    {
        return;
    }
    float *output = m_buffers[OUTPUT_INDEX];
    for(size_t batchIndex = 0; batchIndex < vBatchImage.size(); ++batchIndex)
    {
        const size_t offset = batchIndex * dimensions * rows;
        Mat rawOutput(dimensions, rows, CV_32FC1, output + offset);
        Mat transposedOutput;
        transpose(rawOutput, transposedOutput);

        vector<Rect> boxes;
        vector<int> classes;
        vector<float> confidences;
        const Mat &image = vBatchImage[batchIndex];
        const float scaleX = static_cast<float>(image.cols) / m_input_w;
        const float scaleY = static_cast<float>(image.rows) / m_input_h;

        for(int row = 0; row < rows; ++row)
        {
            const Mat boxData = transposedOutput.row(row).colRange(0, 4);
            const Mat confidenceData = transposedOutput.row(row).colRange(4, dimensions);
            Point maximumLocation;
            double maximumConfidence = 0.0;
            minMaxLoc(confidenceData, nullptr, &maximumConfidence, nullptr, &maximumLocation);
            if(maximumConfidence < conf_thresh)
            {
                continue;
            }

            const float centerX = boxData.at<float>(0, 0) * scaleX;
            const float centerY = boxData.at<float>(0, 1) * scaleY;
            const float width = boxData.at<float>(0, 2) * scaleX;
            const float height = boxData.at<float>(0, 3) * scaleY;
            const float x = std::max(0.0f, std::min(centerX - width / 2.0f, static_cast<float>(image.cols - 1)));
            const float y = std::max(0.0f, std::min(centerY - height / 2.0f, static_cast<float>(image.rows - 1)));
            const float clippedWidth = std::min(width, image.cols - x);
            const float clippedHeight = std::min(height, image.rows - y);
            if(clippedWidth <= 0.0f || clippedHeight <= 0.0f)
            {
                continue;
            }
            boxes.emplace_back(static_cast<int>(x), static_cast<int>(y), static_cast<int>(clippedWidth), static_cast<int>(clippedHeight));
            classes.emplace_back(maximumLocation.x);
            confidences.emplace_back(static_cast<float>(maximumConfidence));
        }

        vector<int> keptIndexes;
        dnn::NMSBoxes(boxes, confidences, conf_thresh, nms_thresh, keptIndexes);
        vector<Detection> detections;
        for(int index : keptIndexes)
        {
            Detection detection;
            detection.bbox[0] = boxes[index].x + boxes[index].width / 2.0f;
            detection.bbox[1] = boxes[index].y + boxes[index].height / 2.0f;
            detection.bbox[2] = static_cast<float>(boxes[index].width);
            detection.bbox[3] = static_cast<float>(boxes[index].height);
            detection.conf = confidences[index];
            detection.class_id = static_cast<float>(classes[index]);
            detections.emplace_back(detection);
        }
        vRes.emplace_back(std::move(detections));
    }
}

void TensorrtEngineBase::yolov5_nms(std::vector<Detection>& res, float conf_thresh, float nms_thresh) 
{
  int det_size = sizeof(Detection) / sizeof(float);
  std::map<float, std::vector<Detection>> m;
  for (int i = 0; i < m_buffers[0][0] && i < m_MaxInputImageSize; i++) 
  {
    if (m_buffers[0][1 + det_size * i + 4] <= conf_thresh) continue;
    Detection det;
    memcpy(&det, &m_buffers[0][1 + det_size * i], det_size * sizeof(float));
    if (m.count(det.class_id) == 0) m.emplace(det.class_id, std::vector<Detection>());
    m[det.class_id].push_back(det);
  }

  for (auto it = m.begin(); it != m.end(); it++) 
  {
    auto& dets = it->second;
    std::sort(dets.begin(), dets.end(), cmp);
    for (size_t m = 0; m < dets.size(); ++m) 
    {
      auto& item = dets[m];
      res.push_back(item);
      for (size_t n = m + 1; n < dets.size(); ++n) 
      {

        if (iou(item.bbox, dets[n].bbox) > nms_thresh) 
        {
          dets.erase(dets.begin() + n);
          --n;
        }
      }
    }
  }
}

void TensorrtEngineBase::yolov5_nms2(int batchsize, vector<vector<Detection>>& vRes, float conf_thresh, float nms_thresh) 
{
    int index = 0;
    for(int j=0;j<batchsize;j++)
    {
        vector<Detection> res;
        int det_size = sizeof(Detection) / sizeof(float);
        // cout << det_size << endl;
        std::map<float, std::vector<Detection>> m;
        for (int i = 0; i < m_buffers[OUTPUT_INDEX][index] && i < m_MaxInputImageSize; i++) 
        {
            if (m_buffers[OUTPUT_INDEX][1 + index + det_size * i + 4] <= conf_thresh) continue;
            Detection det;
            memcpy(&det, &m_buffers[OUTPUT_INDEX][1 + index + det_size * i], det_size * sizeof(float));
            if (m.count(det.class_id) == 0) m.emplace(det.class_id, std::vector<Detection>());
            m[det.class_id].push_back(det);
        }
        
        index = index + kOutputSize;

        for (auto it = m.begin(); it != m.end(); it++) 
        {
            auto& dets = it->second;
            std::sort(dets.begin(), dets.end(), cmp);

            for (size_t m = 0; m < dets.size(); ++m) 
            {
                auto& item = dets[m];
                res.push_back({item});
                for (size_t n = m + 1; n < dets.size(); ++n) 
                {
                    if (iou(item.bbox, dets[n].bbox) > nms_thresh) 
                    {
                        dets.erase(dets.begin() + n);
                        --n;
                    }
                }
            }
        }
        vRes.push_back(res);
    }
    
}

void TensorrtEngineBase::infer() 
{
    // m_context->enqueueV2((void**)m_det_buffers, m_stream, nullptr);
    m_context->enqueue(m_maxBatchSize, (void**)m_det_buffers, m_stream, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(m_buffers[OUTPUT_INDEX], m_det_buffers[OUTPUT_INDEX], m_maxBatchSize * kOutputSize * sizeof(float), cudaMemcpyDeviceToHost, m_stream));

    cudaDeviceSynchronize();
    cudaStreamSynchronize(m_stream);
    // cudaEventSynchronize(m_event);
}

void TensorrtEngineBase::deserialize_engine() 
{
    // std::ifstream file(m_sModelPath, std::ios::binary);
    // if (!file.good()) {
    //   std::cerr << "read " << m_sModelPath << " error!" << std::endl;
    //   assert(false);
    // }
    // size_t size = 0;
    // file.seekg(0, file.end);
    // size = file.tellg();
    // file.seekg(0, file.beg);
    // char* serialized_engine = new char[size];
    // assert(serialized_engine);
    // file.read(serialized_engine, size);
    // file.close();

    vector<unsigned char> engine_data = load_file(m_sModelPath);
    if (engine_data.size() == 0)
    {
        //cout << "engine model is empty!!!" << endl;
        return ;
    }

    m_runtime.reset(nvinfer1::createInferRuntime(LoggerNV::instance()));
    // m_runtime = nvinfer1::createInferRuntime(LoggerNV::instance());
    assert(m_runtime);
    m_engine.reset(m_runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
    // m_engine = (m_runtime)->deserializeCudaEngine(serialized_engine, size);
    assert(m_engine);
    m_context.reset(m_engine->createExecutionContext());
    // m_context = (m_engine)->createExecutionContext();
    assert(m_context);

    // delete[] serialized_engine;
}


bool TensorrtEngineBase::getDetectionResult(const vector<Mat> &BatchImage, vector<vector<Detection>> &vResult)
{
    // resize(BatchImage, BatchImage, Size(width,height));

    vResult.clear();
    auto t1 = chrono::high_resolution_clock::now();
    {
        //cout<<"start"<<endl;
        m_preProcessGpu->cuda_batch_preprocess(BatchImage, m_det_buffers[INPUT_INDEX], m_input_w, m_input_h, m_stream);
        //cout<<"end"<<endl;
    }
    // Run inference
    auto t2 = chrono::high_resolution_clock::now();
    infer();
    auto t3 = chrono::high_resolution_clock::now();
    yolov5_nms2(BatchImage.size(), vResult, m_ConfThresh, m_NmsThresh);

    return true;
}

bool TensorrtEngineBase::getDetectionResult2(const vector<Mat> &vBatchImage, vector<vector<Detection>> &vResult)
{
    vResult.clear();
  
    // Run inference
    inferenceDet(vBatchImage);
    auto t1 = chrono::high_resolution_clock::now();
    yolov5_nms2(vBatchImage.size(), vResult, m_ConfThresh, m_NmsThresh);
    auto t2 = chrono::high_resolution_clock::now();

    return true;
}

vector<pair<string,Mat>> TensorrtEngineBase::loadTemplateVec(const string &filePath)
{
    vector<pair<string,Mat>> ret;
    ifstream ifs(filePath);

    ptree rootNode;
    read_json(ifs, rootNode);
    for(ptree::iterator itr=rootNode.begin();itr!=rootNode.end();++itr)
    {
        string sKey = itr->first;
        vector<float> vTest1;
        for(const auto &it : rootNode.get_child(sKey))
        {
            vTest1.emplace_back(it.second.get_value<float>());
        }
        cv::Mat sample(1, vTest1.size(), CV_32FC1, vTest1.data());
        ret.emplace_back(sKey, sample.clone());
    }
    ifs.close();	
    return ret;
}

float TensorrtEngineBase::getDistance(Mat embedding1, Mat embedding2)
{
    Mat diffMat;
    cv::absdiff(embedding1, embedding2, diffMat);
    Mat diffMat2;
    cv::multiply(diffMat, diffMat, diffMat2);
    cv::Scalar diff = cv::sum(diffMat2);
    float distance = diff[0];

    return distance;
}

void TensorrtEngineBase::buildEmbJson(string dataPath, string savePath)
{
    vector<string> imgFilesPaths;
    getFiles(dataPath, imgFilesPaths);
    vector<String> imgPath;
    vector<Mat> images;
    ofstream jsonFile(savePath);
    ptree rootNode;

    for(auto img_path:imgFilesPaths)
    {
        imgPath.clear();
        
        Mat sumMat = cv::Mat::zeros(1,m_numCategory,CV_32FC1);
        glob(img_path, imgPath, false); 
        size_t count = imgPath.size();
        string::size_type idx = img_path.find_last_of("/")+1;
        string name = img_path.substr(idx, img_path.length() - idx);

        for (size_t i = 0; i < count; i++)
        {
            images.clear();
            Mat image = imread(imgPath[i]);
            images.push_back(image);
            inferenceEmb(images);
            float *pOutput = (float*)m_buffers[OUTPUT_INDEX];
            Mat resultMat(1, m_numCategory, CV_32FC1, pOutput);
            cv::add(sumMat, resultMat, sumMat);
            // cout << sumMat.size() << endl;
        }
        divide(sumMat, Scalar(count), sumMat);
        ptree cNode;
        for(int n=0;n<sumMat.cols;n++)
        {
            for(int m=0;m<sumMat.rows;m++)
            {
                cNode.put(to_string(n+m), sumMat.at<float>(Point(n, m)));
            }
        }
        rootNode.put_child(name, cNode);
        
    }
    write_json(jsonFile, rootNode);
    jsonFile.close();
}
}

