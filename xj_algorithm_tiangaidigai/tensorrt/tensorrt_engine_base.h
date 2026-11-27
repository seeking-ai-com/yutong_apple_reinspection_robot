#ifndef TENSORRT_H
#define TENSORRT_H

#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <cassert>
#include <assert.h>
#include <iostream>
#include <fstream>
#include <mutex>
#include "cuda_runtime_api.h"
#include "NvInfer.h"
#include "preprocess.h"
#include "NvInferRuntimeCommon.h"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include<sys/types.h>
#include<dirent.h>

void getFiles(std::string path, std::vector<std::string>& files);

namespace xj
{

constexpr static int kMaxNumOutputBbox = 1000;
const static int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;

class TensorrtEngineBase
{
public:
    TensorrtEngineBase();
    ~TensorrtEngineBase();

    /*
    *@brief 加载分割模型
    */
    bool loadSegModel();

    /*
    *@brief 加载分类模型
    */
    bool loadClsModel();

    /*
    *@brief 加载单个batchsize的目标检测模型
    */
    bool loadDetModel();

    /*
    *@brief 加载动态batchsize的目标检测模型
    */
    bool loadDetModel2();

    /*
    *@brief 加载Embedding模型
    */
    bool loadEmbModel();

    /*
    *@brief 重新加载Embedding特征库
    */
    bool reloadEmbTemplates(const std::string& jsonPath);

    /*
    *@brief 加载Yolov8模型
    */
    bool loadYolo8Model();

    /*
    *@brief 设置分类模型参数
    *@parm modelPath: 模型路径
    *@parm numCategory: 模型类别数
    *@parm inputWidth: 模型输入图像宽度
    *@parm inputHeight: 模型输入图像高度
    *@parm inputChannel: 模型输入图像通道数
    *@parm maxBatchSize: 模型最大输入batchsize，需要<=转tensorRT模型时设置的最大batchsize  
    */
    void setClsParameters(std::string modelPath, const int numCategory, const int inputWidth, const int inputHeight, const int inputChannel, const int maxBatchSize);
    
    /*
    *@brief 设置Embedding模型参数
    *@parm modelPath: 模型路径
    *@parm numCategory: 模型特征维度
    *@parm inputWidth: 模型输入图像宽度
    *@parm inputHeight: 模型输入图像高度
    *@parm inputChannel: 模型输入图像通道数
    *@parm maxBatchSize: 模型最大输入batchsize，需要<=转tensorRT模型时设置的最大batchsize  
    *@parm jsonPath: 特征图文件路径
    */
    void setEmbParameters(std::string modelPath, const int numCategory, const int inputWidth, const int inputHeight, const int inputChannel, const int maxBatchSize, std::string jsonPath);

    /*
    *@brief 设置分割模型参数
    *@parm modelPath: 模型路径
    *@parm inputWidth: 模型输入图像宽度
    *@parm inputHeight: 模型输入图像高度
    *@parm inputChannel: 模型输入图像通道数
    *@parm inputWidth: 模型输出图像宽度
    *@parm inputHeight: 模型输出图像高度
    *@parm inputChannel: 模型输出图像通道数
    *@parm maxBatchSize: 模型最大输入batchsize，需要<=转tensorRT模型时设置的最大batchsize  
    */
    void setSegParameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel,
                            const int outputWidth, const int outputHeight, const int outputChannel, const int maxBatchSize);

    /*
    *@brief 目标检测设置模型参数
    *@parm modelPath: 模型路径
    *@parm inputWidth: 模型输入图像宽度
    *@parm inputHeight: 模型输入图像高度
    *@parm inputChannel: 模型输入图像通道
    *@parm numCategory: 模型输出的检测头数
    *@parm maxBatchSize: 模型最大输入batchsize，需要<=转tensorRT模型时设置的最大batchsize
    *@parm NmsThresh: 模型nms阈值
    *@parm ConfThresh: 模型置信度阈值
    */
    void setDetParameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel, const int maxBatchSize, const float NmsThresh, const float ConfThresh);

    /*
    *@brief yolov8目标检测设置模型参数
    *@parm modelPath: 模型路径
    *@parm inputWidth: 模型输入图像宽度
    *@parm inputHeight: 模型输入图像高度
    *@parm inputChannel: 模型输入图像通道
    *@parm numCategory: 模型输出的检测头数
    *@parm maxBatchSize: 模型最大输入batchsize，需要<=转tensorRT模型时设置的最大batchsize
    *@parm NmsThresh: 模型nms阈值
    *@parm ConfThresh: 模型置信度阈值
    */
    void setYolo8Parameters(std::string modelPath, const int inputWidth, const int inputHeight, const int inputChannel, const int numCategory, const int maxBatchSize, const float NmsThresh, const float ConfThresh);

    /*
    *@brief 更新Yolov8后处理阈值，不重新加载模型
    */
    void setYolo8Thresholds(const float NmsThresh, const float ConfThresh);

    /*
    *@brief 获取分割结果
    *@parm vBatchImage: 输入模型的图像容器，容器的size要小于设置的模型最大输入batchsize
    *@parm vMaskImage: 模型输出的mask图像容器
    *@parm maskIndex: 需要输出的mask通道索引容器
    */
    bool getSegmentResult(const std::vector<cv::Mat> &vBatchImage, std::vector<std::vector<cv::Mat>> &vMaskImage, std::vector<int> maskIndex);

    /*
    *@brief 获取分类结果
    *@parm vBatchImage: 输入模型的图像容器，容器的size要小于设置的模型最大输入batchsize
    *@parm vResult: 模型输出的结果容器
    *@parm vConfindece: 对应模型类别结果的置信度容器
    *@parm confidenceThresh: 类别为0的置信度阈值
    */
    bool getClassifyResult(const std::vector<cv::Mat> &vBatchImage, std::vector<int> &vResult, std::vector<float> &vConfindece, float confidenceThresh=0.5);

    /*
    *@brief 获取目标检测结果（cuda加速）
    *@parm BatchImage: 输入模型的图像
    *@parm vResult: 模型输出的结果容器
    */
    bool getDetectionResult(const std::vector<cv::Mat> &BatchImage, std::vector<std::vector<Detection>> &vResult);

    /*
    *@brief 获取目标检测结果
    *@parm vBatchImage: 输入模型的图像容器
    *@parm vResult: 模型输出的结果容器
    */
    bool getDetectionResult2(const std::vector<cv::Mat> &vBatchImage, std::vector<std::vector<Detection>> &vResult);

    /*
    *@brief 获取yolov8目标检测结果
    *@parm vBatchImage: 输入模型的图像容器
    *@parm vResult: 模型输出的结果容器
    */
    bool getYolo8Result(const std::vector<cv::Mat>& vBatchImage, std::vector<std::vector<Detection>> &vResult);

    /*
    *@brief 获取原始Yolov8输出格式的目标检测结果
    *@parm vBatchImage: 输入模型的图像容器
    *@parm vResult: 模型输出的结果容器
    */
    bool getYolo8RawResult(const std::vector<cv::Mat>& vBatchImage, std::vector<std::vector<Detection>> &vResult);

    /*
    *@brief 获取Embedding结果
    *@parm vBatchImage: 输入模型的图像容器，容器的size要小于设置的模型最大输入batchsize
    *@parm vResult: 模型输出的结果容器
    */
    bool getEmbeddingResult(const std::vector<cv::Mat> &vBatchImage, std::vector<int> &vResult, std::vector<std::string> &vResultLabel);

    /*
    *@brief 计算并获取目标检测框的面积
    *@parm w: 目标检测框的宽度
    *@parm h: 目标检测框的高度
    *@return 目标检测框的面积
    */
    int get_box_area(float w, float h);

    /*
    *@brief 目标检测输出结果画框
    *@parm img: 图像
    *@parm res_batch: 目标检测框
    *@param target_list: 需要绘制的目标检测框的类别，为空时默认绘制所有类别的目标检测框
    *@param thickness：目标检测框的线宽
    */
    void draw_bbox(cv::Mat& img, std::vector<Detection>& res_batch, std::vector<int> target_list, int thickness=1);

    /*
    *@brief 构建embedding的特征库
    *@parm dataPath: 用于构建特征库的数据路径
    *@parm savePath: 特征库的保存路径
    */
    void buildEmbJson(std::string dataPath, std::string savePath);
    
protected:

    /*
    *@brief 图像预处理
    *@parm srcImg: 原始图像
    *@parm dstImg: 结果图像
    */
    void normalizeImage(const cv::Mat &srcImg, cv::Mat &dstImg);

    /*
    *@brief 分割模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceSeg(const std::vector<cv::Mat> &vBatchImage);

    /*
    *@brief 分类模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceCls(const std::vector<cv::Mat> &vBatchImage);

    /*
    *@brief 目标检测模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceDet(const std::vector<cv::Mat> &vBatchImage);

    /*
    *@brief Embedding模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceEmb(const std::vector<cv::Mat> &vBatchImage);
    
    /*
    *@brief Yolov8目标检测模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceYolo8(const std::vector<cv::Mat> &vBatchImage);

    /*
    *@brief 原始Yolov8输出格式的目标检测模型推理
    *@parm vBatchImage: 输入模型的图像容器
    */
    bool inferenceYolo8Raw(const std::vector<cv::Mat> &vBatchImage);

    /*
    *@brief 目标检测后处理nms算法(动态batchsize)
    *@parm batchsize: 当前输入模型的batchsize
    *@parm vRes: 目标检测去重框后的输出结果，含多个检测框，每个框包含置信度，框坐标，类别id等信息
    *@parm conf_thresh: 目标检测框的置信度阈值
    *@parm nms_thresh: 目标检测框的nms阈值
    */
    void yolov5_nms2(int batchsize, std::vector<std::vector<Detection>>& vRes, float conf_thresh, float nms_thresh);

    /*
    *@brief yolov8目标检测后处理nms算法(动态batchsize)
    *@parm batchsize: 当前输入模型的batchsize
    *@parm vRes: 目标检测去重框后的输出结果，含多个检测框，每个框包含置信度，框坐标，类别id等信息
    *@parm conf_thresh: 目标检测框的置信度阈值
    *@parm nms_thresh: 目标检测框的nms阈值
    */
    void yolov8_nms(int batchsize, std::vector<std::vector<Detection>>& vRes, float conf_thresh, float nms_thresh);

    /*
    *@brief 原始Yolov8输出格式的目标检测后处理
    */
    void yolov8_raw_nms(const std::vector<cv::Mat> &vBatchImage, std::vector<std::vector<Detection>>& vRes, float conf_thresh, float nms_thresh);

    /*
    *@brief 基于维度channel的argmax处理算法
    *@parm pData: 分割结果的指针
    *@parm w: 分割模型输出mask的宽度
    *@parm h: 分割模型输出mask的高度
    *@parm c: 分割模型输出mask的通道数
    *@parm resImage: 经过argmax处理后的宽度为w，高度为h，通道数为1的mask图像
    */
    void argmaxChannel(float* pData, int w, int h, int c, cv::Mat &resImage);

    /*
    *@brief 对比两个目标检测框的置信度
    *@parm a: 目标检测框a
    *@parm b: 目标检测框b
    *@return true-成功 false-失败
    */
    static bool cmp(const Detection& a, const Detection& b);

    /*
    *@brief 分配GPU内存
    */
    void prepare_buffers();

    /*
    *@brief 模型前向推理
    */
    void infer();

    /*
    *@brief 模型加载与反序列化
    */
    void deserialize_engine();

    /*
    *@brief 目标检测后处理nms算法
    *@parm res: 目标检测去重框后的输出结果，含多个检测框，每个框包含置信度，框坐标，类别id等信息
    *@parm conf_thresh: 目标检测框的置信度阈值
    *@parm nms_thresh: 目标检测框的nms阈值
    */
    void yolov5_nms(std::vector<Detection>& res, float conf_thresh, float nms_thresh);

    /*
    *@brief 目标检测后处理去重框IoU算法
    *@parm lbox[4]: 目标检测框1的信息
    *@parm rbox[4]: 目标检测框2的信息
    */
    float iou(float lbox[4], float rbox[4]);

    /*
    *@brief 获取目标检测框
    *@parm bbox[4]: 目标检测框的位置信息
    */
    cv::Rect get_rect(cv::Mat& img, float bbox[4]);

    /*
    *@brief 加载特征图数据
    *@parm filePath: 特征图路径
    *@return: 返回特征图数据 {label， 特征图}
    */    
    std::vector<std::pair<std::string, cv::Mat>> loadTemplateVec(const std::string &filePath);

	/*
    *@brief 计算embedding1,embedding2的欧式距离
    *@parm embedding1: 模型预测结果
    *@parm embedding2: 对比用特征
    */
    float getDistance(cv::Mat embedding1, cv::Mat embedding2);

private:
    std::string m_sModelPath;//模型路径
    cudaStream_t m_stream;
    // cudaEvent_t m_event;

    std::shared_ptr<nvinfer1::IRuntime> m_runtime;
    std::shared_ptr<nvinfer1::ICudaEngine> m_engine;
    std::shared_ptr<nvinfer1::IExecutionContext> m_context;
    std::shared_ptr<PreProcessGpu>m_preProcessGpu;
    
    float* m_buffers[2] = {NULL, NULL}; // cpu buffers for input and output data
    void* m_gpu_buffers[2] = {NULL, NULL}; // gpu buffers for input and output data
    float* m_det_buffers[2] = {NULL, NULL};

    //模型参数
    int m_numCategory;
    int m_input_w;
    int m_input_h;
    int m_input_c;
    int m_maxBatchSize;
    int m_output_w;
    int m_output_h;
    int m_output_c;
    int m_input_size;
    int m_output_size;
    float m_NmsThresh;
    float m_ConfThresh;
    int m_MaxInputImageSize;
    std::string m_json_path;
    std::vector<std::pair<std::string, cv::Mat>> m_templateVec;
};
}

#endif //TENSORRT_H
