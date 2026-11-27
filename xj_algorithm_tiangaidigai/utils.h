
#ifndef UTILS_H
#define UTILS_H

#include <string>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <opencv2/opencv.hpp>
#include <time.h>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

std::string getTime();
std::string getAppFormatImageNameByCurrentTimeXJ(const int resultType, const int boardId, const int viewId, const int targetId, const std::string &sProductName,const std::string &sProductLot,const std::string &sCustomerEnd="");
void saveImage(const cv::Mat &image, const std::string &sImagePath, const std::string &sImageName, const std::string &sImageExt);
cv::Mat enhanceContrastPercent(const cv::Mat &image, double percent = 0.3, double contrastGain = 1.0);

class AppTimer
{
public:
    AppTimer() : beg_(clock_::now()) {}
    void reset() { beg_ = clock_::now(); }
    double elapsed() const 
    {
        return std::chrono::duration_cast<second_>(clock_::now() - beg_).count();
    }

private:
    typedef std::chrono::high_resolution_clock clock_;
    typedef std::chrono::duration<double, std::ratio<1> > second_;
    std::chrono::time_point<clock_> beg_;   
};

template <typename T>
class SafeQueue {
private:
  std::queue<T> m_queue;
  std::mutex m_mutex;
public:
  SafeQueue() {}
  ~SafeQueue() {}

  bool empty() {
    std::unique_lock<std::mutex> lock(m_mutex);
    return m_queue.empty();
  }
  
  int size() {
    std::unique_lock<std::mutex> lock(m_mutex);
    return m_queue.size();
  }

  void enqueue(T& t) {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_queue.push(t);
  }
  
  bool dequeue(T& t) {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_queue.empty()) {
      return false;
    }

    t = std::move(m_queue.front());
    m_queue.pop();

    return true;
  }
};


/*==================================================================================================
                    多线程存图工具
===================================================================================================*/
class MultiThreadImageSaveBase
{
public:
    MultiThreadImageSaveBase(const int maxBufferImageNumber);
    ~MultiThreadImageSaveBase();

    void SetMaxBufferImageNumber(const int n);
    void AddImageData(const cv::Mat &image, const std::string &sImagePath, const std::string &sImageName, const std::string &sImageExt);
    
    void HangUpSaveThread();
    void WakeUpSaveThread();

private:
    void init();
    bool runSaveImage();
    bool isQueueEmpty();
    
    struct ImgData
    {
        cv::Mat image;
        std::string sImagePath;  
        std::string sImageName;
        std::string sImageExt;        
    };

    
    std::mutex m_mtx;
    std::condition_variable m_condV;
    SafeQueue<ImgData> m_qImageData;

    bool m_bIsHangUp;
    bool m_bIsStop;
    int m_MaxQueueSize;
    std::thread m_thread;
};

/**
 * @brief find circles on grayscale mat.
 * 
 * @param gray gray scale image, expect a binary mask.
 * @return Output vector of found circles. Each vector is encoded as  3 or 4 element
   floating-point vector \f$(x, y, radius)\f$ or \f$(x, y, radius, votes)\f$ .
 */
std::vector<cv::Vec3f> getCircles(cv::Mat &gray);

/**
 * @brief draw max contour from given binary mask to another.
 * 
 * @param src gray scale image, expect a binary mask.
 * @param dst gray scale image, expect a binary mask.
 * @param maxContour points of found max contour.
 * @param thickness line thickness. 
 */
void drawMaxContour(cv::Mat &src,cv::Mat &dst,std::vector<cv::Point2i> &maxContour,int thickness=-1);

/**
 * @brief merge a list of masks.
 * 
 * @param masks a list of masks.
 * @param dst merged mask.
 */
void mergeMask(std::vector<cv::Mat> &masks,cv::Mat &dst);

/**
 * @brief classify a defect mask to ng or ok by sum of contour areas.
 * 
 * @param mask defect mask.
 * @param thresh sum of contour area threshold.
 * @return true for ng, false for ok.
 */
bool isSumAreaNG(cv::Mat &mask,int thresh);

/**
 * @brief classify a defect mask to ng or ok by max contour area.
 * 
 * @param mask defect mask.
 * @param thresh max contour area threshold.
 * @return true for ng, false for ok.
 */
bool isMaxAreaNG(cv::Mat &mask, double thresh);

/**
 * @brief remove lowwer area contours from mask.
 * 
 * @param mask defect mask.
 * @param thresh area threshold.
 */
void cleanMask(cv::Mat &mask, double thresh);

/**
 * @brief print countours area from maximum to minimum
 * 
 * @param mask defect mask.
 */
void checkContoursArea(cv::Mat &mask);

/**
 * @brief plot countours
 * 
 * @param src defect mask.
 * @param dst canvas, expect a bgr image which have the same size if input mask.
 * @param thickness line thickness.
 * @param color line color.
 */
void plotContours(const cv::Mat &src,cv::Mat &dst,int thickness = 1, cv::Scalar color = cv::Scalar(0, 0, 255));

/**
 * @brief select specific channel from a Mat.
 * 
 * @param input input image.
 * @param output single channel from input image.
 * @param channelIndex channel index.
 */
bool selectChannel(const cv::Mat &input, cv::Mat& output, int channelIndex);

/**
 * @brief draw body poly mask given offset.
 * 
 * @param canvas canvas where mask draws.
 * @param offsets offsets of masks.
 * @param multipliers multipliers to the offsets.
 * @param objRect object bounding box.
 */
bool getOffsetPolyMasks(cv::Mat& canvas, std::vector<cv::Point2i>& offsets, std::vector<std::vector<cv::Point2f>>& multipliers, cv::Rect& objRect);

bool getMaxContour(const std::vector<std::vector<cv::Point>>& contours, int &maxAreaIdx, float& maxContourArea);

bool findHorizontalEdge(const cv::Mat &roiImage, int &x, int iThresh, bool bIsReverse, bool bIsDarkLight);
bool findVerticalEdge(const cv::Mat &roiImage, int &y, int iThresh, bool bIsReverse, bool bIsDarkLight);

cv::Mat makeSquareImage(const cv::Mat &image);

bool xjTemplateMatch(const cv::Mat &image, const cv::Mat &templImage, cv::Rect &matchRC, const float score = 0.5f, const float scale = 1.0f);

void DynThreshold(const cv::Mat &src, const cv:: Mat &srcMean, cv::Mat *result, int offset, int LightDark);

void toColorImage(cv::Mat &src);
void toColorImage(const cv::Mat &src, cv::Mat& dst, const bool isClone = true);
void toGrayImage(cv::Mat &src);
void toGrayImage(const cv::Mat &src, cv::Mat& dst, const bool isClone = true);

// 边缘类型枚举
enum EdgeType {
    EDGE_RISING,    // 上升沿（暗到亮）
    EDGE_FALLING,   // 下降沿（亮到暗）
    EDGE_BOTH       // 所有边缘
};

// 边缘点结构
struct EdgePoint {
    int position;           // 位置索引
    float intensity;        // 强度值
    float gradient;         // 梯度值
    EdgeType type;         // 边缘类型
};

// 测量结果结构
struct MeasurementResult {
    Point2f startPoint;    // 起始点（图像坐标）
    Point2f endPoint;      // 结束点（图像坐标）
    float distance;        // 距离（像素）
    float confidence;      // 置信度（0-1）
    vector<EdgePoint> edges; // 检测到的所有边缘点
    bool success;          // 是否成功
    string errorMessage;   // 错误信息
};

// 卡尺参数结构
struct CaliperParams {
    // ROI参数
    Rect roi;                    // 感兴趣区域
    int numProjections = 1;      // 投影次数（多次投影可提高精度）
    
    // 边缘检测参数
    EdgeType edgeType = EDGE_BOTH;
    float edgeThreshold = 30.0f; // 边缘强度阈值
    int minEdgeDistance = 5;     // 最小边缘间距（像素）
    int maxEdgeDistance = 100;   // 最大边缘间距（像素）
    int expectedEdgeCount = 2;   // 期望检测到的边缘数量
    
    // 平滑参数（自动计算或手动指定）
    bool autoSmooth = true;      // 是否自动计算平滑参数
    int smoothKsize = 5;         // 高斯核大小（自动模式下会被覆盖）
    double smoothSigma = 1.5;    // 高斯标准差（自动模式下会被覆盖）
    
    // 搜索参数
    int searchDirection = 1;     // 搜索方向：1正向，-1反向
    int subpixelPrecision = true; // 是否使用亚像素精度
};

class CaliperTool {
public:
    CaliperTool();
    ~CaliperTool();

    // 设置参数
    void setParams(const CaliperParams& params);
    CaliperParams getParams() const;
    
    // 设置图像
    void setImage(const Mat& image);
    
    // 执行测量
    MeasurementResult measure();
    
    // 绘制结果
    void drawResult(Mat& image, const MeasurementResult& result, 
                   const Scalar& color = Scalar(0, 255, 0));
    
    // 调试功能：显示投影曲线
    Mat drawProjectionCurve(const Mat& projection, const vector<EdgePoint>& edges);
    Mat m_smoothProjection;

private:
    // 核心算法函数
    Mat getROI(const Mat& image);
    Mat computeProjection(const Mat& roi);
    Mat smoothProjection(const Mat& projection);
    vector<EdgePoint> detectEdges(const Mat& projection);
    MeasurementResult measureDistance(const vector<EdgePoint>& edges);
    
    // 辅助函数
    void autoSelectSmoothParams(const Mat& projection);
    float computeGradient(const Mat& projection, int index);
    Point2f getImagePosition(const Point2f& roiPos);
    EdgeType detectEdgeType(const Mat& projection, int index);
    float subpixelCorrection(const Mat& projection, int index);
    
    // 成员变量
    CaliperParams m_params;
    Mat m_image;
    Mat m_roi;
    Mat m_projection;
    // Mat m_smoothProjection;
};
#endif // UTILS_H
