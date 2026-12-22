#include "utils.h"

using namespace cv;
using namespace std;

namespace {

void fillGrayHistogram(const Mat &image, size_t *histogram)
{
    std::fill(histogram, histogram + 256, 0);
    for(int y = 0; y < image.rows; ++y)
    {
        const uchar *pixels = image.ptr<uchar>(y);
        for(int x = 0; x < image.cols; ++x)
        {
            ++histogram[pixels[x]];
        }
    }
}

int findGrayAtCount(const size_t *histogram, size_t targetCount)
{
    size_t accumulated = 0;
    for(int gray = 0; gray < 256; ++gray)
    {
        accumulated += histogram[gray];
        if(accumulated > targetCount)
        {
            return gray;
        }
    }
    return 255;
}

void stretchGrayImage(const Mat &source, Mat &destination, double percent)
{
    size_t histogram[256];
    fillGrayHistogram(source, histogram);

    const size_t pixelCount = source.total();
    const size_t lowCut = static_cast<size_t>(static_cast<double>(pixelCount) * percent / 200.0);
    int lowGray = findGrayAtCount(histogram, lowCut);
    int highGray = 35;
    if(lowGray >= highGray)
    {
        lowGray = findGrayAtCount(histogram, 0);
        highGray = findGrayAtCount(histogram, pixelCount - 1);
    }

    Mat lookupTable(1, 256, CV_8U);
    for(int gray = 0; gray < 256; ++gray)
    {
        const int clippedGray = std::min(std::max(gray, lowGray), highGray);
        lookupTable.at<uchar>(0, gray) = highGray > lowGray
            ? static_cast<uchar>((clippedGray - lowGray) * 255.0 / (highGray - lowGray))
            : 0;
    }
    LUT(source, lookupTable, destination);
}

void applyGrayGain(const Mat &source, Mat &destination, double gain)
{
    if(gain == 1.0)
    {
        destination = source;
        return;
    }

    Mat lookupTable(1, 256, CV_8U);
    for(int gray = 0; gray < 256; ++gray)
    {
        const double adjusted = (static_cast<double>(gray) - 128.0) * gain + 128.0;
        lookupTable.at<uchar>(0, gray) = saturate_cast<uchar>(adjusted);
    }
    LUT(source, lookupTable, destination);
}

}

cv::Mat enhanceContrastPercent(const Mat &image, double percent, double contrastGain)
{
    Mat enhanced;
    Mat stretched;
    if(image.channels() == 3)
    {
        Mat yCrCb;
        cvtColor(image, yCrCb, COLOR_BGR2YCrCb);
        vector<Mat> channels;
        split(yCrCb, channels);
        stretchGrayImage(channels[0], stretched, percent);
        applyGrayGain(stretched, channels[0], contrastGain);
        merge(channels, yCrCb);
        cvtColor(yCrCb, enhanced, COLOR_YCrCb2BGR);
    }
    else
    {
        stretchGrayImage(image, stretched, percent);
        applyGrayGain(stretched, enhanced, contrastGain);
    }
    return enhanced;
}

std::string getAppFormatImageNameByCurrentTimeXJ(const int resultType, const int boardId, const int viewId, const int targetId, const std::string &sProductName,const std::string &sProductLot,const std::string &sCustomerEnd)
{

    std::string curTime = getTime();
    curTime.erase(std::remove(curTime.begin(), curTime.end(), ':'), curTime.end());
    std::string sFileName =  "C" + to_string(resultType) + "-TM" + curTime + "-B" + to_string(boardId) + 
                    "-V" + to_string(viewId) + "-T" + to_string(targetId) + "-" + sProductName + "-" + sProductLot + (sCustomerEnd.empty()? sCustomerEnd : (+ "-" + sCustomerEnd)) ;
    return sFileName;
}

void saveImage(const cv::Mat &image, const std::string &sImagePath, const std::string &sImageName, const std::string &sImageExt)
{
    CV_Assert(!image.empty());
    std::string sSvaeImage = sImagePath + "/" + sImageName + sImageExt;
    cv::imwrite(sSvaeImage, image);
}

std::string getTimeString(const time_t &ttime, const std::string &format, const std::chrono::system_clock::duration duration)
{
    struct tm mtime;
    char buffer[128];
    std::ostringstream oss;

#ifdef __linux__
    localtime_r(&ttime, &mtime);
#elif _WIN64
    localtime_s(&mtime, &ttime);
#endif
    strftime(buffer, sizeof(buffer), format.c_str(), &mtime);
    if (duration != std::chrono::system_clock::duration::zero())
    {
        std::ostringstream oss;
        oss << buffer << "." << std::setw(5) << std::setfill('0') << duration.count() / 10000;
        return oss.str().c_str();
    }
    else
    {
        return std::string(buffer);
    }
}

std::string getTime()
{
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::chrono::system_clock::duration duration = now.time_since_epoch();
    duration -= std::chrono::duration_cast<std::chrono::seconds>(duration);
    time_t ttime = std::chrono::system_clock::to_time_t(now);
    return getTimeString(ttime, "%Y%m%d-%H:%M:%S", duration);
}


MultiThreadImageSaveBase::MultiThreadImageSaveBase(const int maxBufferImageNumber):
        m_bIsHangUp(false),
        m_bIsStop(false),
        m_MaxQueueSize(maxBufferImageNumber)
{
    init();
}

MultiThreadImageSaveBase::~MultiThreadImageSaveBase()
{
    m_bIsStop = true;
    m_bIsHangUp = false;
    m_condV.notify_all();
    if(m_thread.joinable()) 
    {
		m_thread.join();
    }

}

void MultiThreadImageSaveBase::init()
{
    m_thread = thread(&MultiThreadImageSaveBase::runSaveImage, this);
}

bool MultiThreadImageSaveBase::isQueueEmpty()
{
    unique_lock<mutex> lck(m_mtx);
    return m_qImageData.empty();
}

void MultiThreadImageSaveBase::SetMaxBufferImageNumber(const int n)
{
    unique_lock<std::mutex> lck(m_mtx);
    m_MaxQueueSize =  n;
}

void MultiThreadImageSaveBase::AddImageData(const cv::Mat &image, const std::string &sImagePath, const std::string &sImageName, const std::string &sImageExt)
{
    unique_lock<std::mutex> lck(m_mtx);
    if(m_qImageData.size() > m_MaxQueueSize)
    {
        return;
    }

    ImgData data;
    data.sImagePath = sImagePath;
    data.sImageName = sImageName;
    data.sImageExt = sImageExt;
    data.image = image.clone();
    m_qImageData.enqueue(data);
}

void MultiThreadImageSaveBase::HangUpSaveThread()
{
    //unique_lock<std::mutex> lck(m_mtx);
    m_bIsHangUp = true;
}

void MultiThreadImageSaveBase::WakeUpSaveThread()
{
    unique_lock<mutex> lck(m_mtx);
    if(!m_qImageData.empty())
    {
        m_bIsHangUp = false;
        m_condV.notify_one();
    } 
}

bool MultiThreadImageSaveBase::runSaveImage()
{
    while (!m_bIsStop)
    {
        unique_lock<mutex> lck(m_mtx);
        if (m_qImageData.empty() || m_bIsHangUp)
        {
            m_condV.wait(lck);
        }

        ImgData imgData;
        m_qImageData.dequeue(imgData);
        if (imgData.sImageName.empty() || imgData.image.empty())
        {
            continue;
        }
        saveImage(imgData.image, imgData.sImagePath, imgData.sImageName, imgData.sImageExt);
        lck.unlock();
    }
    return true;
}

void drawMaxContour(Mat &src,Mat &dst,vector<Point2i> &maxContour,int thickness)
{
    dst=src.clone();
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(src, 
                    contours, 
                    hierarchy,
                    RetrievalModes::RETR_EXTERNAL,
                    ContourApproximationModes::CHAIN_APPROX_NONE);
    int  maxAreaIdx = 0;
    double area = 0.0;

    if (contours.size()==0)
    {
        return;
    }

    for( int i = 0; i < contours.size(); i++ )
    {
        double tempArea = contourArea( contours[i] );

        if (tempArea > area)
        {
            area = tempArea;
            maxAreaIdx = i;
        }
    }

    dst=0;
    drawContours(dst, 
                    contours,
                    maxAreaIdx,
                    Scalar(255),
                    thickness,
                    8,
                    hierarchy);
    maxContour=contours[maxAreaIdx];
}


vector<Vec3f> getCircles(Mat &gray)
{
    // smooth it, otherwise a lot of false circles may be detected
    Mat temp=gray.clone();
    GaussianBlur( temp, temp, Size(9, 9), 2, 2 );
    vector<Vec3f> circles;
    HoughCircles(temp, circles, HOUGH_GRADIENT,
                 2, temp.rows/4, 200, 100 );

    return circles;
}


void mergeMask(vector<Mat> &masks, Mat &dst)
{
    dst=masks[0].clone();
    for(size_t i=0;i<masks.size();++i)
    {
        bitwise_or(dst,masks[i],dst);
    }
}

bool isSumAreaNG(Mat &mask,int thresh)
{
    int totalArea=countNonZero(mask);
    //compare thresh with sum area of contours
    if (totalArea>=thresh)
        return true;
    else
        return false;
}

bool isMaxAreaNG(Mat &mask,double thresh)
{
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask, 
                    contours, 
                    hierarchy,
                    RetrievalModes::RETR_EXTERNAL,
                    ContourApproximationModes::CHAIN_APPROX_NONE);

    //find max contour
    double area = 0.0;
    for( int i = 0; i < contours.size(); i++ )
    {
        double tempArea = contourArea( contours[i] );
        if (tempArea > area)
        {
            area = tempArea;
        }
    }
    //compare thresh with max contour area
    if (area>=thresh)
        return true;
    else
        return false;
}

void cleanMask(Mat &mask,double thresh)
{

    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask, 
                    contours, 
                    hierarchy,
                    RetrievalModes::RETR_EXTERNAL,
                    ContourApproximationModes::CHAIN_APPROX_NONE);

    //draw contours which area larger than thresh
    for( int i = 0; i < contours.size(); i++ )
    {
        double tempArea = contourArea( contours[i] );
        if (tempArea > thresh)
        {
        drawContours(mask, 
                        contours,
                        i,
                        Scalar(255),
                        -1,
                        8,
                        hierarchy);
        }
    }

}


void checkContoursArea(Mat &mask)
{
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask, 
                    contours, 
                    hierarchy,
                    RetrievalModes::RETR_EXTERNAL,
                    ContourApproximationModes::CHAIN_APPROX_NONE);
    int  maxAreaIdx = 0;
    double area = 0.0;

    vector<double> areas;
    if (contours.size()==0)
    {
        return;
    }

    for( int i = 0; i < contours.size(); i++ )
    {
        double tempArea = contourArea( contours[i] );
        areas.push_back(tempArea);
    }
    sort(areas.rbegin(),areas.rend());
    for (auto v: areas)
        cout << "Algo " << v << endl;
}


void plotContours(const Mat &src,Mat &dst, int thickness, Scalar color)
{
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(src, 
                    contours, 
                    hierarchy,
                    RetrievalModes::RETR_EXTERNAL,
                    ContourApproximationModes::CHAIN_APPROX_NONE);

    if (contours.size()==0)
    {
        return;
    }
    if (dst.channels()==1)
    {
    cvtColor(dst,dst,COLOR_GRAY2BGR);
    }
 
    drawContours(dst,contours,-1,color);

}


bool selectChannel(const Mat &input,Mat& output,int channelIndex)
{ 
    if(channelIndex > input.channels()){return false;}
    vector<Mat> channels(input.channels());
    split(input,channels);
    output = channels[channelIndex];
    return true;
}


bool getOffsetPolyMasks(Mat& canvas,vector<Point2i>& offsets,vector<vector<Point2f>>& multipliers, Rect& objRect)
{
    if(offsets.size()!=multipliers.size()){return false;}
    
    vector<vector<Point2i>> polys;
    for(int i=0;i<offsets.size();++i)
    {
        vector<Point2i> poly;
        Point2i offset=offsets[i];
        vector<Point2f> mults=multipliers[i];
        for (int j=0;j<mults.size();++j){poly.emplace_back(offset.x+mults[j].x*objRect.width, offset.y+mults[j].y*objRect.height);}
        polys.push_back(poly);
    }
    
    drawContours(canvas,polys,-1,Scalar(255),-1);
    return true;
}

bool getMaxContour(const vector<vector<Point>>& contours, int &maxAreaIdx, float& maxContourArea)
{
    maxAreaIdx = -1;
    maxContourArea = 0.0;
    for (int i = 0; i != contours.size(); i++)
    {
        double tempArea = contourArea(contours[i]);
        if (tempArea > maxContourArea)
        {
            maxContourArea = tempArea;
            maxAreaIdx = i;
        }
    }
    return true;
}

bool findHorizontalEdge(const cv::Mat &roiImage, int &x, int iThresh, bool bIsReverse, bool bIsDarkLight)
{
     x  = -1;
    Mat grayImage, rowImage;
    if(roiImage.channels() != 1)
    {
        cvtColor(roiImage, grayImage, COLOR_BGR2GRAY);
    }
    else
    {
        grayImage = roiImage;
    }
    cvtColor(roiImage, grayImage, COLOR_BGR2GRAY);
    reduce(grayImage, rowImage, 0, cv::REDUCE_AVG, CV_32F);
    if(!bIsReverse)
    {
        for(int i = 0; i != rowImage.cols; ++i)
        {
            float pV = rowImage.at<float>(0, i);
            if(bIsDarkLight ? (pV >= iThresh):(pV < iThresh)) 
            {
                x = i;
                break;
            }
        }
    }
    else
    {
        for(int i = rowImage.cols-1; i > 0; --i)
        {
            float pV = rowImage.at<float>(0, i);
            if(bIsDarkLight ? (pV >= iThresh):(pV < iThresh)) 
            {
                x = i;
                break;
            }
        }
    }
    return x != -1;
}

bool findVerticalEdge(const Mat &roiImage, int &y, int iThresh, bool bIsReverse, bool bIsDarkLight)
{
    y = -1;
    Mat grayImage, colImage;
    if(roiImage.channels() != 1)
    {
        cvtColor(roiImage, grayImage, COLOR_BGR2GRAY);
    }
    else
    {
        grayImage = roiImage;
    }
    
    reduce(grayImage, colImage, 1, REDUCE_AVG, CV_32F);
    if(!bIsReverse)
    {
        for(int i = 0; i != colImage.rows; ++i)
        {
            float pV = colImage.at<float>(i, 0);
            if(bIsDarkLight ? (pV >= iThresh):(pV < iThresh)) 
            {
                y = i;
                break;
            }
        }
    }
    else
    {
        for(int i = colImage.rows-1; i > 0; --i)
        {
            float pV = colImage.at<float>(i, 0);
            if(bIsDarkLight ? (pV >= iThresh):(pV < iThresh)) 
            {
                y = i;
                break;
            }
        }
    }
    return y != -1;
}

Mat makeSquareImage(const Mat &image)
{
    const int w = image.cols;
    const int h = image.rows;
    if(w < h)
    {
        Mat dstImage;
        Mat mask = Mat::zeros(Size(h - w, h), image.type());
        hconcat(image, mask, dstImage);
        return dstImage;
    }
    else if(h < w)
    {
        Mat dstImage;
        Mat mask = Mat::zeros(Size(w, w - h), image.type());
        vconcat(image, mask, dstImage);
        return dstImage;
    }
    return image;
}

bool xjTemplateMatch(const cv::Mat &image, const cv::Mat &templImage, cv::Rect &matchRC, const float score, const float scale)
{
    Mat resizedImage;
    resize(image, resizedImage, Size(0,0), scale, scale);
    Mat matchResult(resizedImage.rows - templImage.rows + 1, resizedImage.cols - templImage.cols + 1, CV_32FC1);
    matchTemplate(resizedImage, templImage, matchResult, TM_CCOEFF_NORMED);
    double dMaxVal; //分数最大值
    Point ptMaxLoc; //最大值坐标
    minMaxLoc(matchResult, 0, &dMaxVal, 0, &ptMaxLoc); //寻找结果矩阵中的最大值
    if(dMaxVal >= score)
    {
        matchRC = Rect(ptMaxLoc.x/scale, ptMaxLoc.y/scale, templImage.cols/scale, templImage.rows/scale);
        return true;
    }
    return false;
}

/// @brief 利用局部阈值分割图像(动态阈值)
/// @param src  输入图像
/// @param srcMean 输入平滑后的图像
/// @param result 分割后区域
/// @param offset  灰度值偏移量（对比度）
/// @param LightDark 提取区域类型（ ‘light’, ‘dark’, ‘equal’, ‘not_equal’）
/// @return void
void DynThreshold(const cv::Mat &src, const cv:: Mat &srcMean, cv::Mat *result, int offset, int LightDark)
{
        if (src.empty() || srcMean.empty() || offset == 0)
        {
            return;
        }
        int Row = src.rows;
        int Col = src.cols;
        int SubVal = 0; // 临时变量：两张图像像素差
        // 开始遍历像素
        for (int i = 0; i < Row; i++)
        {
            const uchar *datasrc = src.ptr<uchar>(i);         // 获取行指针 指针访问图像像素
            const uchar *datasrcMean = srcMean.ptr<uchar>(i); // 获取行指针 指针访问图像像素
            uchar *dataresult = result->ptr<uchar>(i);        // 获取行指针 指针访问图像像素
            for (int j = 0; j < Col; j++)
            {
                switch (LightDark)
                {
                case 1:
                    SubVal = datasrc[j] - datasrcMean[j];
                    if (SubVal >= offset)
                    {
                        dataresult[j] = 255;
                    }
                    break;
                case 2:
                    SubVal = datasrcMean[j] - datasrc[j];
                    if (SubVal >= offset)
                    {
                        dataresult[j] = 255;
                    }
                    break;
                case 3:
                    SubVal = datasrc[j] - datasrcMean[j];
                    if (SubVal >= -offset && SubVal <= offset)
                    {
                        dataresult[j] = 255;
                    }
                    break;
                case 4:
                    SubVal = datasrc[j] - datasrcMean[j];
                    if (SubVal <= -offset && SubVal >= offset)
                    {
                        dataresult[j] = 255;
                    }
                    break;
                default:
                    break;
                }
            }
        }
}

void toColorImage(cv::Mat &src)
{
    if (src.channels() == 1) {
        Mat dst;
        cvtColor(src, dst, COLOR_GRAY2BGR);
        src = dst;
    }
}

void toColorImage(const cv::Mat &src, cv::Mat& dst, const bool isClone)
{
    if (src.channels() == 1) {
        cvtColor(src, dst, COLOR_GRAY2BGR);
    } else {
        dst = isClone ? src.clone() : src;
    }
}

void toGrayImage(cv::Mat &src)
{
    if (src.channels() == 3) {
        Mat dst;
        cvtColor(src, dst, COLOR_BGR2GRAY);
        src = dst;
    }
}

void toGrayImage(const cv::Mat &src, cv::Mat& dst, const bool isClone)
{
    if (src.channels() == 3) {
        cvtColor(src, dst, COLOR_BGR2GRAY);
    } else {
        dst = isClone ? src.clone() : src;
    }
}

CaliperTool::CaliperTool() {
    // 初始化默认参数
    m_params.roi = Rect(0, 0, 100, 100);
}

CaliperTool::~CaliperTool() {}

void CaliperTool::setParams(const CaliperParams& params) {
    m_params = params;
}

CaliperParams CaliperTool::getParams() const {
    return m_params;
}

void CaliperTool::setImage(const Mat& image) {
    m_image = image;
    // if (m_image.channels() == 3) {
    //     cvtColor(m_image, m_image, COLOR_BGR2GRAY);
    // }
}

Mat CaliperTool::getROI(const Mat& image) {
    // 确保ROI在图像范围内
    Rect validROI = m_params.roi & Rect(0, 0, image.cols, image.rows);
    if (validROI.area() <= 0) {
        throw runtime_error("Invalid ROI");
    }
    return image(validROI);
}

// 计算投影曲线
Mat CaliperTool::computeProjection(const Mat& roi) {
    Mat projection;
    
    // 根据ROI尺寸决定投影方向
    // 如果宽度大于高度，沿水平方向投影（垂直边缘检测）
    // 如果高度大于宽度，沿垂直方向投影（水平边缘检测）
    if (roi.cols >= roi.rows) {
        // 水平投影：按列压缩
        reduce(roi, projection, 0, REDUCE_AVG, CV_32F);
    } else {
        // 垂直投影：按行压缩
        reduce(roi, projection, 1, REDUCE_AVG, CV_32F);
    }
    
    return projection;
}

// 自动选择平滑参数
void CaliperTool::autoSelectSmoothParams(const Mat& projection) {
    // 提取信号
    vector<float> signal;
    signal.assign(projection.begin<float>(), projection.end<float>());
    
    if (signal.size() < 10) {
        m_params.smoothKsize = 3;
        m_params.smoothSigma = 0.8;
        return;
    }
    
    // 1. 检测边缘点
    vector<int> edgePositions;
    float threshold = 20.0f;
    float maxGradient = 0;
    
    for (size_t i = 2; i < signal.size() - 2; i++) {
        float grad = abs(signal[i+1] - signal[i-1]);
        if (grad > maxGradient) maxGradient = grad;
    }
    
    // 自适应阈值：最大梯度的40%
    float adaptiveThreshold = maxGradient * 0.4f;
    
    for (size_t i = 2; i < signal.size() - 2; i++) {
        float grad = abs(signal[i+1] - signal[i-1]);
        if (grad > adaptiveThreshold) {
            edgePositions.push_back(i);
        }
    }
    
    // 2. 计算边缘间距
    if (edgePositions.size() >= 2) {
        vector<int> distances;
        for (size_t i = 1; i < edgePositions.size(); i++) {
            int dist = edgePositions[i] - edgePositions[i-1];
            if (dist > 0) distances.push_back(dist);
        }
        
        if (!distances.empty()) {
            // 取最小间距（最精细的特征）
            int minDist = *min_element(distances.begin(), distances.end());
            
            // 核大小 = 最小间距的1/3，确保能分开相邻边缘
            int ksize = max(3, minDist / 3);
            ksize = ksize % 2 == 0 ? ksize + 1 : ksize; // 确保奇数
            ksize = min(31, max(3, ksize));
            
            m_params.smoothKsize = ksize;
            
            // 使用OpenCV推荐公式计算sigma
            m_params.smoothSigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8;
            
            // 3. 根据噪声水平调整
            float noiseLevel = 0;
            for (size_t i = 2; i < signal.size() - 2; i++) {
                float diff = abs(signal[i] - signal[i-1]) + abs(signal[i+1] - signal[i]);
                noiseLevel += diff;
            }
            noiseLevel /= signal.size();
            
            // 如果噪声大，增大sigma
            if (noiseLevel > 50) {
                m_params.smoothSigma *= 1.3;
            }
            
            return;
        }
    }
    
    // 默认参数
    m_params.smoothKsize = 5;
    m_params.smoothSigma = 1.5;
}

// 平滑投影曲线
Mat CaliperTool::smoothProjection(const Mat& projection) {
    if (m_params.autoSmooth) {
        autoSelectSmoothParams(projection);
    }
    
    Mat smoothProj;
    GaussianBlur(projection, smoothProj, 
                 Size(m_params.smoothKsize, 1), 
                 m_params.smoothSigma);
    
    m_smoothProjection = smoothProj.clone();
    return smoothProj;
}

// 计算梯度
float CaliperTool::computeGradient(const Mat& projection, int index) {
    if (index <= 0 || index >= projection.cols - 1) return 0;
    
    float left = projection.at<float>(0, index - 1);
    float right = projection.at<float>(0, index + 1);
    return abs(right - left);
}

// 检测边缘类型
EdgeType CaliperTool::detectEdgeType(const Mat& projection, int index) {
    if (index <= 0 || index >= projection.cols - 1) return EDGE_BOTH;
    
    float left = projection.at<float>(0, index - 1);
    float right = projection.at<float>(0, index + 1);
    
    if (right > left) return EDGE_RISING;
    else if (left > right) return EDGE_FALLING;
    else return EDGE_BOTH;
}

// 亚像素精度校正（通过抛物线拟合）
float CaliperTool::subpixelCorrection(const Mat& projection, int index) {
    if (index < 1 || index >= projection.cols - 1) return 0;
    
    float y0 = projection.at<float>(0, index - 1);
    float y1 = projection.at<float>(0, index);
    float y2 = projection.at<float>(0, index + 1);
    
    // 抛物线拟合求峰值位置
    float denom = (y0 - 2*y1 + y2);
    if (abs(denom) < 1e-6) return 0;
    
    float offset = (y0 - y2) / (2 * denom);
    return offset;
}

// 边缘检测
vector<EdgePoint> CaliperTool::detectEdges(const Mat& projection) {
    vector<EdgePoint> edges;
    // 1.检查信号维度并获取有效长度
    int signalLength = 0;
    bool isRowVector = false;
    
    if (projection.rows == 1 && projection.cols > 0) {
        signalLength = projection.cols;
        isRowVector = true;
    } else if (projection.cols == 1 && projection.rows > 0) {
        signalLength = projection.rows;
        isRowVector = false;
    } else {
        // 无效的投影数据
        return edges;
    }

    if (signalLength < 3) return edges;
    
    // 2. 提取信号数据到统一格式（行向量）
    vector<float> signal;
    if (isRowVector) {
        // 直接从行向量复制
        signal.assign(projection.ptr<float>(0), 
                      projection.ptr<float>(0) + signalLength);
    } else {
        // 从列向量复制
        signal.reserve(signalLength);
        for (int i = 0; i < signalLength; i++) {
            signal.push_back(projection.at<float>(i, 0));
        }
    }

    // 3. 计算梯度（使用统一的信号数组）
    vector<float> gradients(signalLength, 0);
    float maxGradient = 0;
    
    for (int i = 1; i < signalLength - 1; i++) {
        gradients[i] = abs(signal[i+1] - signal[i-1]);
        // cout << "grad " << i << " " << gradients[i] << endl;
        if (gradients[i] > maxGradient) maxGradient = gradients[i];
    }
    
    // 4. 自适应阈值
    float avgGrad = 0;
    for (int i = 1; i < signalLength - 1; i++) {
        avgGrad += gradients[i];
    }
    avgGrad = avgGrad / (signalLength - 2);
    // cout << "avgGrad:" << avgGrad << endl;
    
    float threshold = max(m_params.edgeThreshold, avgGrad * 2.0f);
    if (maxGradient < threshold) {
        return edges;
    }

    // 5. 非极大值抑制
    vector<int> candidates;
    for (int i = 2; i < signalLength - 2; i++) {
        if (gradients[i] > threshold && 
            gradients[i] >= gradients[i-1] && 
            gradients[i] >= gradients[i+1]) {
            candidates.push_back(i);
        }
    }
    
    // 6. 边缘类型检测和过滤
    for (int pos : candidates) {
        // 使用信号数组判断边缘类型
        EdgeType type;
        if (signal[pos+1] > signal[pos-1]) {
            type = EDGE_RISING;
        } else if (signal[pos-1] > signal[pos+1]) {
            type = EDGE_FALLING;
        } else {
            type = EDGE_BOTH;
        }
        // cout << "type:" << type << endl; 
        
        if (m_params.edgeType == EDGE_BOTH || m_params.edgeType == type) {
            EdgePoint edge;
            edge.position = pos;
            edge.gradient = gradients[pos];
            edge.intensity = signal[pos];
            edge.type = type;
        
            // 亚像素精度（使用信号数组）
            if (m_params.subpixelPrecision) {
                float offset = 0;
                if (pos > 0 && pos < signalLength - 1) {
                    float y0 = signal[pos-1];
                    float y1 = signal[pos];
                    float y2 = signal[pos+1];
                    float denom = (y0 - 2*y1 + y2);
                    if (abs(denom) > 1e-6) {
                        offset = (y0 - y2) / (2 * denom);
                    }
                }
                edge.position += offset;
            }
            
            edges.push_back(edge);
        }
    }

    // 7. 按位置排序
    sort(edges.begin(), edges.end(), 
         [](const EdgePoint& a, const EdgePoint& b) { 
             return a.position < b.position; 
         });
    
    // 8. 合并近距离边缘
    vector<EdgePoint> filteredEdges;
    for (size_t i = 0; i < edges.size(); i++) {
        if (filteredEdges.empty() || 
            edges[i].position - filteredEdges.back().position > m_params.minEdgeDistance) {
            filteredEdges.push_back(edges[i]);
        }
    }
    
    return filteredEdges;
}

// 测量距离
MeasurementResult CaliperTool::measureDistance(const vector<EdgePoint>& edges) {
    MeasurementResult result;
    result.success = false;
    result.confidence = 0;
    
    if (edges.size() < 2) {
        result.errorMessage = "Not enough edges detected";
        return result;
    }
    
    // 选择最强的一对边缘
    int startIdx = 0;
    int endIdx = edges.size() - 1;
    float maxGradient = 0;
    
    // 寻找最合适的边缘对
    for (size_t i = 0; i < edges.size() - 1; i++) {
        float dist = edges[i+1].position - edges[i].position;
        if (dist >= m_params.minEdgeDistance && dist <= m_params.maxEdgeDistance) {
            float strength = edges[i].gradient + edges[i+1].gradient;
            if (strength > maxGradient) {
                maxGradient = strength;
                startIdx = i;
                endIdx = i + 1;
            }
        }
    }
    
    if (maxGradient == 0) {
        result.errorMessage = "No valid edge pair found";
        return result;
    }

    // 计算图像坐标时要考虑投影方向
    bool isHorizontalProjection = (m_params.roi.width >= m_params.roi.height);
    
    if (isHorizontalProjection) {
        // 水平投影：边缘位置对应x坐标
        result.startPoint = Point2f(edges[startIdx].position, 0) + 
                            Point2f(m_params.roi.x, m_params.roi.y);
        result.endPoint = Point2f(edges[endIdx].position, 0) + 
                          Point2f(m_params.roi.x, m_params.roi.y);
    } else {
        // 垂直投影：边缘位置对应y坐标
        result.startPoint = Point2f(0, edges[startIdx].position) + 
                            Point2f(m_params.roi.x, m_params.roi.y);
        result.endPoint = Point2f(0, edges[endIdx].position) + 
                          Point2f(m_params.roi.x, m_params.roi.y);
    }

    
    // 计算距离
    float pixelDistance = abs(edges[endIdx].position - edges[startIdx].position);
    
    // 计算图像坐标
    Point2f roiStart;
    Point2f roiEnd;
    
    if (m_params.roi.width >= m_params.roi.height) {
        // 水平方向测量
        roiStart = Point2f(edges[startIdx].position, 0);
        roiEnd = Point2f(edges[endIdx].position, 0);
    } else {
        // 垂直方向测量
        roiStart = Point2f(0, edges[startIdx].position);
        roiEnd = Point2f(0, edges[endIdx].position);
    }
    
    // 转换为图像坐标
    result.startPoint = roiStart + Point2f(m_params.roi.x, m_params.roi.y);
    result.endPoint = roiEnd + Point2f(m_params.roi.x, m_params.roi.y);
    result.distance = pixelDistance;
    result.edges = {edges[startIdx], edges[endIdx]};
    result.success = true;
    
    // 计算置信度
    float confidence = (edges[startIdx].gradient + edges[endIdx].gradient) / 200.0f;
    result.confidence = min(1.0f, max(0.0f, confidence));
    
    return result;
}

// 主测量函数
MeasurementResult CaliperTool::measure() {
    try {
        // 1. 获取ROI
        m_roi = getROI(m_image);
        if (m_roi.channels() == 3) {
            cvtColor(m_roi, m_roi, COLOR_BGR2GRAY);
        }
        if (m_roi.empty()) {
            MeasurementResult result;
            result.success = false;
            result.errorMessage = "Empty ROI";
            return result;
        }
        
        // 2. 计算投影
        m_projection = computeProjection(m_roi);
        
        // 3. 平滑投影
        m_smoothProjection = smoothProjection(m_projection);
        
        // 4. 边缘检测
        vector<EdgePoint> edges = detectEdges(m_smoothProjection);
        
        // 5. 测量
        return measureDistance(edges);
        
    } catch (const exception& e) {
        MeasurementResult result;
        result.success = false;
        result.errorMessage = e.what();
        return result;
    }
}

// 绘制结果
void CaliperTool::drawResult(Mat& image, const MeasurementResult& result, 
                             const Scalar& color) {
    if (!result.success || image.empty()) return;
    
    // 绘制测量线
    line(image, result.startPoint, result.endPoint, color, 2);
    
    // 绘制起始点和终点
    circle(image, result.startPoint, 5, Scalar(0, 0, 255), -1);
    circle(image, result.endPoint, 5, Scalar(0, 0, 255), -1);
    
    // 显示距离
    Point textPos = (result.startPoint + result.endPoint) / 2;
    textPos.y -= 10;
    char text[50];
    sprintf(text, "%.2f px", result.distance);
    putText(image, text, textPos, FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
}

// 绘制投影曲线（调试用）
Mat CaliperTool::drawProjectionCurve(const Mat& projection, 
                                     const vector<EdgePoint>& edges) {
    if (projection.empty()) return Mat();
    
    int height = 300;
    int width = projection.cols;
    Mat curve(height, width, CV_8UC3, Scalar(255, 255, 255));
    
    // 归一化投影值
    double minVal, maxVal;
    minMaxLoc(projection, &minVal, &maxVal);
    float range = maxVal - minVal;
    
    if (range < 1) range = 1;
    
    // 绘制曲线
    for (int i = 0; i < projection.cols - 1; i++) {
        float val1 = (projection.at<float>(0, i) - minVal) / range * (height - 20) + 10;
        float val2 = (projection.at<float>(0, i+1) - minVal) / range * (height - 20) + 10;
        
        line(curve, Point(i, height - val1), Point(i+1, height - val2), 
             Scalar(255, 0, 0), 2);
    }
    
    // 绘制检测到的边缘
    for (const auto& edge : edges) {
        float val = (edge.intensity - minVal) / range * (height - 20) + 10;
        circle(curve, Point(edge.position, height - val), 5, 
               Scalar(0, 0, 255), -1);
        
        // 标注位置
        char text[20];
        sprintf(text, "%.1f", edge.position);
        putText(curve, text, Point(edge.position - 10, 20), 
                FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
    }
    
    return curve;
}
