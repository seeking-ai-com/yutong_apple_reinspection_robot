#include "utils.h"

using namespace cv;
using namespace std;

// std::string getAppFormatImageNameByCurrentTimeXJ(const int resultType, const int boardId, const int viewId, const int targetId, const std::string &sProductName,const std::string &sProductLot,const std::string &sCustomerEnd)
// {
//     std::string curTime = getTime();
//     curTime.erase(std::remove(curTime.begin(), curTime.end(), ':'), curTime.end());
//     std::string sFileName =  "C" + to_string(resultType) + "-TM" + curTime + "-B" + to_string(boardId) + 
//                     "-V" + to_string(viewId) + "-T" + to_string(targetId) + "-" + sProductName + "-" + sProductLot + (sCustomerEnd.empty()? sCustomerEnd : (+ "-" + sCustomerEnd)) ;
//     return sFileName;
// }

// std::string getAppFormatImageNameByCurrentTimeXJ(const std::string& result, int iProductNumber, int boardId, const std::string& pingYin, int m_nCaptureImageTimes)
// {

//     std::string curTime = getTime();
//     curTime.erase(std::remove(curTime.begin(), curTime.end(), ':'), curTime.end());
//     std::string sFileName =  result +'-'+to_string(iProductNumber) +  "-B" + to_string(boardId) +"-"+pingYin+"-"+to_string(m_nCaptureImageTimes)+ "-TM" + curTime;
//     return sFileName;
// }

std::string getAppFormatImageNameByCurrentTimeXJ(const std::string& sTime, const std::string& result, int iProductNumber, int boardId, const std::string& pingYin, int m_nCaptureImageTimes, const std::string& sCustomerEnd)
{

    std::string sFileName =  result +'-'+to_string(iProductNumber) +  "-B" + to_string(boardId) +"-"+pingYin+"-"+to_string(m_nCaptureImageTimes)+ "-TM" + sTime;

    if (!sCustomerEnd.empty())
    {
        sFileName += ("-" + sCustomerEnd);
    }
    return sFileName;
}

std::string convertToInitials(const std::string& input, const boost::property_tree::ptree& pt) {
    std::string initials;
    for (size_t i = 0; i < input.length();) {
        // 处理 UTF-8 编码的中文字符
        if ((input[i] & 0xC0) == 0x80) {
            ++i;
            continue;
        }
        size_t len = 1;
        if ((input[i] & 0xE0) == 0xC0) len = 2;
        else if ((input[i] & 0xF0) == 0xE0) len = 3;
        else if ((input[i] & 0xF8) == 0xF0) len = 4;

        std::string chineseChar = input.substr(i, len);
        auto initial = pt.get_optional<std::string>(chineseChar);
        if (initial) {
            initials += *initial;
        }
        i += len;
    }
    return initials;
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
    m_condV.notify_one();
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
    if(m_qImageData.size() > m_MaxQueueSize || image.empty())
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
    unique_lock<std::mutex> lck(m_mtx);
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
    try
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
    }
    catch(const std::exception& e)
    {
        std::cerr << "App " << e.what() << '\n';
        return false;
    }
    return true;
}

std::string getUnixTime(const std::string& sTimeStr)
{
    if (sTimeStr.empty())
    {
        return "";
    }
    
    //时间字符串转成UNIX时间戳
    struct tm tm; 
    memset(&tm, 0, sizeof(tm));
    sscanf(sTimeStr.c_str(), "%d-%d-%d %d:%d:%d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday, &tm.tm_hour, &tm.tm_min, &tm.tm_sec);
    tm.tm_year -= 1900;
    tm.tm_mon--;

    std::stringstream stss;
    const time_t ptm_st = mktime(&tm);
    return to_string(ptm_st);
}

bool is_double_equal(const double& x1, const double& x2, const double& precision)
{
    return fabs(x1 - x2) < precision;
}

std::string appendFieldToPath(const std::string& sPath, const std::string& sField, const std::string sJoinStr)
{
    size_t lastSlash = sPath.find_last_of("/\\");
    std::string dirPart = (lastSlash == std::string::npos) ? "" : sPath.substr(0, lastSlash + 1);
    std::string fileName = (lastSlash == std::string::npos) ? sPath : sPath.substr(lastSlash + 1);

    size_t dotPos = fileName.find_last_of('.');
    std::string nameOnly, extPart;

    if (dotPos == std::string::npos) {
        // 无后缀
        nameOnly = fileName;
        extPart = "";
    } else {
        // 有后缀，拆分
        nameOnly = fileName.substr(0, dotPos);
        extPart = fileName.substr(dotPos);
    }

    // 拼接：目录 + 文件名 + 连接符 + 字段 + 后缀
    return dirPart + nameOnly + sJoinStr + sField + extPart;
}


