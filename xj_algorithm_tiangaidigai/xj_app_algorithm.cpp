#include "xj_app_algorithm.h"
#include "xj_algorithm.h"

using namespace cv;
using namespace std;


XJAppAlgorithm::XJAppAlgorithm(map<int, float> &mapAutoUpdateParams):m_pBase(nullptr)
{
    XJAlgorithm *p = (XJAlgorithm *)m_pBase;
    if( p!= nullptr)
    {
        delete p;
        p = nullptr;
    }

    m_pBase = new XJAlgorithm(mapAutoUpdateParams);
}

XJAppAlgorithm::~XJAppAlgorithm()
{
    XJAlgorithm *p = (XJAlgorithm *)m_pBase;
    if( p!= nullptr)
    {
        delete p;
        p = nullptr;
    }
}

bool XJAppAlgorithm::init(const stConfigParamsA& stParamsA, const stConfigParamsB& stParamsB)
{
    auto* algorithm = static_cast<XJAlgorithm*>(m_pBase);
    return algorithm && algorithm->init(stParamsA, stParamsB);
}

bool XJAppAlgorithm::setContext(int logicId)
{
    auto* algorithm = static_cast<XJAlgorithm*>(m_pBase);
    return algorithm && algorithm->setContext(logicId);
}

std::vector<std::vector<int>> XJAppAlgorithm::detectAnalyze(const cv::Mat &image, cv::Mat &processedImage, std::vector<cv::Mat> &vTargetImage, const int productCount, const int nCaptureTimes, std::string &resultQR, std::vector<std::vector<std::string>> &defectInformations)
{
    XJAlgorithm *pXJAlgorithm = (XJAlgorithm *)m_pBase;
    return pXJAlgorithm->detectAnalyze(image, processedImage, vTargetImage, productCount, nCaptureTimes, resultQR, defectInformations);
}
