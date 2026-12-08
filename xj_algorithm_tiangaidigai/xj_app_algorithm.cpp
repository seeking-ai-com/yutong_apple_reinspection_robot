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

bool XJAppAlgorithm::init(const stConfigParamsA &stParamsA, const stConfigParamsB &stParamsB)
{
    XJAlgorithm *pXJAlgorithm = (XJAlgorithm *)m_pBase;
    return pXJAlgorithm && pXJAlgorithm->init(stParamsA, stParamsB);
}

void XJAppAlgorithm::setContext(const int logicId)
{
    XJAlgorithm *pXJAlgorithm = (XJAlgorithm *)m_pBase;
    if (pXJAlgorithm)
    {
        pXJAlgorithm->setContext(logicId);
    }
}

std::vector<std::vector<int>> XJAppAlgorithm::detectAnalyze(const cv::Mat &image, cv::Mat &processedImage, std::vector<cv::Mat> &vTargetImage, const int productCount, const int nCaptureTimes, std::string &resultQR, std::vector<std::vector<std::string>> &defectInformations)
{
    XJAlgorithm *pXJAlgorithm = (XJAlgorithm *)m_pBase;
    return pXJAlgorithm->detectAnalyze(image, processedImage, vTargetImage, productCount, nCaptureTimes, resultQR, defectInformations);
}
