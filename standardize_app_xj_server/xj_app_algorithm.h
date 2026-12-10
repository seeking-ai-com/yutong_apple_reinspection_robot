
#ifndef XJ_APP_AGORITHM_H
#define XJ_APP_AGORITHM_H

#include <string>
#include <map>
#include <memory>
#include <iostream>
#include "utils.h"

//UI参数
struct stConfigParamsA
{
    //基本参数
    std::string sProductName;
    std::string sProductLot;
    int runStatus;
    int phase;
    int saveImageType;
    int viewId;
    int boardId;
    int logicId;
    std::vector<int> logicIds; ///< 当前物理相机负责的逻辑面，按协议顺序排列。
    int numTargetInView;
    std::shared_ptr<MultiThreadImageSaveBase> pSaveImageMultiThread;

    //瑕疵检测参数
    std::map<int, float> fParams;

    //画框参数
    std::map<int, std::vector<cv::Rect>> mapBox;
};

//非UI参数结构体
struct stConfigParamsB
{
    std::map<std::string, float> fParams;
    std::map<std::string, std::string> strParams;
    std::map<std::string, std::vector<float>> vecFParams;
    std::vector<std::string> vCameraNames;
};

class XJAppAlgorithm
{
public:
    XJAppAlgorithm(std::map<int, float> &mapAutoUpdateParams);
    ~XJAppAlgorithm();

    /**
     * @brief 初始化各逻辑面的参数，并按运行模式决定是否加载模型。
     * @param stParamsA 产品和逻辑面参数。
     * @param stParamsB 工控机算法配置。
     * @return 初始化成功时返回 true。
     */
    bool init(const stConfigParamsA& stParamsA, const stConfigParamsB& stParamsB);
    /**
     * @brief 应用指定逻辑面的参数和已加载的模型。
     * @param logicId 逻辑面编号。
     * @return 逻辑面切换成功时返回 true。
     */
    bool setContext(int logicId);
    std::vector<std::vector<int>> detectAnalyze(const cv:: Mat &image, cv::Mat &processedImage, std::vector<cv::Mat> &vTargetImage, const int productCount, const int nCaptureTimes, std::string &resultQR, std::vector<std::vector<std::string>> &defectInformations);

private:
    void *m_pBase;
};


#endif //XJ_APP_AGORITHM_H
