#ifndef XJ_AGORITHM_H
#define XJ_AGORITHM_H

#include <string>
#include <map>
#include <memory>
#include <unordered_map>
#include <opencv2/opencv.hpp>
#include <opencv2/freetype.hpp>
#include <iostream>
#include <fstream>
// #include <boost/json.hpp>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <ZXing/ReadBarcode.h>
#include "xj_app_algorithm.h"
#include "tensorrt_engine_base.h"

#include <ctime>
#include <sstream>
#include <iomanip>
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#define ACCESS(path, mode) access(path, mode)
#define MKDIR(path) mkdir(path, 0755)

namespace color_spot {
class Detector;
}

class XJAlgorithm
{
public:
    XJAlgorithm(std::map<int, float> &mapAutoUpdateParams);
    ~XJAlgorithm();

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
    struct AEnhanceModelConfig
    {
        int numCategory = 0;
        float nmsThreshold = 0.0f;
        std::vector<float> minProbabilities;
        std::vector<float> minAreas;
        int graySampleX = 0;
        int graySampleY = 0;
        int grayThreshold = 0;
    };

    std::string getLayeredModelPath();
    std::string getLogicModelPath(const int logicId) const;
    /**
     * @brief 为逻辑面实例化独立的检测模型。
     * @param logicId 逻辑面编号。
     * @param path 已解析的模型文件路径。
     * @return 模型加载成功时返回 true。
     */
    bool loadLogicEngine(const int logicId, const std::string &path);
    bool reloadDefectThresholds(const std::string& modelPath);
    bool reloadColorSpotDetectors();
    bool reloadAEnhanceModel(bool productChanged);
    bool loadAEnhanceModelConfig(const std::string& modelPath, AEnhanceModelConfig& config) const;
    bool isAEnhanceCamera();
    std::string resolveColorSpotConfigPath(const std::string& fileName) const;
    bool locateBox(const cv::Mat& image, cv::Rect &box);
    bool extractROI(const cv::Mat &roiImage, const cv::Rect &roiRect, std::vector<cv::Rect> &vTargetRect, std::vector<cv::Mat> &vTargetImage);

    cv::Mat preprocessImage(const cv::Mat &roiImage);
    bool detectByDL(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &targetImage, std::vector<int> &defectResult, cv::Mat &processedImage);
    bool detectAEnhanceDefect(const cv::Mat &target1024, const cv::Mat &roiImage, const cv::Rect &roiRect, std::vector<int> &defectResult, cv::Mat &processedImage);
    bool detectColorSpot(const cv::Mat &image, std::vector<int> &defectResult, cv::Mat &processedImage);
   
    bool detectCharacter(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectTiaoxingma(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectLogo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectLogoHunliao(const cv::Mat& image, cv::Mat &processedImage);

    bool locateNeituoGapROI(const cv::Mat& image, const cv::Rect &roiRC,  cv::Rect &dstRC, const int nCaptureTimes);
    bool locateNeituoSideGapROI(const cv::Mat& image, const cv::Rect &roiRC,  cv::Rect &leftRC, cv::Rect &rightRC);
    bool detectNeituoGap(const cv::Mat& image, const cv::Rect &roiRC, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectNeiDuanHunliao(const cv::Mat& image, cv::Mat &processedImage);
    bool detectYoubaohumo(const cv::Mat& image, cv::Mat &processedImage);

    bool detectMianZhiHunLiao(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectMianZhiHunLiaoEmb(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectTianGaiErDuo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectPingKaYiChang(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectWuTiaoXingMa(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectDiGaiErDuo(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectDiGaiNeiChangHeight(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectDiGaiBaoHuMo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectTianGaiBaoHuMo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool checkBoundary(const cv::Mat &image, cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool isDisableDet(const float defectType);
    bool detectQR(const cv::Mat &image, std::string &resultQR);
    bool detectLengJiao(const cv::Mat &srcImage, const cv::Rect &roiRect, cv::Mat &targetImage, std::vector<int> &targetDefectResult, cv::Mat &processedImage, const int nCaptureTimes);
    int detectA1PhotometricStereo(const cv::Mat& image, const int nCaptureTimes, cv::Mat& outputImage);
    int detectWordopPhotometricStereo(const cv::Mat& image, const int nCaptureTimes, cv::Mat& outputImage);
    std::tm safeLocalTime(std::time_t time);
    void writeTXT(const std::string& basePath, const std::string& content);
    /*
    @brief: 判断当前工位是否是指定表面的相机工位
    @param: sSurface[in] 输入的产品表面类型，如外长(WAICHANG)等
            index[in] 可以指定该表面相机的序号，如index=1，指外长工位第2个相机，若index<0,则指该表面所有相机
    @return:返回结果，true是指定表面的工位，false则不是
     */
    bool isSurfaceCamera(const std::string& sSurface, const int index = -1);
    bool detectPingkaGap(const cv::Mat& image, const cv::Rect &roiRC, cv::Mat &processedImage, const int nCaptureTimes);

    //参数结构体成员变量
	stConfigParamsA m_stParamsA;
	stConfigParamsB m_stParamsB;

    //自动更新参数
    std::map<int, float> &m_mapAutoUpdateParams;

    //产品名称
	std::string m_sProductName;

    //深度学习tensorrt引擎
    bool m_initialize_models = true;  ///< 当前运行模式是否要求加载和绑定推理模型。
    std::shared_ptr<xj::TensorrtEngineBase> m_tensortRtInfer;
    std::unordered_map<int, std::shared_ptr<xj::TensorrtEngineBase>> m_logicInferEngines;
    std::map<int, std::pair<std::vector<float>, std::vector<float>>> m_logic_thresholds; ///< 各逻辑面的置信度和面积阈值。
    std::shared_ptr<xj::TensorrtEngineBase> m_tensortRtInfer_cls;
    std::shared_ptr<xj::TensorrtEngineBase> m_outer_short_film_engine; ///< 天盖外短保护膜分类模型。
    std::shared_ptr<xj::TensorrtEngineBase> m_tensortRtInfer_emb;
    std::shared_ptr<xj::TensorrtEngineBase> m_tensortRtInfer_fastflow;
    std::shared_ptr<xj::TensorrtEngineBase> m_tensortRtInfer_aEnhance;
    std::map<int, std::unique_ptr<color_spot::Detector>> m_colorSpotDetectors;
    AEnhanceModelConfig m_aEnhanceModelConfig;
    std::string m_aEnhanceModelPath;
    bool m_fastflowEnabled;
    bool m_useBackupModel;  // 是否开启兜底模型开关
    int m_maxBatchSize;
    cv::Mat m_clsImage;

    std::vector<float> m_vMinDefectProb;
    std::vector<float> m_vMinDefectArea;
    std::vector<float> m_vDisableDefectType;
    std::vector<cv::Mat> m_vPhotometricStereoImages;
    std::vector<std::vector<std::string>> m_defectInformations;

    float m_neituoHeight;
    int m_roiOffsetX;
    int m_roiOffsetY;
    int m_roiWidth;
    int m_roiHeight;
    int m_productCount;
    int m_nCaptureTimes;

    //UI params
    float m_minNeituoHeight;
    float m_maxNeituoHeight;
    float m_neituoGap;
    float m_baohumoEdgeArea;

    //template image
    cv::Mat m_templateCharacterImage;
    cv::Mat m_templateTiaoxingmaImage;
    cv::Mat m_templateLogoImage;

    cv::Ptr<cv::freetype::FreeType2> ft2 = cv::freetype::createFreeType2();
};


#endif //XJ_AGORITHM_H
