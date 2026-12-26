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
#include "tensorrt/tensorrt_engine_base.h"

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
    struct SegformerHead {
        int class_index;  ///< 旧模型类别索引，-1 为占位头。
        float threshold;  ///< 像素概率转掩膜的阈值。
    };

    struct LogicModel {
        std::unique_ptr<xj::TensorrtEngineBase> engine;  ///< 当前逻辑面的推理实例。
        std::vector<SegformerHead> heads;  ///< 按输出绑定顺序排列的类别和阈值。
        int overlap;  ///< 相邻滑窗的配置重叠像素。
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
    bool reloadColorSpotDetectors();
    std::string resolveColorSpotConfigPath(const std::string& fileName) const;
    bool locateBox(const cv::Mat& image, cv::Rect &box);

    bool detectByDL(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &targetImage, std::vector<int> &defectResult, cv::Mat &processedImage);
    bool detectColorSpot(const cv::Mat &image, std::vector<int> &defectResult, cv::Mat &processedImage);
   
    bool detectCharacter(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectTiaoxingma(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectLogo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectLogoHunliao(const cv::Mat& image, cv::Mat &processedImage);

    bool locateNeituoGapROI(const cv::Mat& image, const cv::Rect &roiRC,  cv::Rect &dstRC, const int nCaptureTimes);
    bool locateNeituoSideGapROI(const cv::Mat& image, const cv::Rect &roiRC,  cv::Rect &leftRC, cv::Rect &rightRC);
    bool detectNeituoGap(const cv::Mat& image, const cv::Rect &roiRC, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectNeiDuanHunliao(const cv::Mat& image, cv::Mat &processedImage);

    bool detectTianGaiErDuo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectPingKaYiChang(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectWuTiaoXingMa(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectDiGaiErDuo(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool detectDiGaiNeiChangHeight(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
    bool checkBoundary(const cv::Mat &image, cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes);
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
    bool m_segformer_enabled = true;  ///< 当前逻辑面的界面模型总开关。
    std::unordered_map<int, LogicModel> m_logicInferEngines;  ///< 各逻辑面的引擎和输出映射。
    std::map<int, std::unique_ptr<color_spot::Detector>> m_colorSpotDetectors;

    struct ClassFilter
    {
        bool enabled;      ///< 当前类别是否参与检测。
        int min_area;      ///< 连通域最少前景像素数，0 表示不筛选。
        float min_length;  ///< 最小外接矩形对角线的长度下限，单位为像素。
        int min_count;     ///< 同一帧该类达标连通域的最少数量。
    };
    std::vector<ClassFilter> m_class_filters;  ///< 当前逻辑工位按模型类别下标排列的筛选参数。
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

    //template image
    cv::Mat m_templateCharacterImage;
    cv::Mat m_templateTiaoxingmaImage;
    cv::Mat m_templateLogoImage;

    cv::Ptr<cv::freetype::FreeType2> ft2 = cv::freetype::createFreeType2();
};


#endif //XJ_AGORITHM_H
