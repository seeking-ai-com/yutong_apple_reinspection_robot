#include "xj_algorithm.h"
#include "data.h"
#include "utils.h"
#include "photometric_stereo.h"
#include "photometric_stereo_postprocess.h"
#include "color_spot/detector.hpp"
#include "/opt/include/logger.h"
#include <filesystem>
#ifdef WORDOP
#include "wordop_photo_stereo.h"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <fstream>
#include <boost/optional.hpp>

using namespace cv;
using namespace std;
using namespace ps;
using namespace boost::property_tree::json_parser;
using namespace boost::property_tree;


enum DefectType:int
{
    good         =       1,
    defect1      =       2,
    defect2      =       3,
    defect3      =       4,
    defect4      =       5,
    defect5      =       6,
    defect6      =       7,
    defect7      =       8,
    defect8      =       9,
    defect9      =       10,
    defect10     =       11,
    defect11     =       12,
    defect12     =       13,
    defect13     =       14,
    defect14     =       15,
    defect15     =       16,
    defect16     =       17,
    defect17     =       18,
    defect18     =       19,
    defect19     =       20,
    defect20     =       21,
    defect21     =       22,
    defect22     =       23,
    defect23     =       24,
    defect24     =       25,
    defect25     =       26,
    defect26     =       27,
    defect27     =       28,
    defect28     =       29,
    defect29     =       30,
    defect30     =       31

};

#define OK_SOURCE_IMAGE_SAVE_PATH "/opt/history/good"
#define NG_SOURCE_IMAGE_SAVE_PATH "/opt/history/bad"

#define DRAW_OK_COLOR Scalar(0, 255, 0)
#define DRAW_NG_COLOR Scalar(0, 0, 255)
#define TARGET_SIZE 1024
#define EXTEND_LENGTH 60
#define CLASS_HEIGHT 224
#define CLASS_WIDTH 448

namespace {
constexpr int kAColorSpotResult = 6;
constexpr int kInnerColorSpotResult = 5;
constexpr int kInnerTrayGapResult = 11;  // 内托间隙在逻辑面类别表中的局部编号。
}


XJAlgorithm::XJAlgorithm(map<int, float> &mapAutoUpdateParams):
    m_mapAutoUpdateParams(mapAutoUpdateParams),
    m_tensortRtInfer(nullptr),
    m_maxBatchSize(1),
    m_sProductName("N/A"),
    m_neituoHeight(120)
{
}

XJAlgorithm::~XJAlgorithm()
{
}

bool XJAlgorithm::init(const stConfigParamsA& stParamsA, const stConfigParamsB& stParamsB)
{
    const auto init_models = stParamsB.fParams.find("IS_INIT_MODELS_IN_EMPTY_RUN_MODE");
    if (init_models == stParamsB.fParams.end())
    {
        LogERROR << "Algo Board[" << stParamsA.boardId << "] missing IS_INIT_MODELS_IN_EMPTY_RUN_MODE";
        return false;
    }
    m_stParamsA = stParamsA;
    m_stParamsB = stParamsB;
    m_initialize_models = init_models->second != 0.0f;
    m_tensortRtInfer.reset();
    m_logicInferEngines.clear();
    if (!m_initialize_models)
    {
        // 免模型空跑使用工控机配置里的阈值，避免访问模型目录。
        m_stParamsB.fParams["IS_USE_MODEL_CONFIG"] = 0.0f;
    }
    m_logic_thresholds.clear();
    // if(!(m_stParamsA.boardId==0||m_stParamsA.boardId==1)){return true;}
    ft2->loadFontData("/opt/app/simhei.ttf",0);
    const int active_logic = stParamsA.logicId;
    if (stParamsA.logicIds.empty() ||
        std::find(stParamsA.logicIds.begin(), stParamsA.logicIds.end(), active_logic) == stParamsA.logicIds.end())
    {
        LogERROR << "Algo Board[" << stParamsA.boardId << "] invalid logicId " << active_logic;
        return false;
    }
    // 每个 workflow 只实例化本相机的模型。所有相机合计覆盖本机逻辑面。
    for (const int logic_id : stParamsA.logicIds)
    {
        m_stParamsA.logicId = logic_id;
        const std::string model_path = m_initialize_models ? getLayeredModelPath() : std::string();
        if ((m_initialize_models && !loadLogicEngine(logic_id, model_path)) ||
            !reloadDefectThresholds(model_path))
        {
            return false;
        }
        m_logic_thresholds.emplace(logic_id,
            std::make_pair(std::move(m_vMinDefectProb), std::move(m_vMinDefectArea)));
    }
    // 机器人相机的首个逻辑面是 A 面，辅助资源初始化总是使用该面。
    if (!setContext(stParamsA.logicIds.front()))
    {
        return false;
    }

    if(!reloadColorSpotDetectors())
    {
        return false;
    }

    // 工艺确认前只执行主检测模型，产品库中的旧传统检测开关仍保留。
    const bool traditional_enabled = m_stParamsB.fParams.at("IS_ENABLE_TRADITIONAL_DETECTION") > 0;
    const bool productChanged = m_sProductName != m_stParamsA.sProductName;
    const bool useMianZhiEmbedding =
        m_initialize_models && traditional_enabled && m_stParamsB.strParams.at("IPU") == "TIAN2" &&
        !m_stParamsB.fParams.at("IS_CHECK_MIANZHIHUNLIAO") && isSurfaceCamera("A") &&
        bool(m_stParamsA.fParams.at(static_cast<int>(
            m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_MIANZHIHUNLIAO
                                     : FloatParamIndex::RIGHT_IS_CHECK_MIANZHIHUNLIAO)));

    if (traditional_enabled && productChanged)
    {
        const int inputChannel = 3;

        if (m_initialize_models && m_stParamsB.strParams.at("IPU") == "TIAN2")
        {
            if(m_stParamsB.fParams.at("IS_CHECK_MIANZHIHUNLIAO"))
            {
                if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_MIANZHIHUNLIAO : FloatParamIndex::RIGHT_IS_CHECK_MIANZHIHUNLIAO))))//相机1
                {
                    const int mianZhiInputWidth = CLASS_WIDTH;
                    const int mianZhiInputHeight = CLASS_HEIGHT;
                    const int numMianZhiCategory = m_stParamsB.vecFParams.at("MIANZHI_CATEGORY").size();
                    const string mianZhiModelPath = m_stParamsB.strParams.at("MIANZHI_HUNLIAO_MODEL_PATH");
                    const int mianZhiMaxBatchSize = m_stParamsB.fParams.at("MIANZHI_MAX_BATCH_SIZE");
                    m_tensortRtInfer_cls = make_shared<xj::TensorrtEngineBase>();
                    m_tensortRtInfer_cls->setClsParameters(mianZhiModelPath, numMianZhiCategory,mianZhiInputWidth,mianZhiInputHeight,inputChannel,mianZhiMaxBatchSize);
                    if(!m_tensortRtInfer_cls->loadClsModel())
                    {
                        cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                             << "] failed to initial mianzhi model!!!" << endl;
                        return false;
                    }
                }
            }
            else
            {
                if(useMianZhiEmbedding)//相机1
                {
                    const int mianZhiInputWidth = CLASS_WIDTH;
                    const int mianZhiInputHeight = CLASS_HEIGHT;
                    const int numMianZhiCategory = 1024;
                    const string mianZhiModelPath = m_stParamsB.strParams.at("MIANZHI_HUNLIAO_MODEL_PATH");
                    const string embPath = m_stParamsB.strParams.at("MIANZHI_HUNLIAO_MODEL_EMB_PATH");
                    const int mianZhiMaxBatchSize = m_stParamsB.fParams.at("MIANZHI_MAX_BATCH_SIZE");
                    m_tensortRtInfer_emb = make_shared<xj::TensorrtEngineBase>();
                    m_tensortRtInfer_emb->setEmbParameters(mianZhiModelPath,numMianZhiCategory,mianZhiInputWidth,mianZhiInputHeight,inputChannel,mianZhiMaxBatchSize,embPath);
                    if(!m_tensortRtInfer_emb->loadEmbModel())
                    {
                        cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                             << "] failed to initial mianzhi model!!!" << endl;
                        return false;
                    }
                }
            }
        }

        if (m_initialize_models && m_stParamsB.strParams.at("IPU") == "DI2")
        {
            if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_BAOHUMO : FloatParamIndex::RIGHT_IS_CHECK_BAOHUMO))))//相机1
            {
                const int boHuMoInputWidth = CLASS_WIDTH;
                const int boHuMoInputHeight = CLASS_HEIGHT;
                const int numBoHuMoCategory = 2;
                const string boHuMoModelPath = m_stParamsB.strParams.at("DIGAI_BAOHUMO_MODEL_PATH");
                const int boHuMoMaxBatchSize = 1;
                m_tensortRtInfer_cls = make_shared<xj::TensorrtEngineBase>();
                m_tensortRtInfer_cls->setClsParameters(boHuMoModelPath, numBoHuMoCategory,boHuMoInputWidth,boHuMoInputHeight,inputChannel,boHuMoMaxBatchSize);
                if(!m_tensortRtInfer_cls->loadClsModel())
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                         << "] failed to initial baohumo model!!!" << endl;
                    return false;
                }
            }
        }

        if(m_stParamsB.strParams.at("IPU") == "TIAN1")
        {
            if((isSurfaceCamera("WAICHANG", 0) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_CHARACTER))) || 
            (isSurfaceCamera("WAICHANG", 1) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_CHARACTER))))
            {
                m_templateCharacterImage = imread(m_stParamsB.strParams.at("CHARACTER_IMAGE_PATH_CAM"+to_string(m_stParamsA.boardId+1)));
                if(m_templateCharacterImage.empty())
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                         << "] failed to load character template image!!!" << endl;
                    return false;
                }

                float scale = m_stParamsB.fParams.at("CHARACTER_MATCH_RESIZE_SCALE");
                resize(m_templateCharacterImage, m_templateCharacterImage, Size(0, 0), scale, scale);
            }
        }

        if(m_stParamsB.fParams.at("IS_CHECK_TIAOXINGMA"))
        {
            if(isSurfaceCamera("WAICHANG", 0))
            {
                m_templateTiaoxingmaImage = imread(m_stParamsB.strParams.at("TIAOXINGMA_IMAGE_PATH"));
                if(m_templateTiaoxingmaImage.empty())
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                         << "] failed to load tiaoxingma template image!!!" << endl;
                    return false;
                }
                float scale = m_stParamsB.fParams.at("TIAOXINGMA_MATCH_RESIZE_SCALE");
                resize(m_templateTiaoxingmaImage, m_templateTiaoxingmaImage, Size(0, 0), scale, scale);
            }
        }
    }

    // 外短辅助资源按物理相机预载，逻辑面切换时与 A 面资源各自独立。
    if (traditional_enabled && m_stParamsB.strParams.at("IPU") == "TIAN2")
    {
        const auto film_flag = m_stParamsA.boardId == 0 ?
            FloatParamIndex::CAM0_IS_CHECK_TIANGAI_BAOHUMO : FloatParamIndex::CAM1_IS_CHECK_TIANGAI_BAOHUMO;
        if (m_initialize_models && !m_outer_short_film_engine &&
            m_stParamsA.fParams.at(static_cast<int>(film_flag)))
        {
            const int boHuMoInputWidth = CLASS_WIDTH;
            const int boHuMoInputHeight = CLASS_HEIGHT;
            const int numBoHuMoCategory = 2;
            const std::string boHuMoModelPath = m_stParamsB.strParams.at("TIANGAI_BAOHUMO_MODEL_PATH");
            const int boHuMoMaxBatchSize = 1;
            auto engine = std::make_shared<xj::TensorrtEngineBase>();
            engine->setClsParameters(boHuMoModelPath, numBoHuMoCategory,boHuMoInputWidth,boHuMoInputHeight,3,boHuMoMaxBatchSize);
            if(!engine->loadClsModel())
            {
                cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to initial baohumo model!!!" << endl;
                return false;
            }
            m_outer_short_film_engine = std::move(engine);
        }

        const auto logo_flag = m_stParamsA.boardId == 0 ?
            FloatParamIndex::CAM0_IS_CHECK_LOGO : FloatParamIndex::CAM1_IS_CHECK_LOGO;
        if (m_templateLogoImage.empty() && m_stParamsA.fParams.at(static_cast<int>(logo_flag)))
        {
            m_templateLogoImage = imread(m_stParamsB.strParams.at("LOGO_IMAGE_PATH_CAM"+to_string(m_stParamsA.boardId+1)));
            if(m_templateLogoImage.empty())
            {
                cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to load logo template image!!!" << endl;
                return false;
            }
            float scale = m_stParamsB.fParams.at("LOGO_MATCH_RESIZE_SCALE");
            resize(m_templateLogoImage, m_templateLogoImage, Size(0, 0), scale, scale);
        }
    }

    if (m_initialize_models && !reloadAEnhanceModel(productChanged))
    {
        return false;
    }

    if(!productChanged && useMianZhiEmbedding && m_tensortRtInfer_emb)
    {
        const string embPath = m_stParamsB.strParams.at("MIANZHI_HUNLIAO_MODEL_EMB_PATH");
        if(!m_tensortRtInfer_emb->reloadEmbTemplates(embPath))
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to reload embedding templates from " << embPath;
            return false;
        }
    }

    // 初始化完共用和 A 面资源后恢复当前工作面。
    if (active_logic != m_stParamsA.logicId && !setContext(active_logic))
    {
        return false;
    }
    // 空跑不能把当前产品记为模型已加载，否则切回检测时会漏载辅助模型。
    if (m_initialize_models && traditional_enabled)
    {
        m_sProductName = m_stParamsA.sProductName;
    }
    if (!m_initialize_models)
    {
        LogINFO << "Algo Board[" << stParamsA.boardId << "-" << m_stParamsA.logicId
                << "] empty run skips model initialization";
    }
    return true;
}

bool XJAlgorithm::setContext(int logicId)
{
    const auto engine = m_logicInferEngines.find(logicId);
    if (m_initialize_models && engine == m_logicInferEngines.end())
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "] engine missing for logicId " << logicId;
        return false;
    }

    const auto &categories = m_stParamsB.vecFParams.at("NUM_CATEGORY");
    const auto &roiX = m_stParamsB.vecFParams.at("ROI_OFFSET_X");
    const auto &roiY = m_stParamsB.vecFParams.at("ROI_OFFSET_Y");
    const auto &roiW = m_stParamsB.vecFParams.at("ROI_WIDTH");
    const auto &roiH = m_stParamsB.vecFParams.at("ROI_HEIGHT");
    const auto& batch_sizes = m_stParamsB.vecFParams.at("MAX_BATCH_SIZE");
    const auto thresholds = m_logic_thresholds.find(logicId);
    if (logicId < 0 || logicId >= static_cast<int>(categories.size()) ||
        logicId >= static_cast<int>(roiX.size()) || logicId >= static_cast<int>(roiY.size()) ||
        logicId >= static_cast<int>(roiW.size()) || logicId >= static_cast<int>(roiH.size()) ||
        logicId >= static_cast<int>(batch_sizes.size()) || thresholds == m_logic_thresholds.end())
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "] incomplete parameters for logicId "
                 << logicId;
        return false;
    }

    m_stParamsA.logicId = logicId;
    if (m_initialize_models)
    {
        m_tensortRtInfer = engine->second;
    }
    m_roiOffsetX = roiX.at(logicId);
    m_roiOffsetY = roiY.at(logicId);
    m_roiWidth = roiW.at(logicId);
    m_roiHeight = roiH.at(logicId);
    m_maxBatchSize = batch_sizes.at(logicId);
    m_vMinDefectProb = thresholds->second.first;
    m_vMinDefectArea = thresholds->second.second;
    m_vDisableDefectType.clear();
    // 多面相机切换后，沿用初始化时的模型总开关和类别开关。
    const auto model_enabled = m_stParamsA.fParams.find(logicId + 40);
    for (int i = 0; i < categories.at(logicId); ++i)
    {
        const auto enabled = m_stParamsA.fParams.find(logicId * 50 + 300 + i);
        if ((model_enabled != m_stParamsA.fParams.end() && model_enabled->second <= 0.0f) ||
            (enabled != m_stParamsA.fParams.end() && enabled->second <= 0.0f))
        {
            m_vDisableDefectType.push_back(static_cast<float>(i));
        }
    }
    return true;
}

bool XJAlgorithm::isAEnhanceCamera()
{
    const auto ipu = m_stParamsB.strParams.find("IPU");
    return ipu != m_stParamsB.strParams.end()
        && (ipu->second == "TIAN2" || ipu->second == "DI2")
        && isSurfaceCamera("A");
}

bool XJAlgorithm::loadAEnhanceModelConfig(const string& modelPath, AEnhanceModelConfig& config) const
{
    filesystem::path jsonPath(modelPath);
    jsonPath.replace_extension(".json");
    try
    {
        ifstream input(jsonPath);
        if(!input.is_open())
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to open A enhance model config: " << jsonPath.string();
            return false;
        }

        ptree rootNode;
        read_json(input, rootNode);
        AEnhanceModelConfig loadedConfig;
        loadedConfig.numCategory = rootNode.get<int>("NUM_CATEGORY");
        loadedConfig.nmsThreshold = rootNode.get<float>("NMS_THRESHOLD");
        loadedConfig.graySampleX = rootNode.get<int>("GRAY_SAMPLE_X");
        loadedConfig.graySampleY = rootNode.get<int>("GRAY_SAMPLE_Y");
        loadedConfig.grayThreshold = rootNode.get<int>("GRAY_THRESHOLD");
        for(const auto& item : rootNode.get_child("MIN_PROB"))
        {
            loadedConfig.minProbabilities.emplace_back(item.second.get_value<float>());
        }
        for(const auto& item : rootNode.get_child("MIN_AREA"))
        {
            loadedConfig.minAreas.emplace_back(item.second.get_value<float>());
        }

        if(loadedConfig.numCategory < 4
            || loadedConfig.minProbabilities.size() != static_cast<size_t>(loadedConfig.numCategory)
            || loadedConfig.minAreas.size() != static_cast<size_t>(loadedConfig.numCategory)
            || loadedConfig.nmsThreshold <= 0.0f
            || loadedConfig.nmsThreshold > 1.0f
            || loadedConfig.graySampleX < 0
            || loadedConfig.graySampleY < 0
            || loadedConfig.grayThreshold < 0
            || loadedConfig.grayThreshold > 255)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] invalid A enhance model config: " << jsonPath.string();
            return false;
        }
        for(size_t index = 0; index < loadedConfig.minProbabilities.size(); ++index)
        {
            if(loadedConfig.minProbabilities[index] < 0.0f
                || loadedConfig.minProbabilities[index] > 1.0f
                || loadedConfig.minAreas[index] < 0.0f)
            {
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] invalid A enhance class threshold at index " << index
                         << " in " << jsonPath.string();
                return false;
            }
        }

        config = move(loadedConfig);
        LogINFO << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                << "] reloaded A enhance thresholds from " << jsonPath.string();
        return true;
    }
    catch(const exception& error)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] failed to read A enhance model config " << jsonPath.string()
                 << ": " << error.what();
        return false;
    }
}

bool XJAlgorithm::reloadAEnhanceModel(bool productChanged)
{
    const auto enable = m_stParamsB.fParams.find("IS_CHECK_A_ENHANCE_DETECT");
    if(enable == m_stParamsB.fParams.end() || enable->second <= 0.0f || !isAEnhanceCamera())
    {
        m_tensortRtInfer_aEnhance.reset();
        m_aEnhanceModelPath.clear();
        m_aEnhanceModelConfig = AEnhanceModelConfig();
        return true;
    }

    const auto modelPath = m_stParamsB.strParams.find("A_ENHANCE_MODEL_PATH");
    if(modelPath == m_stParamsB.strParams.end() || modelPath->second.empty())
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                 << "] A_ENHANCE_MODEL_PATH is missing";
        return false;
    }

    AEnhanceModelConfig loadedConfig;
    if(!loadAEnhanceModelConfig(modelPath->second, loadedConfig))
    {
        return false;
    }
    const float inferenceConfidence = *min_element(
        loadedConfig.minProbabilities.begin(),
        loadedConfig.minProbabilities.begin() + 4);
    const bool shouldReloadModel = productChanged
        || !m_tensortRtInfer_aEnhance
        || m_aEnhanceModelPath != modelPath->second
        || m_aEnhanceModelConfig.numCategory != loadedConfig.numCategory;
    if(shouldReloadModel)
    {
        auto engine = make_shared<xj::TensorrtEngineBase>();
        engine->setYolo8Parameters(
            modelPath->second,
            TARGET_SIZE,
            TARGET_SIZE,
            3,
            loadedConfig.numCategory,
            1,
            loadedConfig.nmsThreshold,
            inferenceConfidence);
        if(!engine->loadYolo8Model())
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to load A enhance model: " << modelPath->second;
            return false;
        }
        m_tensortRtInfer_aEnhance = move(engine);
        m_aEnhanceModelPath = modelPath->second;
    }
    else
    {
        m_tensortRtInfer_aEnhance->setYolo8Thresholds(
            loadedConfig.nmsThreshold,
            inferenceConfidence);
    }
    m_aEnhanceModelConfig = move(loadedConfig);
    return true;
}

bool XJAlgorithm::reloadDefectThresholds(const std::string& modelPath)
{
    vector<float> minDefectProb;
    vector<float> minDefectArea;
    string thresholdSource;

    try
    {
        if(m_stParamsB.fParams.at("IS_USE_MODEL_CONFIG"))
        {
            filesystem::path jsonPath(modelPath);
            jsonPath.replace_extension(".json");
            thresholdSource = jsonPath.string();

            ifstream ifs(thresholdSource, ios_base::in);
            if(!ifs.is_open())
            {
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                         << "] failed to open model config: " << thresholdSource;
                return false;
            }

            ptree rootNode;
            read_json(ifs, rootNode);
            for(const auto& item : rootNode.get_child("MIN_PROB"))
            {
                minDefectProb.emplace_back(item.second.get_value<float>());
            }
            for(const auto& item : rootNode.get_child("MIN_AREA"))
            {
                minDefectArea.emplace_back(item.second.get_value<float>());
            }
        }
        else
        {
            const string cameraSuffix = to_string(m_stParamsA.logicId);
            const string minProbKey = "DEFECT_MIN_PROB_LOGIC" + cameraSuffix;
            const string minAreaKey = "DEFECT_MIN_AREA_LOGIC" + cameraSuffix;
            thresholdSource = minProbKey + ", " + minAreaKey;
            minDefectProb = m_stParamsB.vecFParams.at(minProbKey);
            minDefectArea = m_stParamsB.vecFParams.at(minAreaKey);
        }
    }
    catch(const exception& e)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] failed to read defect thresholds from " << thresholdSource
                 << ": " << e.what();
        return false;
    }

    // 推理后处理按类别直接索引两个阈值表，装载时拒绝错面或缺项配置。
    const auto &categories = m_stParamsB.vecFParams.at("NUM_CATEGORY");
    const int logic_id = m_stParamsA.logicId;
    if (logic_id < 0 || static_cast<std::size_t>(logic_id) >= categories.size())
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                 << "] invalid logicId for defect thresholds: " << logic_id;
        return false;
    }
    const auto class_count = static_cast<std::size_t>(categories.at(logic_id));
    if (minDefectProb.size() != class_count || minDefectArea.size() != class_count)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] logicId " << logic_id << " expects " << class_count
                 << " defect thresholds, got MIN_PROB=" << minDefectProb.size()
                 << ", MIN_AREA=" << minDefectArea.size() << " from " << thresholdSource;
        return false;
    }

    m_vMinDefectProb = std::move(minDefectProb);
    m_vMinDefectArea = std::move(minDefectArea);
    LogINFO << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
            << "] reloaded defect thresholds from " << thresholdSource;
    return true;
}

std::string XJAlgorithm::resolveColorSpotConfigPath(const std::string& fileName) const
{
    const auto rootConfig = m_stParamsB.strParams.find("COLOR_SPOT_CONFIG_ROOT");
    if(rootConfig != m_stParamsB.strParams.end() && !rootConfig->second.empty())
    {
        const filesystem::path root(rootConfig->second);
        const filesystem::path productConfig = root / m_stParamsA.sProductName / fileName;
        const filesystem::path defaultConfig = root / "default" / fileName;
        const filesystem::path rootConfigFile = root / fileName;

        try
        {
            if(!m_stParamsA.sProductName.empty() && filesystem::is_regular_file(productConfig))
            {
                return productConfig.string();
            }
            if(filesystem::is_regular_file(defaultConfig))
            {
                return defaultConfig.string();
            }
            if(filesystem::is_regular_file(rootConfigFile))
            {
                return rootConfigFile.string();
            }
        }
        catch(const filesystem::filesystem_error& e)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                     << "] failed to check color spot config path: " << e.what();
        }
    }

    return "";
}

bool XJAlgorithm::reloadColorSpotDetectors()
{
    string enableKey;
    vector<pair<int, string>> configFiles;
    const string& ipu = m_stParamsB.strParams.at("IPU");

    if(ipu == "TIAN2" && isSurfaceCamera("A"))
    {
        enableKey = "IS_ENABLE_A_COLOR_SPOT_CV";
        configFiles.emplace_back(0, "tiangai_a.yml");
    }
    else if(ipu == "TIAN1" && isSurfaceCamera("NEITUO"))
    {
        enableKey = "IS_ENABLE_PINGKA_COLOR_SPOT_CV";
        configFiles.emplace_back((int)CaptureImageTimes::FIRST_TIMES, "tiangai_pingka_1.yml");
        configFiles.emplace_back((int)CaptureImageTimes::SECOND_TIMES, "tiangai_pingka_2.yml");
    }
    else if(ipu == "DI1" && isSurfaceCamera("NEITUO"))
    {
        enableKey = "IS_ENABLE_NEITUO_COLOR_SPOT_CV";
        configFiles.emplace_back((int)CaptureImageTimes::FIRST_TIMES, "digai_neituo_1.yml");
        configFiles.emplace_back((int)CaptureImageTimes::SECOND_TIMES, "digai_neituo_2.yml");
    }
    else
    {
        m_colorSpotDetectors.clear();
        return true;
    }

    const auto enable = m_stParamsB.fParams.find(enableKey);
    if(enable == m_stParamsB.fParams.end() || enable->second <= 0.0f)
    {
        m_colorSpotDetectors.clear();
        return true;
    }

    map<int, unique_ptr<color_spot::Detector>> detectors;
    try
    {
        for(const auto& configFile : configFiles)
        {
            const string configPath = resolveColorSpotConfigPath(configFile.second);
            if(configPath.empty())
            {
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                         << "] color spot config does not exist: " << configFile.second;
                m_colorSpotDetectors.clear();
                return false;
            }

            color_spot::AppConfig colorSpotConfig = color_spot::loadConfig(configPath);
            detectors.emplace(
                configFile.first,
                make_unique<color_spot::Detector>(std::move(colorSpotConfig))
            );
            LogINFO << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                    << "] reloaded color spot config from " << configPath;
        }
    }
    catch(const exception& e)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                 << "] failed to initialize color spot detector: " << e.what();
        m_colorSpotDetectors.clear();
        return false;
    }

    m_colorSpotDetectors = std::move(detectors);
    return true;
}

std::string XJAlgorithm::getLayeredModelPath()
{
    const std::string sOriginalModelPath = getLogicModelPath(m_stParamsA.logicId);
    auto iter = m_stParamsB.fParams.find("IS_LOAD_MODEL_WITH_PROJECT_NAME");
    const bool bIsWithProjectName = (iter != m_stParamsB.fParams.end()) && (iter->second > 0.0f);

    // 如果不需要按产品名加载，或产品名为空，直接返回原路径
    if (!bIsWithProjectName || m_stParamsA.sProductName.empty()) {
        return sOriginalModelPath;
    }

    filesystem::path pathNew;
    try {
        filesystem::path pathOriginal(sOriginalModelPath);
        const std::string sJoinStr = "_";
        std::string sNewFilename = pathOriginal.stem().string() + sJoinStr + m_stParamsA.sProductName + pathOriginal.extension().string();
        pathNew = pathOriginal.parent_path() / sNewFilename;

        // 检查新路径是否为存在的常规文件, 检查无误才返回新路径
        if (filesystem::is_regular_file(pathNew)) {
            return pathNew.string();
        } else {
            LogINFO << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                    << "] model path:" << pathNew.string()
                    << " does not exist, falling back to original path: " << sOriginalModelPath;
        }
    } catch (const filesystem::filesystem_error& e) {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                 << "] model path:" << pathNew.string() << " check failed: " << e.what()
                 << ", falling back to original path: " << sOriginalModelPath;
    } catch (const std::exception& e) {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId
                 << "] model path:" << pathNew.string() << " has unknown error: " << e.what()
                 << ", falling back to original path: " << sOriginalModelPath;
    }

    return sOriginalModelPath;
}

std::string XJAlgorithm::getLogicModelPath(const int logicId) const
{
    return m_stParamsB.strParams.at("MODEL_PATH_LOGIC" + std::to_string(logicId));
}

bool XJAlgorithm::loadLogicEngine(const int logicId, const std::string &path)
{
    const auto &categories = m_stParamsB.vecFParams.at("NUM_CATEGORY");
    const auto &batchSizes = m_stParamsB.vecFParams.at("MAX_BATCH_SIZE");
    const auto &nms = m_stParamsB.vecFParams.at("MNS_THRESHOLD");
    const auto &conf = m_stParamsB.vecFParams.at("CONF_THRESHOLD");
    if (logicId < 0 || logicId >= static_cast<int>(categories.size()) ||
        logicId >= static_cast<int>(batchSizes.size()) || logicId >= static_cast<int>(nms.size()) || logicId >= static_cast<int>(conf.size()))
    {
        return false;
    }
    auto engine = make_shared<xj::TensorrtEngineBase>();
    if (m_stParamsA.boardId == 200)
    {
        engine->setDetParameters(path, TARGET_SIZE, TARGET_SIZE, 3, batchSizes[logicId], nms[logicId], conf[logicId]);
        if (!engine->loadDetModel()) return false;
    }
    else
    {
        engine->setYolo8Parameters(path, TARGET_SIZE, TARGET_SIZE, 3, categories[logicId], batchSizes[logicId], nms[logicId], conf[logicId]);
        if (!engine->loadYolo8Model()) return false;
    }
    m_logicInferEngines.emplace(logicId, std::move(engine));
    return true;
}


bool XJAlgorithm::isSurfaceCamera(const std::string& sSurface, const int index)
{
    bool isMatch = false;
    try {
        const vector<float> vSurfaceCamera = m_stParamsB.vecFParams.at("SURFACE_CAMERA_INDEX_" + sSurface);
        // SURFACE_CAMERA_INDEX_* stores logicId values in the reinspection layout.
        const int iCurCameraIdx = m_stParamsA.logicId;
        if (index >= 0 && index < vSurfaceCamera.size())
        {
            isMatch = (iCurCameraIdx == vSurfaceCamera.at(index));
        }
        else {
           isMatch = (find(vSurfaceCamera.begin(), vSurfaceCamera.end(), iCurCameraIdx) != vSurfaceCamera.end()); 
        }
    }
    catch(const exception& e)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] find " << sSurface
                 << " catch error:" << e.what();
    }
    return isMatch;
}

vector<vector<int>> XJAlgorithm::detectAnalyze(const Mat &image, Mat &processedImage, vector<Mat> &vTargetImage, const int productCount, const int nCaptureTimes, string &resultQR, std::vector<std::vector<std::string>> &defectInformations)
{
    processedImage = image.clone();
    m_defectInformations.clear();
    m_productCount = productCount;
    m_nCaptureTimes = nCaptureTimes;
    Mat srcImage = image;
    toColorImage(srcImage, processedImage);
    int result = (int)DefectType::good;
    vector<vector<int>> defectResult(m_stParamsA.numTargetInView, vector<int>());
    if(nCaptureTimes == (int)CaptureImageTimes::UNKNOWN_TIMES)
    {
        result = (int)DefectType::defect2;
        defectResult.at(0).emplace_back(result);
        vTargetImage.emplace_back(srcImage);
        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", "0", "0", "0"};
        defectInformations.push_back(defectInfor);
        return defectResult;
    }

    Mat stereoA1Image, stereoWordopImage;
    const int retA1 = detectA1PhotometricStereo(srcImage, nCaptureTimes, stereoA1Image);
    switch (static_cast<PhotoStereoStatus>(retA1))
    {
        case PhotoStereoStatus::Waiting:
            return defectResult;
        case PhotoStereoStatus::Completed:
            srcImage = stereoA1Image;
            toColorImage(srcImage, processedImage);
            break;
        case PhotoStereoStatus::Error:
            defectResult.at(0).emplace_back((int)DefectType::defect2);
            return defectResult;
        case PhotoStereoStatus::Skipped:
            break;
        default:
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " Unknown A1 PhotoStereo status: " << retA1;
            break;
    }

    // 使用沃德普2.5D检测
    const int retWordop = detectWordopPhotometricStereo(srcImage, nCaptureTimes, stereoWordopImage);
    switch (static_cast<PhotoStereoStatus>(retWordop))
    {
        case PhotoStereoStatus::Completed:
            srcImage = stereoWordopImage;
            toColorImage(srcImage, processedImage);
            break;
        case PhotoStereoStatus::Error:
            defectResult.at(0).emplace_back((int)DefectType::defect2);
            return defectResult;
        case PhotoStereoStatus::Skipped:
            break;
        default:
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " Unknown Wordop PhotoStereo status: " << retWordop;
            break;
    }

    // if(!(m_stParamsA.boardId==0||m_stParamsA.boardId==1)){return defectResult;}

    //step1: locate box
    Rect roiRect;
    if(!locateBox(srcImage, roiRect))
    {
        result = (int)DefectType::defect1;
        defectResult.at(0).emplace_back(result);
        vTargetImage.push_back(srcImage);
        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", "0", "0", "0"};
        defectInformations.push_back(defectInfor);
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " loacte product failed!";
        return defectResult;
    }
    Rect exactRoiRect(roiRect);
    if(!checkBoundary(srcImage, exactRoiRect, processedImage, nCaptureTimes))
    {
        result = (int)DefectType::defect1;
        defectResult.at(0).emplace_back(result);
        vTargetImage.push_back(srcImage);
        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", "0", "0", "0"};
        defectInformations.push_back(defectInfor);
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " check product boundary failed!";
        return defectResult;
    }
    Mat roiImage = srcImage(roiRect);

    if (m_stParamsB.fParams.at("IS_ENABLE_TRADITIONAL_DETECTION") > 0)
    {
        // step2: detect defect by cv
        // step2-1:字符检测、条形码检测、LOGO检测
        if(!detectCharacter(roiImage, roiRect, processedImage, nCaptureTimes) ||
            !detectTiaoxingma(roiImage, roiRect, processedImage, nCaptureTimes) ||
            !detectLogo(roiImage, roiRect, processedImage, nCaptureTimes) ||
            !detectWuTiaoXingMa(roiImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 15;
            defectResult.at(0).emplace_back(result);
            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
            m_defectInformations.push_back(defectInfor);
        }

        //step2-2:混料
        if(!detectNeiDuanHunliao(srcImage, processedImage))
        {
            result = 13;
            defectResult.at(0).emplace_back(result);
            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
            m_defectInformations.push_back(defectInfor);
        }

        //step2-3:内托间隙
        if(!detectNeituoGap(srcImage, roiRect, processedImage, nCaptureTimes))
        {
            result = kInnerTrayGapResult;
            defectResult.at(0).emplace_back(result);
        }

        //step2-4:无保护膜
        // if(!detectYoubaohumo(srcImage, processedImage))
        // {
        //     result = 10;
        //     defectResult.at(0).emplace_back(result);
        // }
        if(!detectDiGaiBaoHuMo(m_clsImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 11;
            defectResult.at(0).emplace_back(result);
            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
            m_defectInformations.push_back(defectInfor);
        }
        if(!detectTianGaiBaoHuMo(m_clsImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 14;
            defectResult.at(0).emplace_back(result);
            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
            m_defectInformations.push_back(defectInfor);
        }

        //step2-5:平卡异常
        if(!detectPingKaYiChang(roiImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 8;
            defectResult.at(0).emplace_back(result);
        }
        //step2-6:天盖保护膜耳朵
        if(!detectTianGaiErDuo(roiImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 14;
            defectResult.at(0).emplace_back(result);
        }
        //step2-7:面纸混料
        if(m_stParamsB.fParams.at("IS_CHECK_MIANZHIHUNLIAO"))
        {
            if(!detectMianZhiHunLiao(m_clsImage, roiRect, processedImage, nCaptureTimes))
            {
                result = 12;
                defectResult.at(0).emplace_back(result);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
                m_defectInformations.push_back(defectInfor);
            }
        }
        else
        {
            if(!detectMianZhiHunLiaoEmb(m_clsImage, roiRect, processedImage, nCaptureTimes))
            {
                result = 12;
                defectResult.at(0).emplace_back(result);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(productCount), to_string(result), "0", "0", to_string(image.cols), to_string(image.rows), to_string(image.cols*image.rows)};
                m_defectInformations.push_back(defectInfor);
            }
        }
        //step2-8:地盖保护膜耳朵
        if(!detectDiGaiErDuo(srcImage, roiRect, processedImage, nCaptureTimes))
        {
            result = 13;
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " protective film ear failed!";
            defectResult.at(0).emplace_back(result);
        }
        //step2-9:内长内托/平卡嵌入深度
        if(!detectDiGaiNeiChangHeight(srcImage, exactRoiRect, processedImage, nCaptureTimes))
        {
            result = 13;
            defectResult.at(0).emplace_back(result);
        }

        //step2-10:二维码识别
        detectQR(roiImage, resultQR);

        // // step2-11:平卡间隙
        // if (!detectPingkaGap(image, roiRect, processedImage, nCaptureTimes))
        // {
        //     result = 9;
        //     defectResult[0].emplace_back(result);
        // }
    }

    //step3: get detect result by DL
    Mat targetImage;
    if(!detectByDL(roiImage, roiRect, targetImage, defectResult.at(0), processedImage))
    {
        result = (int)DefectType::defect1;
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " detect by deeplearn failed!";
        defectResult.at(0).emplace_back(result);
    }
 
    // 前面的传统算法和主模型均未检出瑕疵时，先运行A面增强模型，再由传统异色点算法兜底。
    if(defectResult.at(0).empty())
    {
        if(!detectAEnhanceDefect(targetImage, roiImage, roiRect, defectResult.at(0), processedImage))
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " A enhance detection failed!";
        }
    }

    if(defectResult.at(0).empty())
    {
        if(!detectColorSpot(image, defectResult.at(0), processedImage))
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " color spot detection failed!";
        }
    }


    vTargetImage.push_back(targetImage);

    if (isSurfaceCamera("DUANLENG") && m_stParamsA.numTargetInView > 1)
    {
        Mat targetImage2;
        if (!detectLengJiao(srcImage, roiRect, targetImage2, defectResult.back(), processedImage, nCaptureTimes))
        {
            return defectResult;
        }
        vTargetImage.push_back(targetImage2);
    }

    defectInformations = m_defectInformations;    
    return defectResult;
}

bool XJAlgorithm::locateBox(const Mat& image, Rect &box)
{
    Rect globalRC(0, 0, image.cols, image.rows);
    Mat roiImage;
    if (m_roiOffsetX >= 0 && m_roiOffsetY >= 0 && m_roiWidth > 0 && m_roiHeight > 0)
    {
        Rect roiRC(m_roiOffsetX, m_roiOffsetY, m_roiWidth, m_roiHeight);
        roiRC &= globalRC;
        if(roiRC.height<=0 || roiRC.width<=0)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " invaid ROI!";
            return false;
        }
        roiImage = image(roiRC);
    }
    else {
        roiImage = image;
    }

    //step1: preprocess
    // const int thresholdValue  = m_stParamsB.fParams.at("BOX_BINARY_THRESHOLD");
    // const int areaThreshold  = m_stParamsB.fParams.at("BOX_BINARY_AREA_THRESHOLD");
    const int thresholdValue  = m_stParamsB.vecFParams.at("CAM_BOX_BINARY_THRESHOLD")[m_stParamsA.logicId];
    const int areaThreshold  = m_stParamsB.vecFParams.at("CAM_BOX_BINARY_AREA_THRESHOLD")[m_stParamsA.logicId];
    Mat grayImage, binaryImage;
    toGrayImage(roiImage, grayImage);
    blur(grayImage, grayImage, Size(3, 3));
    threshold(grayImage, binaryImage, thresholdValue, 255, THRESH_BINARY);

    //step2: find contour
    vector<vector<Point>> contours;
    findContours(binaryImage, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if(contours.size() == 0)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " can not find product contour!";
        return false;
    }

    //step3: get max contour
    int maxIdx = 0;
    float maxArea = 0;
    getMaxContour(contours, maxIdx, maxArea);
    if(m_stParamsB.fParams.at("IS_DEBUG"))
    {
        cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
             << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
             << " product max area: " << maxArea << endl;
    }
    if(maxArea <= areaThreshold)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " product contour area:" << maxArea << " less than threshod: " << areaThreshold << "!";
        return false;
    }

    //step4: get max bounding box and return result
    box = boundingRect(contours[maxIdx]);
    box.x += max(m_roiOffsetX, 0);
    box.y += max(m_roiOffsetY, 0);
    m_clsImage = image(box);

    //step5: extend edge
    box.x -= EXTEND_LENGTH;
    box.y -= EXTEND_LENGTH;
    box.width += EXTEND_LENGTH * 2;
    box.height += EXTEND_LENGTH * 2;
    box &= globalRC;
    if(box.height<=0 || box.width<=0)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " invaid ROI!";
        return false;
    }

    return true;
}

bool XJAlgorithm::extractROI(const Mat &roiImage, const Rect &roiRect, vector<Rect> &vTargetRect, vector<Mat> &vTargetImage)
{
    const int numTargetX = 10;
    const int numTargetY = 4;
    const int width = roiImage.cols;
    const int height = roiImage.rows;
    const int targetSize = TARGET_SIZE;

    for(int i = 0; i != numTargetY; ++i)
    {
        for(int j = 0; j != numTargetX; ++j)
        {
            const int overlapX = (numTargetX * targetSize - width)/(float)(numTargetX - 1);
            const int overlapY = (numTargetY * targetSize - height)/(float)(numTargetY - 1);

            int left = j *(targetSize - overlapX);
			int right = left + targetSize;
			int top = i *(targetSize - overlapY);
			int bot = top + targetSize ;

            if(right > roiImage.cols)
			{
				right = roiImage.cols;
				left = roiImage.cols - targetSize;
                if (left < 0) left = 0;
			}

			if(bot > roiImage.rows)
			{
				bot = roiImage.rows;
				top = roiImage.rows - targetSize;
                if (top < 0) top = 0;
			}

            Rect targetRc = Rect(Point(left, top), Point(right, bot));
            Mat targetImage = roiImage(Range(top, bot), Range(left, right)).clone();
        
			//fix coor in source image not roi region
			targetRc.x += roiRect.tl().x;
			targetRc.y += roiRect.tl().y;
			vTargetRect.emplace_back(targetRc);
            vTargetImage.emplace_back(targetImage);
        }
    }
    return true;
}

Mat XJAlgorithm::preprocessImage(const Mat &roiImage)
{
    Mat targetImage = makeSquareImage(roiImage).clone();
    resize(targetImage, targetImage, Size(TARGET_SIZE, TARGET_SIZE));
    return targetImage;
}

bool XJAlgorithm::detectLengJiao(const cv::Mat &srcImage, const cv::Rect &roiRect, Mat &targetImage, vector<int> &targetDefectResult, cv::Mat &processedImage, const int nCaptureTimes)
{
    Mat lengJiaoMat;
    Rect globalRC(0, 0, srcImage.cols, srcImage.rows);
    bool bIsDetectLengJiao = false;
    auto iter = m_stParamsB.fParams.find("LENG_JIAO_REGION_SIZE");
    if (iter == m_stParamsB.fParams.end() || iter->second <= 0)
    {
        return true;
    }
    
    const int lengJiaoLength = (int)(iter->second);
    Rect lengJiaoRect(0, 0, lengJiaoLength, lengJiaoLength);
    if ((isSurfaceCamera("DUANLENG", 0) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
        || (isSurfaceCamera("DUANLENG", 1) && nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES))
    {
        lengJiaoRect.x = roiRect.x;
        lengJiaoRect.y = roiRect.y + roiRect.height - lengJiaoLength;
        lengJiaoRect &= globalRC;
        lengJiaoMat = srcImage(lengJiaoRect);
        bIsDetectLengJiao = true;
    }
    else if ((isSurfaceCamera("DUANLENG", 0) && nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES)
        || (isSurfaceCamera("DUANLENG", 1) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES))
    {
        lengJiaoRect.x = roiRect.x + roiRect.width - lengJiaoLength;
        lengJiaoRect.y = roiRect.y + roiRect.height - lengJiaoLength;
        lengJiaoRect &= globalRC;
        lengJiaoMat = srcImage(lengJiaoRect);
        bIsDetectLengJiao = true;
    }
    else {
        return true;
    }

    if(bIsDetectLengJiao)
    {
        if(!detectByDL(lengJiaoMat, lengJiaoRect, targetImage, targetDefectResult, processedImage))
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " detect lengjiao by deeplearn failed!";
            targetDefectResult.emplace_back((int)DefectType::defect1);
            return false;
        }
    }
    return true;
}

bool XJAlgorithm::detectCharacter(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN1")
    {
        if((isSurfaceCamera("WAICHANG", 0) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_CHARACTER))) || 
        (isSurfaceCamera("WAICHANG", 1) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_CHARACTER))))//相机1，相机2
        {
            if(nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES)
            {   
                auto t1 = chrono::steady_clock::now();
                Rect matchRC;
                float scale = m_stParamsB.fParams.at("CHARACTER_MATCH_RESIZE_SCALE");
                float score = m_stParamsB.fParams.at("CHARACTER_MATCH_SCORE");
                bool bIsOK = false;
                for(float i=0.9;i<=1.1;i=i+0.01)
                {
                    Mat resizedTemp;
                    cv::resize(m_templateCharacterImage, resizedTemp, Size(0,0), i, i);
                    if(xjTemplateMatch(roiImage, resizedTemp, matchRC, score, scale))
                    {   
                        bIsOK = true;
                        break;
                    }
                    bIsOK = false;
                }
                if(!bIsOK){return bIsOK;}

                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    matchRC.x += roiRect.x;
                    matchRC.y += roiRect.y;
                    rectangle(processedImage, matchRC, Scalar(255, 255, 0), 5);
                
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " character detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                }
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectTiaoxingma(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.fParams.at("IS_CHECK_TIAOXINGMA"))
    {
        if(isSurfaceCamera("WAICHANG", 0))//相机1
        {
            if(nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES)//第二次拍照
            {
                auto t1 = chrono::steady_clock::now();
                Rect matchRC;
                float scale = m_stParamsB.fParams.at("TIAOXINGMA_MATCH_RESIZE_SCALE");
                float score = m_stParamsB.fParams.at("TIAOXINGMA_MATCH_SCORE");
                if(!xjTemplateMatch(roiImage, m_templateTiaoxingmaImage, matchRC, score, scale))
                {
                    return false;
                }

                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    matchRC.x += roiRect.x;
                    matchRC.y += roiRect.y;
                    rectangle(processedImage, matchRC, Scalar(255, 255, 0), 5);
                
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiaoxingma detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                }
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectLogo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN2")
    {
        if((isSurfaceCamera("WAIDUAN", 0) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_LOGO))) || 
        (isSurfaceCamera("WAIDUAN", 1) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_LOGO))))
        {
            if(nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
            {
                auto t1 = chrono::steady_clock::now();
                Rect matchRC;
                float scale = m_stParamsB.fParams.at("LOGO_MATCH_RESIZE_SCALE");
                float score = m_stParamsB.fParams.at("LOGO_MATCH_SCORE");
                // if(!xjTemplateMatch(roiImage, m_templateLogoImage, matchRC, score, scale))
                // {
                //     return false;
                // }
                bool bIsOK = false;
                for(float i=0.9;i<=1.1;i=i+0.01)
                {
                    Mat resizedTemp;
                    cv::resize(m_templateLogoImage, resizedTemp, Size(0,0), i, i);
                    if(xjTemplateMatch(roiImage, resizedTemp, matchRC, score, scale))
                    {   
                        bIsOK = true;
                        break;
                    }
                }
                if(!bIsOK){return bIsOK;}
                // Mat logoImage = roiImage(matchRC);
                // Mat hsvImage, binaryImage;
                // cvtColor(logoImage, hsvImage, COLOR_BGR2HSV);
                // inRange(hsvImage, Scalar(0,180,90), Scalar(10,220,120), binaryImage);
                // imwrite("logo-origin-" + to_string(m_stParamsA.boardId) + ".png", logoImage);
                // imwrite("logo-hsv-"+ to_string(m_stParamsA.boardId) + ".png", hsvImage);
                // imwrite("logo-binary-" + to_string(m_stParamsA.boardId) + ".png", binaryImage);
                

                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    matchRC.x += roiRect.x;
                    matchRC.y += roiRect.y;
                    rectangle(processedImage, matchRC, Scalar(255, 255, 0), 5);
                
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " logo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                }
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectByDL(const Mat &roiImage, const Rect &roiRect, Mat &targetImage, vector<int> &targetDefectResult, Mat &processedImage)
{
    //step1:pre-process
    int result = (int)DefectType::good;
    targetImage = preprocessImage(roiImage);
    const int logicId = m_stParamsA.logicId;
    vector<float> vTotalAre(m_stParamsB.vecFParams.at("NUM_CATEGORY")[logicId], 0);
    vector<vector<Detection>> vTotalDet(m_stParamsB.vecFParams.at("NUM_CATEGORY")[logicId], vector<Detection>());

    //step2:detect by DL
    vector<vector<Detection>> vResult;
    // if(!m_tensortRtInfer->getDetectionResult({targetImage}, vResult))
    if(m_stParamsA.boardId==200)
    {
        // cout << "cam: " << m_stParamsA.boardId << "\t获取yolo5结果" << endl;
        if(!m_tensortRtInfer->getDetectionResult({targetImage}, vResult)){return false;}
    }
    else
    {
        // cout << "cam: " << m_stParamsA.boardId << "\t获取yolo8结果" << endl;
        if(!m_tensortRtInfer->getYolo8Result({targetImage}, vResult)){return false;}
    }


    // step3:post-process
    float scale = std::max(roiImage.rows, roiImage.cols) / (float)TARGET_SIZE;
    for (int i = 0; i != vResult.size(); ++i)
    {
        for (int j = 0; j != vResult[i].size(); ++j)
        {
            Detection &det = vResult[i][j];
            Rect box((det.bbox[0] - det.bbox[2] / 2) * scale, (det.bbox[1] - det.bbox[3] / 2) * scale, det.bbox[2] * scale, det.bbox[3] * scale);
            float boxArea = m_stParamsB.fParams.at("IS_USE_MODEL_CONFIG")?(det.bbox[2]*det.bbox[3])/((float)TARGET_SIZE*(float)TARGET_SIZE):box.area();
            box.x += roiRect.x;
            box.y += roiRect.y;
            // int width = box.width;
            // int height = box.height;
            if (!isDisableDet(det.class_id))
            {
                if (det.conf >= m_vMinDefectProb[(int)det.class_id])
                {                    
                    auto iterAreaType = m_stParamsB.vecFParams.find("BOARD_" + to_string(m_stParamsA.boardId) + "DEFECT_AREA_STAT_MODE");
                    if (iterAreaType == m_stParamsB.vecFParams.end() || iterAreaType->second.at((int)det.class_id) == (int)DefectAreaStatMode::TOTAL_AREA)
                    {
                        vTotalAre[(int)det.class_id] += boxArea; 
                        vTotalDet[(int)det.class_id].push_back(det);
                    }                   
                }
                if (boxArea > m_vMinDefectArea[(int)det.class_id] && det.conf >= m_vMinDefectProb[(int)det.class_id])
                {
                    result = det.class_id + 3;
                    targetDefectResult.emplace_back(result);
                    rectangle(processedImage, box, Scalar(0, 0, 255), 5);
                    vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), to_string(result), to_string(box.x), to_string(box.y), to_string(box.width), to_string(box.height), to_string(box.width*box.height)};
                    m_defectInformations.push_back(defectInfor);
                    stringstream ss;
                    string text1;
                    ss.setf(ios::fixed);
                    ss << setprecision(2) << det.conf;
                    text1 = ss.str();
                    string text = to_string((int)det.class_id) + " " + text1;
                    int y = box.y-70>0?box.y:box.y+70;
                    int x = box.x+box.width+200<processedImage.cols?box.x:processedImage.cols-200;
                    ft2->putText(processedImage, text, cv::Point(x, y), 70, DRAW_NG_COLOR, cv::FILLED, cv::LINE_AA, true);
                    if(m_stParamsB.fParams.at("IS_DEBUG"))
                    {
                        // std::cout << "cam[" << m_stParamsA.boardId + 1 << "]    ---det.class_id:" << det.class_id << "---det.conf:" << det.conf << "---box.area:" << box.area() << std::endl;
                        std::cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                  << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                  << " ---det.class_id:" << det.class_id << "---det.conf:" << det.conf << "---box.area:" << boxArea
                                  << std::endl;
                    }
                }
            }
        }
        for(int m=0;m!=vTotalDet.size();++m)
        {
            if(vTotalAre[m]>m_vMinDefectArea[m])
            {
                for(int n=0;n!=vTotalDet[m].size();++n)
                {
                    Detection &det = vTotalDet[m][n];
                    Rect box((det.bbox[0] - det.bbox[2] / 2) * scale, (det.bbox[1] - det.bbox[3] / 2) * scale, det.bbox[2] * scale, det.bbox[3] * scale);
                    box.x += roiRect.x;
                    box.y += roiRect.y;
                    result = det.class_id + 3;
                    targetDefectResult.emplace_back(result);
                    rectangle(processedImage, box, Scalar(0, 0, 255), 5);
                    vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), to_string(result), to_string(box.x), to_string(box.y), to_string(box.width), to_string(box.height), to_string(box.width*box.height)};
                    m_defectInformations.push_back(defectInfor);
                    stringstream ss;
                    string text1;
                    ss.setf(ios::fixed);
                    ss << setprecision(2) << det.conf;
                    text1 = ss.str();
                    string text = to_string((int)det.class_id) + " " + text1;
                    int y = box.y-70>0?box.y:box.y+70;
                    int x = box.x+box.width+200<processedImage.cols?box.x:processedImage.cols-200;
                    ft2->putText(processedImage, text, cv::Point(x, y), 70, DRAW_NG_COLOR, cv::FILLED, cv::LINE_AA, true);
                }
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectAEnhanceDefect(
    const Mat &target1024,
    const Mat &roiImage,
    const Rect &roiRect,
    vector<int> &defectResult,
    Mat &processedImage)
{
    if(!m_tensortRtInfer_aEnhance || target1024.empty() || !isAEnhanceCamera())
    {
        return true;
    }

    static const array<int, 4> modelToResult = {6, 4, 5, 10};
    static const array<int, 4> modelToOriginalClass = {3, 1, 2, 7};
    try
    {
        Mat grayImage;
        if(target1024.channels() == 1)
        {
            grayImage = target1024;
        }
        else
        {
            cvtColor(target1024, grayImage, COLOR_BGR2GRAY);
        }

        const int sampleX = min(m_aEnhanceModelConfig.graySampleX, grayImage.cols - 1);
        const int sampleY = min(m_aEnhanceModelConfig.graySampleY, grayImage.rows - 1);
        const uchar sampleGray = grayImage.at<uchar>(sampleY, sampleX);
        Mat enhancedGray = sampleGray <= m_aEnhanceModelConfig.grayThreshold
            ? enhanceContrastPercent(grayImage, 0.3, 1.0)
            : grayImage;
        Mat enhancedImage;
        cvtColor(enhancedGray, enhancedImage, COLOR_GRAY2BGR);

        vector<vector<Detection>> batchResults;
        if(!m_tensortRtInfer_aEnhance->getYolo8RawResult({enhancedImage}, batchResults))
        {
            return false;
        }

        const float scale = max(roiImage.rows, roiImage.cols) / static_cast<float>(TARGET_SIZE);
        const float targetArea = static_cast<float>(target1024.rows * target1024.cols);
        const Rect processedImageBounds(0, 0, processedImage.cols, processedImage.rows);
        for(const vector<Detection>& detections : batchResults)
        {
            for(const Detection& detection : detections)
            {
                const int modelClass = static_cast<int>(detection.class_id);
                if(modelClass < 0 || modelClass >= static_cast<int>(modelToResult.size()))
                {
                    continue;
                }
                const float normalizedArea = detection.bbox[2] * detection.bbox[3] / targetArea;
                if(detection.conf < m_aEnhanceModelConfig.minProbabilities[modelClass]
                    || normalizedArea < m_aEnhanceModelConfig.minAreas[modelClass]
                    || isDisableDet(static_cast<float>(modelToOriginalClass[modelClass])))
                {
                    continue;
                }

                Rect box(
                    static_cast<int>((detection.bbox[0] - detection.bbox[2] / 2.0f) * scale) + roiRect.x,
                    static_cast<int>((detection.bbox[1] - detection.bbox[3] / 2.0f) * scale) + roiRect.y,
                    static_cast<int>(detection.bbox[2] * scale),
                    static_cast<int>(detection.bbox[3] * scale));
                box &= processedImageBounds;
                if(box.empty())
                {
                    continue;
                }

                const int result = modelToResult[modelClass];
                if(find(defectResult.begin(), defectResult.end(), result) == defectResult.end())
                {
                    defectResult.emplace_back(result);
                }
                rectangle(processedImage, box, DRAW_NG_COLOR, 5);
                vector<string> defectInformation = {
                    m_stParamsB.strParams.at("IPU"),
                    to_string(m_nCaptureTimes),
                    to_string(m_stParamsA.boardId),
                    to_string(m_productCount),
                    to_string(result),
                    to_string(box.x),
                    to_string(box.y),
                    to_string(box.width),
                    to_string(box.height),
                    to_string(box.area())
                };
                m_defectInformations.push_back(move(defectInformation));

                stringstream confidenceText;
                confidenceText.setf(ios::fixed);
                confidenceText << setprecision(2) << detection.conf;
                const string label = to_string(modelClass) + " " + confidenceText.str();
                const int textY = box.y - 70 > 0 ? box.y : box.y + 70;
                const int textX = box.x + box.width + 200 < processedImage.cols
                    ? box.x
                    : processedImage.cols - 200;
                ft2->putText(processedImage, label, Point(textX, textY), 70, DRAW_NG_COLOR, FILLED, LINE_AA, true);
            }
        }

        if(m_stParamsB.fParams.at("IS_DEBUG"))
        {
            cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " AEnhance graySample("
                 << sampleX << "," << sampleY << ")=" << static_cast<int>(sampleGray)
                 << " threshold=" << m_aEnhanceModelConfig.grayThreshold
                 << " enhance=" << (sampleGray <= m_aEnhanceModelConfig.grayThreshold ? "yes" : "no")
                 << endl;
        }
        return true;
    }
    catch(const exception& error)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " A enhance detect exception: " << error.what();
        return false;
    }
}

bool XJAlgorithm::detectColorSpot(const Mat &image, vector<int> &defectResult, Mat &processedImage)
{
    int detectorKey = 0;
    int defectType = 0;
    string surfaceName;
    const string& ipu = m_stParamsB.strParams.at("IPU");

    if(ipu == "TIAN2" && isSurfaceCamera("A"))
    {
        if(isDisableDet(3.0f))
        {
            return true;
        }
        defectType = kAColorSpotResult;
        surfaceName = "tiangai A";
    }
    else if((ipu == "TIAN1" || ipu == "DI1") && isSurfaceCamera("NEITUO"))
    {
        if(m_nCaptureTimes != (int)CaptureImageTimes::FIRST_TIMES
            && m_nCaptureTimes != (int)CaptureImageTimes::SECOND_TIMES)
        {
            return true;
        }
        detectorKey = m_nCaptureTimes;
        defectType = kInnerColorSpotResult;
        surfaceName = ipu == "TIAN1" ? "tiangai pingka" : "digai neituo";
    }
    else
    {
        return true;
    }

    const auto detector = m_colorSpotDetectors.find(detectorKey);
    if(detector == m_colorSpotDetectors.end() || !detector->second)
    {
        return true;
    }

    try
    {
        Mat colorImage;
        toColorImage(image, colorImage, false);
        const color_spot::DetectionResult detection = detector->second->detect(colorImage);
        if(!detection.alignmentOk)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " " << surfaceName
                     << " color spot alignment failed, result ignored.";
            return true;
        }

        if(detection.defects.empty())
        {
            return true;
        }

        const Rect imageRect(0, 0, processedImage.cols, processedImage.rows);
        bool hasValidDefect = false;
        for(const color_spot::Defect& defect : detection.defects)
        {
            const Rect box = defect.bbox & imageRect;
            if(box.empty())
            {
                continue;
            }

            if(!hasValidDefect && find(defectResult.begin(), defectResult.end(), defectType) == defectResult.end())
            {
                defectResult.emplace_back(defectType);
            }
            hasValidDefect = true;

            rectangle(processedImage, box, DRAW_NG_COLOR, 5);
            vector<string> defectInfor = {
                m_stParamsB.strParams.at("IPU"),
                to_string(m_nCaptureTimes),
                to_string(m_stParamsA.boardId),
                to_string(m_productCount),
                to_string(defectType),
                to_string(box.x),
                to_string(box.y),
                to_string(box.width),
                to_string(box.height),
                to_string(defect.area)
            };
            m_defectInformations.push_back(std::move(defectInfor));
        }

        if(m_stParamsB.fParams.at("IS_DEBUG"))
        {
            cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " " << surfaceName << " color spot defect count: "
                 << detection.defects.size() << ", time cost: " << detection.elapsedMs << " ms" << endl;
        }
    }
    catch(const exception& e)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " " << surfaceName
                 << " color spot detect exception: " << e.what();
        return false;
    }

    return true;
}



bool XJAlgorithm::locateNeituoSideGapROI(const Mat& image, const Rect &roiRC,  Rect &leftRC, Rect &rightRC)
{
    Rect globalRC(0, 0, image.cols, image.rows);
    int grayLeftThresh1 = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_LEFT1_THRESHOLD");
    int grayRightThresh1 = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_RIGHT1_THRESHOLD");
    int grayLeftThresh2 = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_LEFT2_THRESHOLD");
    int grayRightThresh2 = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_RIGHT2_THRESHOLD");
    int leftRoiOffsetX = m_stParamsB.fParams.at("NEITUO_LEFT_ROI_OFFSET_X");
    int rightRoiOffsetX = m_stParamsB.fParams.at("NEITUO_RIGHT_ROI_OFFSET_X");
    Rect leftRoiRC1, leftRoiRC2, rightRoiRC1, rightRoiRC2;
    leftRoiRC1 = leftRC;
    leftRoiRC1.height = 100;
    leftRoiRC2 = leftRC;
    leftRoiRC2.y = leftRC.br().y - 100;
    leftRoiRC2.height = 100;
    rightRoiRC1 = leftRoiRC1;
    rightRoiRC2 = leftRoiRC2;
    rightRoiRC1.x = rightRC.x;
    rightRoiRC2.x = rightRC.x;
    leftRoiRC1 &= globalRC;
    leftRoiRC2 &= globalRC;
    rightRoiRC1 &= globalRC;
    rightRoiRC2 &= globalRC;

    if(leftRoiRC1.height>0&&leftRoiRC1.width>0&&leftRoiRC2.height>0&&leftRoiRC2.width>0)
    {
        int x1, x2;
        Mat leftRoiImage1 = image(leftRoiRC1);
        Mat leftRoiImage2 = image(leftRoiRC2);
        if (findHorizontalEdge(leftRoiImage1, x1, grayLeftThresh1, false, true) &&
            findHorizontalEdge(leftRoiImage2, x2, grayLeftThresh2, false, true))
        {
            leftRC.x += std::max(x1, x2) + leftRoiOffsetX;
        }
        else
        {
            leftRC.height = 0;
            leftRC.width = 0;
        }
    }
    else
    {
        leftRC.height = 0;
        leftRC.width = 0;
    }
    if(rightRoiRC1.height>0&&rightRoiRC1.width>0&&rightRoiRC2.height>0&&rightRoiRC2.width>0)
    {
        int x1, x2;
        Mat rightRoiImage1 = image(rightRoiRC1);
        Mat rightRoiImage2 = image(rightRoiRC2);
        if (findHorizontalEdge(rightRoiImage1, x1, grayRightThresh1, true, true) &&
            findHorizontalEdge(rightRoiImage2, x2, grayRightThresh2, true, true))
        {
            rightRC.x += std::min(x1, x2) - rightRoiOffsetX - rightRC.width;
        }
        else
        {
            rightRC.height = 0;
            rightRC.width = 0;
        }
    }
    else
    {
        rightRC.height = 0;
        rightRC.width = 0;
    }

    return true;
}

bool XJAlgorithm::locateNeituoGapROI(const Mat& image, const Rect &roiRC,  Rect &dstRC, const int nCaptureTimes)
{
    Rect globalRC(0, 0, image.cols, image.rows);
    if(nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
    {
        int biax = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_X");
        int biay = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_Y");
        int roiWidth = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_WIDTH");
        int roiHeight = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_HEIGHT");
        int grayThresh = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_UP_THRESHOLD");
        int dstRoiHeight = m_stParamsB.fParams.at("NEITUO_TOP_ROI_HEIGHT");
        int dstRoiOffsetY = m_stParamsB.fParams.at("NEITUO_TOP_ROI_OFFSET_Y");
        Rect roiRC1(roiRC.x + biax, roiRC.y - biay, roiWidth, roiHeight);
        Rect roiRC2(roiRC.br().x - biax - roiWidth, roiRC.y - biay, roiWidth, roiHeight);
        roiRC1 &= globalRC;
        roiRC2 &= globalRC;
        if(roiRC1.height<=0||roiRC1.width<=0||roiRC2.height<=0||roiRC2.width<=0)
        {
            return false;
        }
        Mat roiImage1 = image(roiRC1);
        Mat roiImage2 = image(roiRC2);

        int y1, y2;
        if(!findVerticalEdge(roiImage1, y1, grayThresh,  false, true))
        {
            return false;
        }

        if(!findVerticalEdge(roiImage2, y2, grayThresh,  false, true))
        {
            return false;
        }
        y1 += roiRC1.y;
        y2 += roiRC2.y;

        int y = std::max(y1, y2) + dstRoiOffsetY;
        dstRC = Rect(roiRC1.x, y, roiRC2.x - roiRC1.x, dstRoiHeight) & globalRC;
    }
    else
    {
        int biax = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_X");
        int biay = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_Y");
        int roiWidth = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_WIDTH");
        int roiHeight = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_HEIGHT");
        int grayThresh = m_stParamsB.fParams.at("NEITUO_ROI_OFFSET_DOWN_THRESHOLD");
        int dstRoiHeight = m_stParamsB.fParams.at("NEITUO_BOTTLE_ROI_HEIGHT");
        int dstRoiOffsetY = m_stParamsB.fParams.at("NEITUO_BOTTLE_ROI_OFFSET_Y");
        Rect roiRC1(roiRC.x + biax, roiRC.br().y + biay - roiHeight, roiWidth, roiHeight);
        Rect roiRC2(roiRC.br().x - biax - roiWidth, roiRC.br().y + biay - roiHeight, roiWidth, roiHeight);
        roiRC1 &= globalRC;
        roiRC2 &= globalRC;
        if(roiRC1.height<=0||roiRC1.width<=0||roiRC2.height<=0||roiRC2.width<=0)
        {
            return false;
        }
        Mat roiImage1 = image(roiRC1);
        Mat roiImage2 = image(roiRC2);

        int y1, y2;
        if(!findVerticalEdge(roiImage1, y1, grayThresh, true, true))
        {
            return false;
        }
        if(!findVerticalEdge(roiImage2, y2, grayThresh, true, true))
        {
            return false;
        }
        y1 += roiRC1.y;
        y2 += roiRC2.y;

        int y = std::min(y1, y2) - dstRoiOffsetY;
        dstRC = Rect(roiRC1.x, y - dstRoiHeight, roiRC2.x - roiRC1.x, dstRoiHeight) & globalRC;
    }
    return true;
}

int XJAlgorithm::detectA1PhotometricStereo(const Mat& image, const int nCaptureTimes, Mat& outputImage)
{
    try {
        if (!isSurfaceCamera("A")) {
            return (int)PhotoStereoStatus::Skipped;
        }

        auto iter = m_stParamsB.fParams.find("IS_ENABLE_A_PHOTOMETRIC_STEREO");
        if (iter == m_stParamsB.fParams.end() || iter->second <= 0) {
            return (int)PhotoStereoStatus::Skipped;
        }

        if (nCaptureTimes == (int)CaptureImageTimes::UNKNOWN_TIMES) {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " invaild capture times!";
            m_vPhotometricStereoImages.clear();
            return (int)PhotoStereoStatus::Error;
        }
        if (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) {
            m_vPhotometricStereoImages.clear();
        }
        const int iTotalCaptureNum = m_stParamsB.vecFParams.at("CAMERA_TOTAL_IMAGES").at(m_stParamsA.logicId);
        if (nCaptureTimes != (m_vPhotometricStereoImages.size() + 1) || iTotalCaptureNum < 3) {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " captureNum: " << nCaptureTimes << ", imageCount:" << m_vPhotometricStereoImages.size();
            return (int)PhotoStereoStatus::Error;
        }

        m_vPhotometricStereoImages.emplace_back(image);  // 收集图片
        if (nCaptureTimes != iTotalCaptureNum)
        {
            return (int)PhotoStereoStatus::Waiting;  // 等收集齐图片
        }

        const string& sType = m_stParamsB.strParams.at("A_PHOTOMETRIC_STEREO_RESULT_TYPE");
        if ("none" == sType) {
            return (int)PhotoStereoStatus::Skipped;
        }
        auto t1 = chrono::steady_clock::now();
        for (auto& img : m_vPhotometricStereoImages) {
            toGrayImage(img);    
        }
        vector<float> vFSlants = m_stParamsB.vecFParams.at("A_PHOTOMETRIC_STEREO_SLANTS");
        vector<float> vFTilts = m_stParamsB.vecFParams.at("A_PHOTOMETRIC_STEREO_TILTS");
        std::vector<std::string> result_type = {"albedo"};
        if ("gradient" == sType) {
            result_type.emplace_back("gradient");
        }
        std::vector<double> slants(vFSlants.begin(), vFSlants.end());
        std::vector<double> tilts(vFTilts.begin(), vFTilts.end());
        PhotometricStereoResult res = photometric_stereo(
            m_vPhotometricStereoImages, slants, tilts, result_type, "poisson");
        if ("gradient" == sType) {
            cv::Mat mean_curvature = derivate_vector_field(res.gradient, 1.0, "mean_curvature");
            cv::Mat normalize_mean_curvature = visualize_float_image(mean_curvature, "percentile", 1.0, 99.0);
            outputImage = normalize_mean_curvature;
        } else {
            cv::Mat normalize_albedo = visualize_float_image(res.albedo, "minmax", 0.0, 1.0);
            outputImage = normalize_albedo;
        }
        auto t2 = chrono::steady_clock::now();
        LogINFO << "Algo Board[" << m_stParamsA.boardId + 1 << "-" << m_stParamsA.logicId << "]"
                << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                << " photometricStereo time cost: "
                << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds";
    } catch(const exception& e) {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " photometric stereo catch error:" << e.what();
        return (int)PhotoStereoStatus::Error;
    }

    return (int)PhotoStereoStatus::Completed;
}

int XJAlgorithm::detectWordopPhotometricStereo(const cv::Mat& image, const int nCaptureTimes, cv::Mat& outputImage)
{
    int ret = (int)PhotoStereoStatus::Completed;
#ifdef WORDOP
    try {
        auto iter = m_stParamsB.vecFParams.find("IS_CAMERA_USE_WORDOP_PHOTOMETRIC_STEREO");
        if (iter == m_stParamsB.vecFParams.end() || iter->second.at(m_stParamsA.boardId) <= 0) {
            return (int)PhotoStereoStatus::Skipped;
        }
        wordop::RunnerConfig runner_config;
        wordop::PhotometricStereoRunner runner;
        wordop::PhotometricStereoOutputs outputs = runner.run(image, runner_config);
        outputImage = outputs.dst0;
    } catch(const exception& e) {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " wordop photometric stereo catch error:" << e.what();
        return (int)PhotoStereoStatus::Error;
    }

    ret = (int)PhotoStereoStatus::Completed;
#else
    ret = (int)PhotoStereoStatus::Skipped;
#endif
    return ret;
}

bool XJAlgorithm::detectNeituoGap(const Mat& image, const Rect &roiRC, Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") != "DI1")
    {
        return true;
    }

    if(isSurfaceCamera("NEITUO") && bool(m_stParamsA.fParams.at((int)FloatParamIndex::IS_CHECK_NEITUO_GAP)))
    {
        //step0: intial parameters
        const int gapThresh = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsB.fParams.at("NEITUO_GAP_UP_THRESHOLD") : m_stParamsB.fParams.at("NEITUO_GAP_DOWN_THRESHOLD");
        // const int gapWidth = m_stParamsB.fParams.at("NEITUO_GAP_WIDTH");
        float gapWidth =  m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_GAP);
        float leftSideGapWidth = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_FIRST_LEFT_SIDE_GAP):m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_SECOND_LEFT_SIDE_GAP);
        float rightSideGapWidth = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_FIRST_RIGHT_SIDE_GAP):m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_SECOND_RIGHT_SIDE_GAP);
        const int sideLeftThresh = m_stParamsB.fParams.at("NETTUO_LEFT_THRESHOLD");
        const int sideRightThresh = m_stParamsB.fParams.at("NETTUO_RIGHT_THRESHOLD");
        int minGapLength = m_stParamsB.fParams.at("NETTUO_MIN_GAP_LENGTH");
        int biasY = m_stParamsB.fParams.at("NETTUO_SIDE_ROI_OFFSET_Y");
        int sideWidth = m_stParamsB.fParams.at("NETTUO_SIDE_ROI_WIDTH");
        int sideHeight = m_stParamsB.fParams.at("NETTUO_SIDE_ROI_HEIGHT");
        bool bIsOK = true;
        Rect globalRC(0, 0, image.cols, image.rows);
        
        //step1: located detect roi region
        // 定位上下内托间隙的ROI
        Rect detRoiRC;
        if(!locateNeituoGapROI(image, roiRC,  detRoiRC, nCaptureTimes))
        {
            return true;
        }
        if(detRoiRC.width==0||detRoiRC.height==0)
        {
            imwrite("./test/neituobad" + to_string(m_stParamsA.boardId) + "-pic" + to_string(nCaptureTimes) + ".png", image);
            return true;
        }

        // 定位左右内托间隙的ROI
        Rect leftRoiRC, rightRoiRC;
        leftRoiRC.y = detRoiRC.y > image.rows/2 ? roiRC.y+biasY:roiRC.br().y-biasY-sideHeight;
        rightRoiRC.y  = leftRoiRC.y;
        leftRoiRC.x = roiRC.x;
        rightRoiRC.x = roiRC.br().x - sideWidth;
        leftRoiRC.width = sideWidth;
        rightRoiRC.width = sideWidth;
        leftRoiRC.height = sideHeight;
        rightRoiRC.height = sideHeight;
        locateNeituoSideGapROI(image, roiRC, leftRoiRC, rightRoiRC);
        leftRoiRC &= globalRC;
        rightRoiRC &= globalRC;
        Mat grayLeftImage, binaryLeftImage, grayRightImage, binaryRightImage;
        vector<vector<Point>> leftContours, rightContours;

        // 检测左侧内托间隙
        if(leftRoiRC.width>0&&leftRoiRC.height>0)
        {
            Mat leftRoiImage = image(leftRoiRC);
            toGrayImage(leftRoiImage, grayLeftImage);
            blur(grayLeftImage, grayLeftImage, Size(3, 3));
            threshold(grayLeftImage, binaryLeftImage, sideLeftThresh, 255, THRESH_BINARY_INV);

            //step3: check defect and draw result
            findContours(binaryLeftImage, leftContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            if(leftContours.size() != 0)
            {
                float leftGapWidth = 0;
                for(size_t i = 0 ; i != leftContours.size(); ++i)
                {
                    RotatedRect box = minAreaRect(leftContours[i]);
                    float width = std::min(box.size.width, box.size.height);
                    float height = std::max(box.size.width, box.size.height);
                    float ratio =  width/height;
                    float aspectRatioThresh = m_stParamsB.fParams.at("NEITUO_GAP_ASPECT_RATIO_THRESHOLD");
                    if(ratio <= aspectRatioThresh && height >= minGapLength)
                    {
                        if(width >= leftGapWidth) leftGapWidth=width;
                        if(width>= leftSideGapWidth)
                        {
                            bIsOK = false;
                            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                     << " ratio:" << ratio << "<= thr:" << aspectRatioThresh << " and left Width:" << width
                                     << " >= thr:" << leftSideGapWidth;
                            drawContours(processedImage(leftRoiRC), leftContours, i, Scalar(0, 0, 255), 10);
                            rectangle(processedImage, leftRoiRC, Scalar(0, 0, 255), 5);
                            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), std::to_string(kInnerTrayGapResult), to_string(leftRoiRC.x), to_string(leftRoiRC.y), to_string(leftRoiRC.width), to_string(leftRoiRC.height), to_string(leftRoiRC.width*leftRoiRC.height)};
                            m_defectInformations.push_back(defectInfor);
                        }
                    }
                }

                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    stringstream ss;
                    string text1;
                    ss.setf(ios::fixed);
                    ss << setprecision(2) << leftGapWidth;
                    text1 = ss.str();
                    string text = "间隙大小：" + text1;
                    ft2->putText(processedImage, text, cv::Point(leftRoiRC.x, (int)(leftRoiRC.y + leftRoiRC.height/2)), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
            }
        }
        
        // 检测右侧内托间隙
        if(rightRoiRC.width>0&&rightRoiRC.height>0)
        {
            Mat rightRoiImage = image(rightRoiRC);
            toGrayImage(rightRoiImage, grayRightImage);
            blur(grayRightImage, grayRightImage, Size(3, 3));
            threshold(grayRightImage, binaryRightImage, sideRightThresh, 255, THRESH_BINARY_INV);

            //step3: check defect and draw result
            findContours(binaryRightImage, rightContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            if(rightContours.size() != 0)
            {
                float rightGapWidth = 0;
                for(size_t i = 0 ; i != rightContours.size(); ++i)
                {
                    RotatedRect box = minAreaRect(rightContours[i]);
                    float width = std::min(box.size.width, box.size.height);
                    float height = std::max(box.size.width, box.size.height);
                    float ratio =  width/height;
                    float aspectRatioThresh = m_stParamsB.fParams.at("NEITUO_GAP_ASPECT_RATIO_THRESHOLD");
                    if(ratio <= aspectRatioThresh && height >= minGapLength)
                    {
                        if(width >= rightGapWidth) rightGapWidth=width;
                        if( width>= rightSideGapWidth)
                        {
                            bIsOK = false;
                            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                     << " ratio:" << ratio << "<= thr:" << aspectRatioThresh << " and right Width:" << width
                                     << " >= thr:" << rightSideGapWidth;
                            drawContours(processedImage(rightRoiRC), rightContours, i, Scalar(0, 0, 255), 10);
                            rectangle(processedImage, rightRoiRC, Scalar(0, 0, 255), 5);
                            vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), std::to_string(kInnerTrayGapResult), to_string(rightRoiRC.x), to_string(rightRoiRC.y), to_string(rightRoiRC.width), to_string(rightRoiRC.height), to_string(rightRoiRC.width*rightRoiRC.height)};
                            m_defectInformations.push_back(defectInfor);
                        }
                        
                    }
                }

                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    stringstream ss;
                    string text1;
                    ss.setf(ios::fixed);
                    ss << setprecision(2) << rightGapWidth;
                    text1 = ss.str();
                    string text = "间隙大小：" + text1;
                    ft2->putText(processedImage, text, cv::Point(rightRoiRC.x-250, (int)(rightRoiRC.y + rightRoiRC.height/2)), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
            }
        }

        // 检测上下内托间隙
        Mat detRoiImage = image(detRoiRC);
        
        //step2: preprocess image
        Mat grayImage, binaryImage;
        toGrayImage(detRoiImage, grayImage);
        blur(grayImage, grayImage, Size(3, 3));
        threshold(grayImage, binaryImage, gapThresh, 255, THRESH_BINARY_INV);

        //step3: check defect and draw result
        
        vector<vector<Point>> contours;
        findContours(binaryImage, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
        if(contours.size() != 0)
        {
            float gapHeight = 0;
            for(size_t i = 0 ; i != contours.size(); ++i)
            {
                RotatedRect box = minAreaRect(contours[i]);
                float width = std::max(box.size.width, box.size.height);
                float height = std::min(box.size.width, box.size.height);
                float ratio =  height/width;
                float aspectRatioThresh = m_stParamsB.fParams.at("NEITUO_GAP_ASPECT_RATIO_THRESHOLD");
                if(ratio <= aspectRatioThresh && width >= minGapLength)
                {
                    if(height >= gapHeight) gapHeight=height;
                    if(height >= gapWidth)
                    {
                        bIsOK = false;
                        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                 << " ratio:" << ratio << "<= thr:" << aspectRatioThresh << " and height:" << height
                                 << " >= thr:" << gapWidth;
                        drawContours(processedImage(detRoiRC), contours, i, Scalar(0, 0, 255), 10);
                        rectangle(processedImage, detRoiRC, Scalar(0, 0, 255), 5);
                        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), std::to_string(kInnerTrayGapResult), to_string(detRoiRC.x), to_string(detRoiRC.y), to_string(detRoiRC.width), to_string(detRoiRC.height), to_string(detRoiRC.width*detRoiRC.height)};
                        m_defectInformations.push_back(defectInfor);
                    }
                }
            }

            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(2) << gapHeight;
                text1 = ss.str();
                string text = "间隙大小：" + text1;
                if(nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
                {
                    ft2->putText(processedImage, text, cv::Point(detRoiRC.x, detRoiRC.y+70), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
                else
                {
                    ft2->putText(processedImage, text, cv::Point(detRoiRC.x, detRoiRC.y), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
            }
        }

        return bIsOK;
    }
    return true;
}

bool XJAlgorithm::detectNeiDuanHunliao(const Mat& image, Mat &processedImage)
{
    if(m_stParamsB.strParams.at("IPU") != "DI1" || !isSurfaceCamera("NEIDUAN"))
    {
        return true;
    }

    if(m_stParamsA.logicId == (int)m_stParamsB.fParams.at("CHECK_NEIDUANHUNLIAO_BOARD") && bool(m_stParamsA.fParams.at((int)FloatParamIndex::IS_CHECK_NEIDUAN_HUNLIAO)))
    {
        bool bIsOK = true;
        Rect globalRC(0, 0, image.cols, image.rows);
        const int biax = m_stParamsB.fParams.at("HUNLIAO_ROI_OFFSET_X");
        const int biay = m_stParamsB.fParams.at("HUNLIAO_ROI_OFFSET_Y");
        const int roiWidth = m_stParamsB.fParams.at("HUNLIAO_ROI_OFFSET_WIDTH");
        const int grayDown = m_stParamsB.fParams.at("HUNLIAO_NEITUO_GRAY_DOWN_THRESHOLD");
        const int grayUp = m_stParamsB.fParams.at("HUNLIAO_NEITUO_GRAY_UP_THRESHOLD");
        Rect roiRC1(image.cols/2.0 - biax, image.rows - biay, roiWidth, biay);
        Rect roiRC2(image.cols/2.0 + biax, image.rows - biay, roiWidth, biay);
        roiRC1 &= globalRC;
        roiRC2 &= globalRC;
        if(roiRC1.height<=0||roiRC1.width<=0||roiRC2.height<=0||roiRC2.width<=0)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " invail ROI!";
            return false;
        }
        Mat roiImage1 = image(roiRC1);
        Mat roiImage2 = image(roiRC2);

        int y1, y2;
        Mat grayImage1, grayImage2;
        toGrayImage(roiImage1, grayImage1, false);
        toGrayImage(roiImage2, grayImage2, false);
        findVerticalEdge(grayImage1, y1, grayDown, true, false);
        findVerticalEdge(grayImage2, y2, grayDown, true, false);
        y1 += roiRC1.y;
        y2 += roiRC2.y;

        Rect roiRC3 = roiRC1;
        Rect roiRC4 = roiRC2;
        roiRC3.height = y1 - roiRC1.y - m_stParamsB.fParams.at("HUNLIAO_OFFSET_Y");
        roiRC4.height = y2 - roiRC2.y - m_stParamsB.fParams.at("HUNLIAO_OFFSET_Y");
        roiRC3 &= globalRC;
        roiRC4 &= globalRC;
        if(roiRC3.height<=0||roiRC3.width<=0||roiRC4.height<=0||roiRC4.width<=0)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " invail ROI!";
            return false;
        }
        Mat roiImage3 = image(roiRC3);
        Mat roiImage4 = image(roiRC4);
        
        int y3, y4;
        Mat grayImage3, grayImage4;
        toGrayImage(roiImage3, grayImage3, false);
        toGrayImage(roiImage4, grayImage4, false);
        findVerticalEdge(grayImage3, y3, grayUp, true, true);
        findVerticalEdge(grayImage4, y4, grayUp, true, true);
        y3 += roiRC3.y;
        y4 += roiRC4.y;

        float distance = (fabs(y1 - y3) + fabs(y2 - y4))/2.0;
        m_minNeituoHeight = m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_MIN_HEIGHT_DIFF);
        m_maxNeituoHeight = m_stParamsA.fParams.at((int)FloatParamIndex::NEITUO_MAX_HEIGHT_DIFF);
        if(distance < m_minNeituoHeight || distance > m_maxNeituoHeight)
        {
            LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                     << " neituo height not in range[" << m_minNeituoHeight << ", " << m_maxNeituoHeight << "]!";
            bIsOK = false;
        }

        if(m_stParamsB.fParams.at("IS_DEBUG"))
        {
            cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " neituo heigth distance pixel = " << distance << endl;
            line(processedImage, Point(roiRC1.x, y1), Point(roiRC2.x, y2), Scalar(255, 0, 255), 3);
            line(processedImage, Point(roiRC3.x, y3), Point(roiRC4.x, y4), Scalar(255, 0, 255), 3);
            rectangle(processedImage, roiRC1, DRAW_OK_COLOR, 2);
            rectangle(processedImage, roiRC2, DRAW_OK_COLOR, 2);
            rectangle(processedImage, roiRC3, Scalar(255, 255, 0), 2);
            rectangle(processedImage, roiRC4, Scalar(255, 255, 0), 2);
            stringstream ss;
            string text1;
            ss.setf(ios::fixed);
            ss << setprecision(1) << distance;
            text1 = ss.str();
            string text = "内托厚度：" + text1;
            ft2->putText(processedImage, text, Point(roiRC3.x, roiRC3.y), 50, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
        }
        return bIsOK;
    }
    return true;
}

bool XJAlgorithm::isDisableDet(const float defectType)
{
    for(size_t i = 0; i != m_vDisableDefectType.size(); ++i)
    {
        if(m_vDisableDefectType[i] ==  defectType)
        {
            return true;
        }
    }
    return false;
}

bool XJAlgorithm::detectYoubaohumo(const Mat& image, Mat &processedImage)
{
    if(m_stParamsB.strParams.at("IPU") == "DI2")
    {
        if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_BAOHUMO : FloatParamIndex::RIGHT_IS_CHECK_BAOHUMO))))
        {
            Mat grayImage, binaryImage,  morphImage;
            toGrayImage(image, grayImage);
            blur(grayImage, grayImage, Size(5, 5));
            threshold(grayImage, binaryImage, 15, 255, THRESH_BINARY);
            
            Mat knl1 = getStructuringElement(MORPH_RECT, Size(3, 3));
            Mat knl2 = getStructuringElement(MORPH_RECT, Size(23, 23));
            morphologyEx(binaryImage, morphImage, MORPH_OPEN, knl2);
            morphologyEx(morphImage, morphImage, MORPH_CLOSE, knl1);
            absdiff(binaryImage, morphImage, morphImage);

            bool bIsOK = false;
            m_baohumoEdgeArea = m_stParamsA.fParams.at((int)FloatParamIndex::BAOHUMO_EDGE_AREA);
            vector<vector<Point>> contours;
            findContours(morphImage, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            for(size_t i = 0 ; i != contours.size(); ++i)
            {
                if(contourArea(contours[i]) >= m_baohumoEdgeArea)
                {
                    bIsOK = true;
                    break;
                }
            }
            return bIsOK;
        }
    }

    return true;
}

bool XJAlgorithm::detectDiGaiBaoHuMo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "DI2")
    {
        if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_BAOHUMO : FloatParamIndex::RIGHT_IS_CHECK_BAOHUMO))))//相机3
        {
            auto t1 = chrono::steady_clock::now();
            vector<Mat> vImages;
            vImages.push_back(roiImage);
            vector<float> vResultConfidences;
            vector<int> vResults;
            float confidenceThresh = m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::BAOHUMO_CONFIDENCE_THRESHOLD : FloatParamIndex::RIGHT_BAOHUMO_CONFIDENCE_THRESHOLD));
            
            if(!m_tensortRtInfer_cls->getClassifyResult(vImages, vResults, vResultConfidences, confidenceThresh))
            {
                return false;
            }
            int result = vResults[0];
            stringstream ss;
            string text1;
            ss.setf(ios::fixed);
            ss << setprecision(2) << vResultConfidences[0];
            text1 = ss.str();
            string text = to_string(vResults[0]) + " " + text1;
            int y = roiRect.y-70>0?roiRect.y:roiRect.y+70;
            int x = roiRect.x+roiRect.width+200<processedImage.cols?roiRect.x:processedImage.cols-200;
            ft2->putText(processedImage, text, cv::Point(x, y), 70, cv::Scalar(0,255,255), cv::FILLED, cv::LINE_AA, true);  
            if(m_stParamsB.fParams.at("IS_DEBUG")){cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " baohumo confidence" << vResults[0] << ": "<< vResultConfidences[0] << endl;}
            if(result!=0)
            {
                rectangle(processedImage, roiRect, DRAW_NG_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " digaibaohumo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                }
                return false;
            }
            else
            {
                rectangle(processedImage, roiRect, DRAW_OK_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " digaibaohumo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                }
                return true;
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectTianGaiBaoHuMo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN2")
    {
        if((isSurfaceCamera("WAIDUAN", 0) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_TIANGAI_BAOHUMO))) || 
            (isSurfaceCamera("WAIDUAN", 1) && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_TIANGAI_BAOHUMO))))//相机1、2
        {
            auto t1 = chrono::steady_clock::now();
            vector<Mat> vImages;
            vImages.push_back(roiImage);
            vector<float> vResultConfidences;
            vector<int> vResults;
            float confidenceThresh = isSurfaceCamera("WAIDUAN", 0)?m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_TIANGAI_BAOHUMO_CONFIDENCE_THRESHOLD)\
            :m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_TIANGAI_BAOHUMO_CONFIDENCE_THRESHOLD);
            
            if(!m_outer_short_film_engine->getClassifyResult(vImages, vResults, vResultConfidences, confidenceThresh))
            {
                return false;
            }
            int result = vResults[0];
            stringstream ss;
            string text1;
            ss.setf(ios::fixed);
            ss << setprecision(2) << vResultConfidences[0];
            text1 = ss.str();
            string text = to_string(result) + " " + text1;
            int y = roiRect.y-70>0?roiRect.y:roiRect.y+70;
            int x = roiRect.x+roiRect.width+200<processedImage.cols?roiRect.x:processedImage.cols-200;
            ft2->putText(processedImage, text, cv::Point(x, y), 70, cv::Scalar(0,255,255), cv::FILLED, cv::LINE_AA, true);  
            if(m_stParamsB.fParams.at("IS_DEBUG")){cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]" << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string()) << " tiangai baohumo confidence" << result << ": "<< vResultConfidences[0] << endl;}
            if(result!=0)
            {
                rectangle(processedImage, roiRect, DRAW_NG_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiangaibaohumo detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                return false;
            }
            else
            {
                rectangle(processedImage, roiRect, DRAW_OK_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiangaibaohumo detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                return true;
            }
        }
    }
    return true;
}

bool XJAlgorithm::detectMianZhiHunLiao(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN2")
    {
        if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_MIANZHIHUNLIAO : FloatParamIndex::RIGHT_IS_CHECK_MIANZHIHUNLIAO))))//相机3
        {
            auto t1 = chrono::steady_clock::now();
            vector<Mat> vImages;
            vImages.push_back(roiImage);
            vector<float> vResultConfidences;
            vector<int> vResults;
            float confidenceThresh = 0.5;
            
            if(!m_tensortRtInfer_cls->getClassifyResult(vImages, vResults, vResultConfidences, confidenceThresh))
            {
                return false;
            }
            string result = to_string((int)m_stParamsB.vecFParams.at("MIANZHI_CATEGORY")[vResults[0]]);
            if(m_stParamsB.fParams.at("IS_DEBUG")){cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] Cap" << m_nCaptureTimes << " " << vResults[0] << ": "<< vResultConfidences[0] <<": "<< result << ": " << m_stParamsA.sProductName << endl;}
            if(result!=m_stParamsA.sProductName)
            {
                rectangle(processedImage, roiRect, DRAW_NG_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " mianzhihunliao detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                return false;
            }     
        }
    }
    return true;
}

bool XJAlgorithm::detectMianZhiHunLiaoEmb(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN2")
    {
        if(isSurfaceCamera("A") && bool(m_stParamsA.fParams.at(static_cast<int>(m_stParamsA.boardId == 0 ? FloatParamIndex::IS_CHECK_MIANZHIHUNLIAO : FloatParamIndex::RIGHT_IS_CHECK_MIANZHIHUNLIAO))))//相机3
        {
            auto t1 = chrono::steady_clock::now();
            vector<Mat> vImages;
            vImages.push_back(roiImage);
            vector<int> vResults;
            vector<string> vResultLabel;
            
            if(!m_tensortRtInfer_emb->getEmbeddingResult(vImages, vResults, vResultLabel))
            {
                return false;
            }
            string result = vResultLabel[0];
            if(m_stParamsB.fParams.at("IS_DEBUG")){cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "] Cap" << m_nCaptureTimes << " " << vResults[0] <<": "<< result << ": " << m_stParamsA.sProductName << endl;}
            if(result!=m_stParamsA.sProductName)
            {
                rectangle(processedImage, roiRect, DRAW_NG_COLOR, 5);
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " mianzhihunliao detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                return false;
            }     
        }
    }
    return true;
}

bool XJAlgorithm::detectTianGaiErDuo(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    //通过检测有无耳朵可检测无保护膜
    if(m_stParamsB.strParams.at("IPU") == "TIAN1")
    {   
        if((isSurfaceCamera("WAICHANG", 0) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_TIANGAIERDUO))) || 
        (isSurfaceCamera("WAICHANG", 1) && nCaptureTimes == (int)CaptureImageTimes::THIRD_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_TIANGAIERDUO))))//相机1相机2
        {
            auto t1 = chrono::steady_clock::now();
            Rect erDuoRoi;
            bool bIsOK = true;
            Rect globalRC(0, 0, roiImage.cols, roiImage.rows);
            erDuoRoi.x = int(roiRect.width * m_stParamsB.fParams.at("ERDUO_ROI_OFFSET_X_SCALE"));
            erDuoRoi.y = int(roiRect.height * m_stParamsB.fParams.at("ERDUO_ROI_OFFSET_Y_SCALE"));
            erDuoRoi.width = int(roiRect.width * m_stParamsB.fParams.at("ERDUO_ROI_OFFSET_W_SCALE"));
            erDuoRoi.height = int(roiRect.height * m_stParamsB.fParams.at("ERDUO_ROI_OFFSET_H_SCALE"));
            erDuoRoi &= globalRC;
            if(erDuoRoi.height<=0||erDuoRoi.width<=0)
            {
                return false;
            }
            Mat erDuoImage = roiImage(erDuoRoi);
            vector<Mat> channels;
            split(erDuoImage, channels);
            Mat bImage, rImage, reflectLightImage;
            if(m_stParamsB.fParams.at("TIANGAI_ERDUO_IS_USE_DIFF"))
            {
                bImage = channels[(int)m_stParamsB.fParams.at("TIANGAI_ERDUO_FIRST_CHANNEL")];
                rImage = channels[(int)m_stParamsB.fParams.at("TIANGAI_ERDUO_SECOND_CHANNEL")];
                inRange(bImage, vector<int>({245}), vector<int>({255}), reflectLightImage);
                subtract(bImage, rImage, bImage);
                inRange(bImage, vector<int>({(int)m_stParamsB.fParams.at("TIANGAI_ERDUO_DIFF")}), vector<int>({255}), bImage);
            }
            else
            {
                bImage = channels[(int)m_stParamsB.fParams.at("TIANGAI_ERDUO_FIRST_CHANNEL")];
                inRange(bImage, vector<int>({245}), vector<int>({255}), reflectLightImage);
                inRange(bImage, vector<int>({(int)m_stParamsB.fParams.at("TIANGAI_ERDUO_GRAY_THRESHOLD")}), vector<int>({255}), bImage);
                bImage = ~bImage;
            }
            
            int reflectLightArea = countNonZero(reflectLightImage);
            int erDuoArea = countNonZero(bImage);
            float areaThreshold, reflectLightAreaThreshold;
            if(isSurfaceCamera("WAICHANG", 0))
            {
                areaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_TIANGAI_ERDUO_AREA_THRESHOLD);
                reflectLightAreaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_TIANGAI_ERDUO_REFLECT_LIGHT_AREA_THRESHOLD);
            }
            else if(isSurfaceCamera("WAICHANG", 1))
            {
                areaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_TIANGAI_ERDUO_AREA_THRESHOLD);
                reflectLightAreaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_TIANGAI_ERDUO_REFLECT_LIGHT_AREA_THRESHOLD);

            }
            if(erDuoArea<areaThreshold && reflectLightArea<reflectLightAreaThreshold)
            {
                erDuoRoi.x = erDuoRoi.x + roiRect.x;
                erDuoRoi.y = erDuoRoi.y + roiRect.y;
                rectangle(processedImage, erDuoRoi, DRAW_NG_COLOR, 5);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "14", to_string(erDuoRoi.x), to_string(erDuoRoi.y), to_string(erDuoRoi.width), to_string(erDuoRoi.height), to_string(erDuoRoi.width*erDuoRoi.height)};
                m_defectInformations.push_back(defectInfor);
                
                auto t2 = chrono::steady_clock::now();
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " erduo piexl area: " << erDuoArea << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " baohumoerduo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                    imwrite("./test/erduo-" + to_string(m_stParamsA.boardId) + ".png", bImage);
                }
                bIsOK = false;
            }
            else
            {
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    erDuoRoi.x = erDuoRoi.x + roiRect.x;
                    erDuoRoi.y = erDuoRoi.y + roiRect.y;
                    rectangle(processedImage, erDuoRoi, DRAW_OK_COLOR, 5);
                
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " erduo piexl area: " << erDuoArea << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " baohumoerduo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                    imwrite("./test/erduo-" + to_string(m_stParamsA.boardId) + ".png", bImage);
                }
            }
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(0) << erDuoArea;
                text1 = ss.str();
                string text = "耳朵面积：" + text1;
                ss.clear();
                ss.str("");
                ss << setprecision(0) << reflectLightArea;
                text = text + "\t反光面积：" + ss.str();
                ft2->putText(processedImage, text, Point(erDuoRoi.x, erDuoRoi.y+80), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);  
            }
            return bIsOK;
        }
    }
    return true;
}

bool XJAlgorithm::detectPingKaYiChang(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN1")
    {   
        if(isSurfaceCamera("NEITUO") && nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::IS_CHECK_PINGKAYICHANG)))//相机5
        {
            auto t1 = chrono::steady_clock::now();
            Rect kongRoi, pingMianRoi;
            bool bIsOK = true;
            Rect globalRC(0, 0, roiImage.cols, roiImage.rows);
            kongRoi.x = int(roiRect.width * m_stParamsB.fParams.at("KONG_ROI_OFFSET_X_SCALE"));
            kongRoi.y = int(roiRect.height * m_stParamsB.fParams.at("KONG_ROI_OFFSET_Y_SCALE"));
            kongRoi.width = int(roiRect.width * m_stParamsB.fParams.at("KONG_ROI_OFFSET_W_SCALE"));
            kongRoi.height = int(roiRect.height * m_stParamsB.fParams.at("KONG_ROI_OFFSET_H_SCALE"));
            pingMianRoi.x = int(roiRect.width * m_stParamsB.fParams.at("PINGMIAN_ROI_OFFSET_X_SCALE"));
            pingMianRoi.y = int(roiRect.height * m_stParamsB.fParams.at("PINGMIAN_ROI_OFFSET_Y_SCALE"));
            pingMianRoi.width = int(roiRect.width * m_stParamsB.fParams.at("PINGMIAN_ROI_OFFSET_W_SCALE"));
            pingMianRoi.height = int(roiRect.height * m_stParamsB.fParams.at("PINGMIAN_ROI_OFFSET_H_SCALE"));
            kongRoi &= globalRC;
            pingMianRoi &= globalRC;
            if(kongRoi.height<=0||kongRoi.width<=0||pingMianRoi.height<=0||pingMianRoi.width<=0)
            {
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " invail ROI!";
                return false;
            }
            Mat kongImage = roiImage(kongRoi);
            Mat pingMianImage = roiImage(pingMianRoi);
            vector<Mat> kongChannels, pingMianChannels;
            split(kongImage, kongChannels);
            split(pingMianImage, pingMianChannels);
            Mat rKongImage = kongChannels[2];
            Mat rPingMianImage = pingMianChannels[2];
            float kongMeanGray = mean(rKongImage)[0];
            float pingMianMeanGray = mean(rPingMianImage)[0];
            float kongGrayThresh = m_stParamsA.fParams.at((int)FloatParamIndex::KONG_GRAY_THRESHOLD);
            float pingMianGrayThresh = m_stParamsA.fParams.at((int)FloatParamIndex::PINGMIAN_GRAY_THRESHOLD);
            if(kongMeanGray<kongGrayThresh || pingMianMeanGray<pingMianGrayThresh)
            {
                kongRoi.x = kongRoi.x + roiRect.x;
                kongRoi.y = kongRoi.y + roiRect.y;
                pingMianRoi.x = pingMianRoi.x + roiRect.x;
                pingMianRoi.y = pingMianRoi.y + roiRect.y;
                if(kongMeanGray<kongGrayThresh)
                {
                    rectangle(processedImage, kongRoi, DRAW_NG_COLOR, 5);
                    vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "8", to_string(kongRoi.x), to_string(kongRoi.y), to_string(kongRoi.width), to_string(kongRoi.height), to_string(kongRoi.width*kongRoi.height)};
                    m_defectInformations.push_back(defectInfor);
                }
                else
                {
                    if(m_stParamsB.fParams.at("IS_DEBUG"))
                    {
                        rectangle(processedImage, kongRoi, DRAW_OK_COLOR, 5);
                    }
                }
                if(pingMianMeanGray<pingMianGrayThresh)
                {
                    rectangle(processedImage, pingMianRoi, DRAW_NG_COLOR, 5);
                    vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "8", to_string(pingMianRoi.x), to_string(pingMianRoi.y), to_string(pingMianRoi.width), to_string(pingMianRoi.height), to_string(pingMianRoi.width*pingMianRoi.height)};
                    m_defectInformations.push_back(defectInfor);
                }
                else
                {
                    if(m_stParamsB.fParams.at("IS_DEBUG"))
                    {
                        rectangle(processedImage, pingMianRoi, DRAW_OK_COLOR, 5);
                    }
                }
                auto t2 = chrono::steady_clock::now();
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " kong mean gray: " << kongMeanGray << " pingmian mean gray: " << pingMianMeanGray << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " pingkayichang detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " kong mean gray: " << kongMeanGray << " < thr:" << kongGrayThresh
                         << "or pingmian mean gray: " << pingMianMeanGray << " < thr:" << pingMianGrayThresh;
                bIsOK = false;
            }
            else
            {
                kongRoi.x = kongRoi.x + roiRect.x;
                kongRoi.y = kongRoi.y + roiRect.y;
                pingMianRoi.x = pingMianRoi.x + roiRect.x;
                pingMianRoi.y = pingMianRoi.y + roiRect.y;
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    rectangle(processedImage, kongRoi, DRAW_OK_COLOR, 5);
                    rectangle(processedImage, pingMianRoi, DRAW_OK_COLOR, 5);
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " kong mean gray: " << kongMeanGray << " pingmian mean gray: " << pingMianMeanGray << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " pingkayichang detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
            }
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(0) << kongMeanGray;
                text1 = ss.str();
                string text = "孔位置的平均灰度：" + text1;
                ft2->putText(processedImage, text, Point(kongRoi.x, kongRoi.y), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true); 
                ss.clear();
                ss.str(""); 
                ss << setprecision(0) << pingMianMeanGray;
                text1 = ss.str();
                text = "平面位置的平均灰度：" + text1;
                ft2->putText(processedImage, text, Point(pingMianRoi.x, pingMianRoi.y), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true); 
            }
            return bIsOK;  
        }
    }
    return true;
}

bool XJAlgorithm::detectWuTiaoXingMa(const cv::Mat &roiImage, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") == "TIAN1")
    {
        if(isSurfaceCamera("WAICHANG", 0) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::IS_CHECK_WUTIAOXINGMA)))//相机1
        {
            auto t1 = chrono::steady_clock::now();
            Rect tiaoXingMaRoi;
            bool bIsOK = true;
            Rect globalRC(0, 0, roiImage.cols, roiImage.rows);
            tiaoXingMaRoi.x = int(m_stParamsB.fParams.at("TIAOXINGMA_ROI_OFFSET_X_SCALE"));
            tiaoXingMaRoi.y = int(m_stParamsB.fParams.at("TIAOXINGMA_ROI_OFFSET_Y_SCALE"));
            tiaoXingMaRoi.width = int(m_stParamsB.fParams.at("TIAOXINGMA_ROI_OFFSET_W_SCALE"));
            tiaoXingMaRoi.height = int(m_stParamsB.fParams.at("TIAOXINGMA_ROI_OFFSET_H_SCALE"));
            tiaoXingMaRoi &= globalRC;
            if(tiaoXingMaRoi.height<=0||tiaoXingMaRoi.width<=0)
            {
                return false;
            }
            int offsetRX = int(m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_X"));
            int kSize = int(m_stParamsB.fParams.at("TIAOXINGMA_BOX_KERNEL_SIZE"));
            Mat tiaoXingMaImage = roiImage(tiaoXingMaRoi);
            vector<Mat> channels;
            split(tiaoXingMaImage, channels);
            Mat rImage = channels[2];
            inRange(rImage, vector<int>({0}), vector<int>({(int)m_stParamsB.fParams.at("TIAOXINGMA_GRAY_THRESHOLD")}), rImage);
            Mat kernel = getStructuringElement(0, Size(kSize, 1));
            Mat binaryImage;
            morphologyEx(rImage, binaryImage, MORPH_CLOSE, kernel);

            vector<vector<Point>> contours;
            findContours(binaryImage, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            
            //step3: get max contour
            int maxIdx = 0;
            float maxArea = 0;
            getMaxContour(contours, maxIdx, maxArea);
            Rect tiaoXingMaBox = maxIdx==-1?Rect(0,0,0,0):boundingRect(contours[maxIdx]);

            tiaoXingMaRoi.x = tiaoXingMaRoi.x + roiRect.x;
            tiaoXingMaRoi.y = tiaoXingMaRoi.y + roiRect.y;
            tiaoXingMaBox.x = tiaoXingMaRoi.x + tiaoXingMaBox.x - m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_X_SCALE");
            tiaoXingMaBox.y = tiaoXingMaRoi.y + tiaoXingMaBox.y - m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_Y_SCALE");
            tiaoXingMaBox.width = tiaoXingMaBox.width + m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_X_SCALE");
            tiaoXingMaBox.height = tiaoXingMaBox.height + m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_H_SCALE");
            tiaoXingMaBox &= roiRect;
            if(tiaoXingMaBox.width<=0||tiaoXingMaBox.height<=0)
            {return false;}
            int tiaoXingMaArea = countNonZero(rImage);
            if(countNonZero(rImage)<m_stParamsA.fParams.at((int)FloatParamIndex::TIAOXINGMA_AREA_THRESHOLD) || 
            tiaoXingMaBox.x < tiaoXingMaRoi.x || tiaoXingMaBox.y < tiaoXingMaRoi.y ||
            tiaoXingMaBox.x > tiaoXingMaRoi.x+offsetRX || tiaoXingMaBox.br().y > tiaoXingMaRoi.br().y)
            {
                rectangle(processedImage, tiaoXingMaRoi, DRAW_NG_COLOR, 5);
                if(tiaoXingMaBox.width != m_stParamsB.fParams.at("TIAOXINGMA_BOX_OFFSET_X_SCALE"))
                {
                    rectangle(processedImage, tiaoXingMaBox, Scalar(255, 0, 0), 5);
                }
                auto t2 = chrono::steady_clock::now();
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    imwrite("./test/tiaoxingma-" + to_string(m_stParamsA.boardId) + ".png", rImage);
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiaoxingma piexl area: " << tiaoXingMaArea << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " wutiaoxingma detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiaoxingmabox rect(whxy): " << tiaoXingMaBox << " tiaoxingmaroi rect:" << tiaoXingMaRoi << endl;
                    imwrite("./test/NGtiaoxingma-" + to_string(m_stParamsA.boardId) + ".png", rImage);
                    imwrite("./test/NGtiaoxingmapianyi-" + to_string(m_stParamsA.boardId) + ".png", binaryImage);
                }
                bIsOK = false;
            }
            else
            {
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    rectangle(processedImage, tiaoXingMaRoi, DRAW_OK_COLOR, 5);
                    rectangle(processedImage, tiaoXingMaBox, Scalar(255, 0, 0), 5);
                
                    auto t2 = chrono::steady_clock::now();
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiaoxingma piexl area: " << tiaoXingMaArea << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " wutiaoxingma detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                         << " seconds" << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " tiaoxingmabox rect(whxy): " << tiaoXingMaBox << " tiaoxingmaroi rect:" << tiaoXingMaRoi << endl;
                    imwrite("./test/OKtiaoxingma-" + to_string(m_stParamsA.boardId) + ".png", rImage);
                    imwrite("./test/OKtiaoxingmapianyi-" + to_string(m_stParamsA.boardId) + ".png", binaryImage);
                }
            }
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(0) << tiaoXingMaArea;
                text1 = ss.str();
                string text = "条形码面积：" + text1;
                ft2->putText(processedImage, text, Point(tiaoXingMaRoi.x, tiaoXingMaRoi.y), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);  
            }
            return bIsOK;  
        }
    }
    return true;
}

bool XJAlgorithm::detectDiGaiErDuo(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    //通过检测有无耳朵可检测无保护膜
    if(m_stParamsB.strParams.at("IPU") == "DI1")
    {   
        auto t1 = chrono::steady_clock::now();
        Rect erDuoRoi1, erDuoRoi2;
        bool bIsOK = true;
        Rect globalRC(0, 0, image.cols, image.rows);
        if((isSurfaceCamera("WAICHANG", 0) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_DIGAIERDUO))) || 
        (isSurfaceCamera("WAICHANG", 1) && nCaptureTimes == (int)CaptureImageTimes::THIRD_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_DIGAIERDUO))))//相机1相机2
        {
            erDuoRoi1.x = int(m_stParamsB.fParams.at("ERDUO1_ROI_OFFSET_X_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes))) + roiRect.x;
            erDuoRoi2.x = int(m_stParamsB.fParams.at("ERDUO2_ROI_OFFSET_X_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)))+ roiRect.x;
            
        }
        else if((isSurfaceCamera("WAICHANG", 0) && nCaptureTimes == (int)CaptureImageTimes::THIRD_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_DIGAIERDUO))) ||
        (isSurfaceCamera("WAICHANG", 1) && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_DIGAIERDUO))))
        {
            erDuoRoi1.x = roiRect.width - int(m_stParamsB.fParams.at("ERDUO1_ROI_OFFSET_X_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes))) + roiRect.x;
            erDuoRoi2.x = roiRect.width - int(m_stParamsB.fParams.at("ERDUO2_ROI_OFFSET_X_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)))+ roiRect.x;
        }
        else
        {
            return true;
        }

        erDuoRoi1.y = int(m_stParamsB.fParams.at("ERDUO1_ROI_OFFSET_Y_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)))+ roiRect.y;
        erDuoRoi1.width = int(m_stParamsB.fParams.at("ERDUO1_ROI_OFFSET_W_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)));
        erDuoRoi1.height = image.rows-erDuoRoi1.y;
        erDuoRoi2.y = int(m_stParamsB.fParams.at("ERDUO2_ROI_OFFSET_Y_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)))+ roiRect.y;
        erDuoRoi2.width = int(m_stParamsB.fParams.at("ERDUO2_ROI_OFFSET_W_SCALE_CAM"+to_string(m_stParamsA.boardId+1)+"_PIC"+to_string(nCaptureTimes)));
        erDuoRoi2.height = image.rows-erDuoRoi2.y;

        erDuoRoi1 &= globalRC;
        erDuoRoi2 &= globalRC;
        if(erDuoRoi1.height<=0||erDuoRoi1.width<=0||erDuoRoi2.height<=0||erDuoRoi2.width<=0)
        {
            return false;
        }
        Mat erDuoImage1 = image(erDuoRoi1);
        Mat erDuoImage2 = image(erDuoRoi2);

        vector<Mat> channels1, channels2;
        split(erDuoImage1, channels1);
        split(erDuoImage2, channels2);
        Mat bImage1, rImage1, bImage2, rImage2;
        Mat reflectLight1, reflectLight2; 
        if(m_stParamsB.fParams.at("DIGAI_ERDUO_IS_USE_DIFF"))
        {
            bImage1 = channels1[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_FIRST_CHANNEL")];
            rImage1 = channels1[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_SECOND_CHANNEL")];
            bImage2 = channels2[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_FIRST_CHANNEL")];
            rImage2 = channels2[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_SECOND_CHANNEL")];
            inRange(bImage1, vector<int>({245}), vector<int>({255}), reflectLight1);
            inRange(bImage2, vector<int>({245}), vector<int>({255}), reflectLight2);
            subtract(bImage1, rImage1, bImage1);
            subtract(bImage2, rImage2, bImage2);
            inRange(bImage1, vector<int>({(int)m_stParamsB.fParams.at("DIGAI_ERDUO_DIFF")}), vector<int>({255}), bImage1);
            inRange(bImage2, vector<int>({(int)m_stParamsB.fParams.at("DIGAI_ERDUO_DIFF")}), vector<int>({255}), bImage2);
        }
        else
        {
            bImage1 = channels1[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_FIRST_CHANNEL")];
            bImage2 = channels2[(int)m_stParamsB.fParams.at("DIGAI_ERDUO_FIRST_CHANNEL")];
            inRange(bImage1, vector<int>({245}), vector<int>({255}), reflectLight1);
            inRange(bImage2, vector<int>({245}), vector<int>({255}), reflectLight2);
            inRange(bImage1, vector<int>({(int)m_stParamsB.fParams.at("DIGAI_ERDUO_GRAY_THRESHOLD")}), vector<int>({255}), bImage1);
            inRange(bImage2, vector<int>({(int)m_stParamsB.fParams.at("DIGAI_ERDUO_GRAY_THRESHOLD")}), vector<int>({255}), bImage2);
            bImage1 = ~bImage1;
            bImage2 = ~bImage2;
        }
        
        int erDuoArea1 = countNonZero(bImage1);
        int erDuoArea2 = countNonZero(bImage2);
        int reflectLightArea1 = countNonZero(reflectLight1);
        int reflectLightArea2 = countNonZero(reflectLight2);
        float areaThreshold;
        float reflectLightAreaThreshold = m_stParamsB.fParams.at("DIGAI_ERDUO_REFLECT_LIGHT_AREA_THRESHOLD");

        if(isSurfaceCamera("WAICHANG", 0))
        {
            areaThreshold=m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_DIGAI_ERDUO_AREA_THRESHOLD);
            reflectLightAreaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_DIGAI_ERDUO_REFLECT_LIGHT_AREA_THRESHOLD);
        }
        else if(isSurfaceCamera("WAICHANG", 1))
        {
            areaThreshold=m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_DIGAI_ERDUO_AREA_THRESHOLD);
            reflectLightAreaThreshold = m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_DIGAI_ERDUO_REFLECT_LIGHT_AREA_THRESHOLD);
        
        }

        if((erDuoArea1<areaThreshold && reflectLightArea1<reflectLightAreaThreshold) && (erDuoArea2<areaThreshold && reflectLightArea2<reflectLightAreaThreshold))
        {
            if(erDuoArea1<areaThreshold && reflectLightArea1<reflectLightAreaThreshold)
            {
                rectangle(processedImage, erDuoRoi1, DRAW_NG_COLOR, 5);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(erDuoRoi1.x), to_string(erDuoRoi1.y), to_string(erDuoRoi1.width), to_string(erDuoRoi1.height), to_string(erDuoRoi1.width*erDuoRoi1.height)};
                m_defectInformations.push_back(defectInfor);
            }
            else
            {
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    rectangle(processedImage, erDuoRoi1, DRAW_OK_COLOR, 5);
                }
            }
            if(erDuoArea2<areaThreshold && reflectLightArea2<reflectLightAreaThreshold)
            {
                rectangle(processedImage, erDuoRoi2, DRAW_NG_COLOR, 5);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(erDuoRoi2.x), to_string(erDuoRoi2.y), to_string(erDuoRoi2.width), to_string(erDuoRoi2.height), to_string(erDuoRoi2.width*erDuoRoi2.height)};
                m_defectInformations.push_back(defectInfor);
            }
            else
            {
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    rectangle(processedImage, erDuoRoi2, DRAW_OK_COLOR, 5);
                }
            }
            auto t2 = chrono::steady_clock::now();
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                     << " erduo1 piexl area: " << erDuoArea1 << " erduo2 piexl area: " << erDuoArea2 << endl;
                cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                     << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                     << " baohumoerduo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                     << " seconds" << endl;
                imwrite("./test/NGerduo1-B" + to_string(m_stParamsA.boardId) + "-pic" + to_string(nCaptureTimes) + ".png", bImage1);
                imwrite("./test/NGerduo2-B" + to_string(m_stParamsA.boardId) + "-pic" + to_string(nCaptureTimes) + ".png", bImage2);
            }
            bIsOK = false;
        } 
        if(m_stParamsB.fParams.at("IS_DEBUG") && bIsOK)
        {
            auto t2 = chrono::steady_clock::now();
            rectangle(processedImage, erDuoRoi1, DRAW_OK_COLOR, 5);
            rectangle(processedImage, erDuoRoi2, DRAW_OK_COLOR, 5);
            cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                 << " erduo1 piexl area: " << erDuoArea1 << " erduo2 piexl area: " << erDuoArea2 << endl;
            cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                 << " baohumoerduo detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
                 << " seconds" << endl;
            imwrite("./test/OKerduo1-B" + to_string(m_stParamsA.boardId) + "-pic" + to_string(nCaptureTimes) + ".png", bImage1);
            imwrite("./test/OKerduo2-B" + to_string(m_stParamsA.boardId) + "-pic" + to_string(nCaptureTimes) + ".png", bImage2);
        }
        if(m_stParamsB.fParams.at("IS_DEBUG"))
        {
            stringstream ss;
            string text1;
            ss.setf(ios::fixed);
            ss << setprecision(0) << erDuoArea1;
            text1 = ss.str();
            string text = "耳朵面积：" + text1 + "\t";
            ss.clear();
            ss.str("");
            ss << setprecision(0) << erDuoArea2;
            text = text + ss.str();
            ss.clear();
            ss.str("");
            ss << setprecision(0) << reflectLightArea1;
            text = text + "\t反光面积：" + ss.str() + "\t";
            ss.clear();
            ss.str("");
            ss << setprecision(0) << reflectLightArea2;
            text = text + ss.str();
            ft2->putText(processedImage, text, Point(erDuoRoi1.x, erDuoRoi1.y), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);  
        }
        return bIsOK; 
    }
    return true;
}

bool XJAlgorithm::detectDiGaiNeiChangHeight(const cv::Mat &image, const cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    const bool bIsNeiChang0 = isSurfaceCamera("NEICHANG", 0);
    const bool bIsNeiChang1 = isSurfaceCamera("NEICHANG", 1);   
    if(bIsNeiChang0 || bIsNeiChang1)
    {
        const int iNeiChangIdx = (bIsNeiChang0 ? 0 : 1);
        //通过检测内长高度判断内托是否放到位
        if((bIsNeiChang0 && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_IS_CHECK_DIGAINEICHANGHEIGHT))) ||
        (bIsNeiChang1 && bool(m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_IS_CHECK_DIGAINEICHANGHEIGHT))))
        {   
            auto t1 = chrono::steady_clock::now();
            bool bIsOK = true;
            Rect globalRC(0, 0, image.cols, image.rows);
            int roiHeight=roiRect.height/2, roiWidth=m_stParamsB.fParams.at("NEICHANGHEIGHT_BOX_WIDTH");
            int heightThresh1 = m_stParamsB.fParams.at("HEIGHT_ROI_UP_THRESHOLD");
            int heightThresh2 = m_stParamsB.fParams.at("HEIGHT_ROI_DOWN_THRESHOLD");
            Rect heightRoi1, heightRoi2;
            if((bIsNeiChang0 && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) || 
            (bIsNeiChang1 && nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES))//相机1相机2
            {                
                heightRoi1.x = int(m_stParamsB.fParams.at("HEIGHT_ROI_OFFSET_X_SCALE_CAM"+to_string(iNeiChangIdx+1)+"_PIC"+to_string(nCaptureTimes))) + roiRect.x;
                
            }
            else if((bIsNeiChang0 && nCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES) ||
            (bIsNeiChang1 && nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES))
            {
                heightRoi1.x = roiRect.width - int(m_stParamsB.fParams.at("HEIGHT_ROI_OFFSET_X_SCALE_CAM"+to_string(iNeiChangIdx+1)+"_PIC"+to_string(nCaptureTimes))) + roiRect.x;
            }
            else
            {
                return true;
            }
            heightRoi1.y = roiRect.y;
            heightRoi1.width = roiWidth;
            heightRoi1.height = roiHeight;
            heightRoi2 = heightRoi1;
            heightRoi2.y = roiRect.y + m_stParamsB.fParams.at("NEICHANGHEIGHT_BOX_OFFSET_Y");
            heightRoi2.height = roiRect.height - m_stParamsB.fParams.at("NEICHANGHEIGHT_BOX_OFFSET_Y");
            heightRoi1 &= globalRC;
            heightRoi2 &= globalRC;
            if(heightRoi1.height<=0||heightRoi1.width<=0||heightRoi2.height<=0||heightRoi2.width<=0)
            {
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " invail ROI!";
                return false;
            }
            Mat roiImage1 = image(heightRoi1);
            Mat roiImage2 = image(heightRoi2);

            int y1, y2;
            Mat grayImage1, grayImage2;
            toGrayImage(roiImage1, grayImage1, false);
            toGrayImage(roiImage2, grayImage2, false);
            findVerticalEdge(grayImage1, y1, heightThresh1, false, true);
            findVerticalEdge(grayImage2, y2, heightThresh2, false, true);
            y1 += heightRoi1.y;
            y2 += heightRoi2.y;
            int neiChangHeight = y2-y1;
            float minHeight=0, maxHeight=0;
            if(bIsNeiChang0)
            {
                minHeight = m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_HEIGHT_ROI_MIN_THRESHOLD);
                maxHeight = m_stParamsA.fParams.at((int)FloatParamIndex::CAM0_HEIGHT_ROI_MAX_THRESHOLD);
            }
            else if(bIsNeiChang1)
            {
                minHeight = m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_HEIGHT_ROI_MIN_THRESHOLD);
                maxHeight = m_stParamsA.fParams.at((int)FloatParamIndex::CAM1_HEIGHT_ROI_MAX_THRESHOLD);
            }
            if(neiChangHeight < minHeight || neiChangHeight > maxHeight)
            {
                line(processedImage, Point(heightRoi1.x, y1), Point(heightRoi1.br().x, y1), Scalar(255, 0, 255), 3);
                line(processedImage, Point(heightRoi2.x, y2), Point(heightRoi2.br().x, y2), Scalar(255, 0, 255), 3);
                rectangle(processedImage, heightRoi1, DRAW_NG_COLOR, 5);
                rectangle(processedImage, heightRoi2, DRAW_NG_COLOR, 5);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(heightRoi1.x), to_string(heightRoi1.y), to_string(heightRoi1.width), to_string(heightRoi2.br().y-heightRoi1.y), to_string(heightRoi1.width*(heightRoi2.br().y-heightRoi1.y))};
                m_defectInformations.push_back(defectInfor);
                auto t2 = chrono::steady_clock::now();
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                         << " neichangheight piexl: " << neiChangHeight << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                         << " heichangheight detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
                LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " neichang height:" << neiChangHeight << " not in range[" << minHeight << ", " << maxHeight
                         << "]!";
                bIsOK = false;
            }
            else
            {
                auto t2 = chrono::steady_clock::now();
                if(m_stParamsB.fParams.at("IS_DEBUG"))
                {
                    line(processedImage, Point(heightRoi1.x, y1), Point(heightRoi1.br().x, y1), Scalar(255, 0, 255), 3);
                    line(processedImage, Point(heightRoi2.x, y2), Point(heightRoi2.br().x, y2), Scalar(255, 0, 255), 3);
                    rectangle(processedImage, heightRoi1, DRAW_OK_COLOR, 5);
                    rectangle(processedImage, heightRoi2, DRAW_OK_COLOR, 5);
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                         << " neichangheight piexl: " << neiChangHeight << endl;
                    cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (nCaptureTimes > 0 ? " Cap" + std::to_string(nCaptureTimes) : std::string())
                         << " heichangheight detect time cost: "
                         << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count() << " seconds" << endl;
                }
            }
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(0) << neiChangHeight;
                text1 = ss.str();
                string text = "嵌入深度：" + text1;
                ft2->putText(processedImage, text, Point(heightRoi1.x+100, heightRoi1.y+50), 50, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);  
            }
            return bIsOK; 
        }
    }
    return true;
}

bool XJAlgorithm::checkBoundary(const cv::Mat &image, cv::Rect &roiRect, cv::Mat &processedImage, const int nCaptureTimes)
{
    if(!m_stParamsB.vecFParams.at("CAM_CHECK_BOUNDARY_FLAG")[m_stParamsA.logicId])
    {
        return true;
    }
    Rect globalRC(0, 0, image.cols, image.rows);
    int width = m_stParamsB.vecFParams.at("CAM_BOUNDARY_ROI_WIDTH")[m_stParamsA.logicId];
    int height = m_stParamsB.vecFParams.at("CAM_BOUNDARY_ROI_HEIGHT")[m_stParamsA.logicId];
    int leftGray = m_stParamsB.vecFParams.at("CAM_LEFT_BOUNDARY_BINARY_THRESHOLD")[m_stParamsA.logicId];
    int rightGray = m_stParamsB.vecFParams.at("CAM_RIGHT_BOUNDARY_BINARY_THRESHOLD")[m_stParamsA.logicId];
    int topGray = m_stParamsB.vecFParams.at("CAM_TOP_BOUNDARY_BINARY_THRESHOLD")[m_stParamsA.logicId];
    int botGray = m_stParamsB.vecFParams.at("CAM_BOT_BOUNDARY_BINARY_THRESHOLD")[m_stParamsA.logicId];
    //取4个角的roi区域
    Rect angleTLRoiRC(roiRect.x, roiRect.y, width, height); //左上角ROI
    Rect angleTRRoiRC(roiRect.br().x-width, roiRect.y, width, height);  //右上角ROI
    Rect angleBLRoiRC(roiRect.x, roiRect.br().y-height, width, height); //左下角ROI
    Rect angleBRRoiRC(roiRect.br().x-width, roiRect.br().y-height, width, height);  //右下角ROI
    angleTLRoiRC &= globalRC;
    angleTRRoiRC &= globalRC;
    angleBLRoiRC &= globalRC;
    angleBRRoiRC &= globalRC;
    if(angleTLRoiRC.height<=0||angleTLRoiRC.width<=0||angleTRRoiRC.height<=0||angleTRRoiRC.width<=0||angleBLRoiRC.height<=0||angleBLRoiRC.width<=0||angleBRRoiRC.height<=0||angleBRRoiRC.width<=0)
    {
        LogERROR << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                 << " invaid ROI!";
        return false;
    }
    int left1, right1, top1, bot1;
    int left2, right2, top2, bot2;
    Mat angleTLRoiImage = image(angleTLRoiRC);
    Mat angleTRRoiImage = image(angleTRRoiRC);
    Mat angleBLRoiImage = image(angleBLRoiRC);
    Mat angleBRRoiImage = image(angleBRRoiRC);
    //找左上角的上边界top1
    if(findVerticalEdge(angleTLRoiImage, top1, topGray, false, true))
    {
        top1 = angleTLRoiRC.y + top1;
    }
    //找右上角的上边界top2
    if(findVerticalEdge(angleTRRoiImage, top2, topGray, false, true))
    {
        top2 = angleTRRoiRC.y + top2;
    }
    if(m_stParamsB.strParams.at("IPU")=="DI2" || m_stParamsB.strParams.at("IPU")=="TIAN2")
    {
        if(m_stParamsA.boardId!=2)  //内长内短工位无需判断左下角和右下角的边界
        {
            angleTLRoiRC.y = top1!=-1?top1:angleTLRoiRC.y;
            angleTRRoiRC.y = top2!=-1?top2:angleTRRoiRC.y;
            angleBLRoiRC.y = angleTLRoiRC.y;
            angleBRRoiRC.y = angleTRRoiRC.y;
            angleTLRoiRC.height = 50;
            angleTRRoiRC.height = 50;
            angleBLRoiRC.height = 50;
            angleBRRoiRC.height = 50;
            angleTLRoiRC &= globalRC;
            angleTRRoiRC &= globalRC;
            angleBLRoiRC &= globalRC;
            angleBRRoiRC &= globalRC;
            angleTLRoiImage = image(angleTLRoiRC);
            angleTRRoiImage = image(angleTRRoiRC);
            angleBLRoiImage = image(angleBLRoiRC);
            angleBRRoiImage = image(angleBRRoiRC);
        }  
    }
    //找左上角的左边界left1
    if(findHorizontalEdge(angleTLRoiImage, left1, leftGray, false, true))
    {
        left1 = angleTLRoiRC.x + left1;
    }
    //找左下角的左边界left2
    if(findHorizontalEdge(angleBLRoiImage, left2, leftGray, false, true))
    {
        left2 = angleBLRoiRC.x + left2;
    }
    //找右上角的右边界right1
    if(findHorizontalEdge(angleTRRoiImage, right1, rightGray, true, true))
    {
        right1 = angleTRRoiRC.x + right1;
    }
    //找右上角的右边界right2
    if(findHorizontalEdge(angleBRRoiImage, right2, rightGray, true, true))
    {
        right2 = angleBRRoiRC.x + right2;
    }
    //找左下角的下边界bot1
    if(findVerticalEdge(angleBLRoiImage, bot1, botGray, true, true))
    {
        bot1 = angleBLRoiRC.y + bot1;
    }
    //找右下角的下边界bot2
    if(findVerticalEdge(angleBRRoiImage, bot2, botGray, true, true))
    {
        bot2 = angleBRRoiRC.y + bot2;
    }

    if(m_stParamsB.fParams.at("IS_DEBUG"))
    {
        left1=left1!=-1?left1:0;
        left2=left2!=-1?left2:0;
        right1=right1!=-1?right1:image.cols;
        right2=right2!=-1?right2:image.cols;
        top1=top1!=-1?top1:0;
        top2=top2!=-1?top2:0;
        bot1=bot1!=-1?bot1:image.rows;
        bot2=bot2!=-1?bot2:image.rows;
        rectangle(processedImage, angleTLRoiRC, DRAW_OK_COLOR, 5);
        rectangle(processedImage, angleTRRoiRC, DRAW_OK_COLOR, 5);
        rectangle(processedImage, angleBLRoiRC, DRAW_OK_COLOR, 5);
        rectangle(processedImage, angleBRRoiRC, DRAW_OK_COLOR, 5);
        line(processedImage, Point(left1, top1), Point(left2, bot1), Scalar(255, 0, 255), 3); //绘制左边界
        line(processedImage, Point(left1, top1), Point(right1, top2), Scalar(255, 0, 255), 3);  //绘制上边界
        line(processedImage, Point(right1, top2), Point(right2, bot2), Scalar(255, 0, 255), 3); //绘制右边界
        line(processedImage, Point(left2, bot1), Point(right2, bot2), Scalar(255, 0, 255), 3);  //绘制下边界
    }
    roiRect.x = left1;
    roiRect.y = top1>top2?top2:top1;
    roiRect.width = right1-left1;

    //JUDGMENT_CONDITION 0-3 分别代表上、下、左、右，根据配置文件的条件进行选择性判断
    if(m_stParamsB.vecFParams.at("CAM"+to_string(m_stParamsA.logicId)+"_PIC"+to_string(nCaptureTimes)+"_JUDGMENT_CONDITION")[0])
    {
        if(top1<=0 || top2<=0)
        {
            return false;
        }
    }
    if(m_stParamsB.vecFParams.at("CAM"+to_string(m_stParamsA.logicId)+"_PIC"+to_string(nCaptureTimes)+"_JUDGMENT_CONDITION")[1])
    {
        if(bot1<=0 || bot2<=0 || bot1==image.rows || bot2==image.rows)
        {
            return false;
        }
    }
    if(m_stParamsB.vecFParams.at("CAM"+to_string(m_stParamsA.logicId)+"_PIC"+to_string(nCaptureTimes)+"_JUDGMENT_CONDITION")[2])
    {
        if(left1<=0 || left2<=0)
        {
            return false;
        }
    }
    if(m_stParamsB.vecFParams.at("CAM"+to_string(m_stParamsA.logicId)+"_PIC"+to_string(nCaptureTimes)+"_JUDGMENT_CONDITION")[3])
    {
        if(right1<=0 || right2<=0 || right1==image.cols || right2==image.cols)
        {
            return false;
        }
    }
    return true;
}

bool XJAlgorithm::detectQR(const cv::Mat &image, std::string &resultQR)
{
    if (m_stParamsB.strParams.at("IPU") != "TIAN2" || m_stParamsA.boardId != m_stParamsB.fParams.at("CHECK_NEIDUANQR_BOARD") || m_stParamsB.fParams.at("IS_CHECK_QR") == 0)
    {
        return true;
    }

    const string checkMode = m_stParamsB.strParams.at("CHECK_QR_MODE");
    const string saveResultDir = m_stParamsB.strParams.at("SAVE_QR_RESULTS_PATH");
    // 创建读取器和设置解码提示
    ZXing::ReaderOptions options;
    if(checkMode == "QR")
    {
        options.setFormats(ZXing::BarcodeFormat::QRCode);
    }
    else if(checkMode == "DM")
    {
        options.setFormats(ZXing::BarcodeFormat::DataMatrix);
    }
    else
    {
        options.setFormats(ZXing::BarcodeFormat::MatrixCodes);
    }

    //定位二维码位置
    auto t1 = chrono::steady_clock::now();
    const double thresholdValue  = m_stParamsB.fParams.at("QR_BINARY_THRESHOLD");
    const int areaThreshold  = m_stParamsB.fParams.at("QR_AREA_THRESHOLD");
    int prebox_x = m_stParamsB.fParams.at("QR_PRE_BOX_X");
    int prebox_y = m_stParamsB.fParams.at("QR_PRE_BOX_Y");
    int prebox_width = m_stParamsB.fParams.at("QR_PRE_BOX_WIDTH");
    int prebox_height = m_stParamsB.fParams.at("QR_PRE_BOX_HEIGHT");
    Mat grayImage, binaryImage;
    Rect roiRect(prebox_x,prebox_y,prebox_width,prebox_height);
    Mat roiImage=image(roiRect);
    toGrayImage(roiImage);

    vector<Mat> vImage;
    vImage.push_back(roiImage);

    inRange(roiImage, {0}, {thresholdValue}, grayImage);
    Mat grayKernel = getStructuringElement(MORPH_RECT, cv::Size(15,15));
    morphologyEx(grayImage, binaryImage,MORPH_CLOSE,grayKernel);
    vector<vector<Point>> contours;
    findContours(binaryImage, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if(contours.size() == 0)
    {
        return false;
    }

    int maxIdx = 0;
    float maxArea = 0;
    getMaxContour(contours, maxIdx, maxArea);
    if(maxArea > areaThreshold)
    {
        Rect box = boundingRect(contours[maxIdx]); 
        box.x = box.x-10;
        box.y = box.y-10;
        box.width = box.width+20;
        box.height = box.height+20; 
        Rect globlrect(0, 0, roiImage.cols, roiImage.rows);
        box &= globlrect;
        Mat QRRoiImage = roiImage(box);
        //图像预处理，增强识别率
        Mat blur, gray, binary;
        
        vImage.push_back(QRRoiImage);
        medianBlur(QRRoiImage, blur, 3);
        equalizeHist(blur, gray);
        adaptiveThreshold(gray, binary, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY,21,2);
        vector<double> scales = {0.5,1.0,1.5,2.0};
        for (double scale:scales) 
        {
            cv::Mat scaled;
            cv::resize(gray, scaled, cv::Size(), scale, scale);
            vImage.push_back(scaled);
        }
        vImage.push_back(binary);
    }
    
    for(Mat img2:vImage)
    {
        //创建ZXing数据源
        ZXing::ImageView zimage(img2.data, img2.cols, img2.rows, ZXing::ImageFormat::Lum);
        
        try{
            //解码二维码
            
            ZXing::Result result = ZXing::ReadBarcode(zimage, options);
            //输出解码结果
            resultQR = result.text();
            if(resultQR != "")
                {break;}
        }
        catch(const exception& e)
        {
            continue;
        }
    }
    auto t2 = chrono::steady_clock::now();
    if(m_stParamsB.fParams.at("IS_DEBUG") && resultQR!="")
    {
        cout << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
             << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
             << " QR detect time cost: " << chrono::duration_cast<chrono::duration<double>>(t2 - t1).count()
             << ",result:" << resultQR << endl;
    }
    // 写入结果到txt文件进行存储
    if(resultQR!="")
    {
        writeTXT(saveResultDir, resultQR);
    }

    return true;
}

/**
 * @brief 安全的时间转换函数
 * 即使当前函数是单线程运行，程序的其他部分可能也在使用时间函数。
 * 使用 localtime_s/r 可以避免破坏其他线程的时间数据。
 */
std::tm XJAlgorithm::safeLocalTime(std::time_t time) {
    std::tm result;
#ifdef _WIN32
    localtime_s(&result, &time);
#else
    localtime_r(&time, &result);
#endif
    return result;
}

void XJAlgorithm::writeTXT(const std::string& basePath, const std::string& content) 
{
    // 1. 获取当前时间
    std::time_t now = std::time(nullptr);
    std::tm local_tm = safeLocalTime(now);

    // 2. 格式化日期字符串
    std::stringstream dateSS;
    dateSS << std::put_time(&local_tm, "%Y-%m-%d");
    std::string dateStr = dateSS.str();

    // 3. 格式化时间字符串
    std::stringstream timeSS;
    timeSS << std::put_time(&local_tm, "%Y-%m-%d %H:%M:%S");
    std::string timeStr = timeSS.str();

    // 4. 构建路径
    char sep = '/';
    std::string dirPath = basePath;
    if (!dirPath.empty() && dirPath.back() != '/' && dirPath.back() != '\\') 
    {
        dirPath += sep;
    }
    dirPath += dateStr;
    
    std::string filePath = dirPath + sep + "results.txt";

    // 5. 创建文件夹
    if (ACCESS(dirPath.c_str(), 0) != 0) 
    {
        if (MKDIR(dirPath.c_str()) != 0) 
        {
            std::cerr << "Algo 错误：无法创建目录 " << dirPath << std::endl;
            return;
        }
    }

    // 6. 写入文件
    std::ofstream outFile(filePath, std::ios::app);
    
    if (outFile.is_open()) 
    {
        outFile << timeStr << "\t" << content << std::endl;
        outFile.close();
    } 
    else 
    {
        std::cerr << "Algo 错误：无法打开文件 " << filePath << std::endl;
    }
}

EdgeType getEdgeTypeFromInt(int value)
{
    switch (value)
    {
    case 0:
        return EDGE_RISING;
    case 1:
        return EDGE_FALLING;
    default:
        return EDGE_BOTH;
    }
    return EDGE_BOTH;
}

bool XJAlgorithm::detectPingkaGap(const Mat& image, const Rect &roiRC, Mat &processedImage, const int nCaptureTimes)
{
    if(m_stParamsB.strParams.at("IPU") != "TIAN1")
    {
        return true;
    }

    if(isSurfaceCamera("NEITUO") && bool(m_stParamsA.fParams.at((int)FloatParamIndex::IS_CHECK_PINGKA_GAP)))
    {
        const int gapTopThresh = m_stParamsB.fParams.at("PINGKA_GAP_TOP_THRESHOLD");
        const int gapBottleThresh  = m_stParamsB.fParams.at("PINGKA_GAP_BOTTLE_THRESHOLD");
        float topBottleGapWidth =  (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_TOP_GAP):m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_BOTTLE_GAP);
        float leftSideGapWidth = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_FIRST_LEFT_SIDE_GAP):m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_SECOND_LEFT_SIDE_GAP);
        float rightSideGapWidth = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_FIRST_RIGHT_SIDE_GAP):m_stParamsA.fParams.at((int)FloatParamIndex::PINGKA_SECOND_RIGHT_SIDE_GAP);
        const int sideLeftThresh = m_stParamsB.fParams.at("PINGKA_LEFT_THRESHOLD");
        const int sideRightThresh = m_stParamsB.fParams.at("PINGKA_RIGHT_THRESHOLD");
        // 上下定位roi参数
        int topBottleRoiOffsetX = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_ROI_OFFSET_X");
        int topBottleRoiOffsetY = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_ROI_OFFSET_Y");
        int topBottleRoiWidth = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_ROI_WIDTH");
        int topBottleRoiHeight = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_ROI_HEIGHT");
        // 左右定位roi参数
        int sideRoiOffsetX = m_stParamsB.fParams.at("PINGKA_SIDE_ROI_OFFSET_X");
        int sideRoiOffsetY = m_stParamsB.fParams.at("PINGKA_SIDE_ROI_OFFSET_Y");
        int sideRoiWidth = m_stParamsB.fParams.at("PINGKA_SIDE_ROI_WIDTH");
        int sideRoiHeight = m_stParamsB.fParams.at("PINGKA_SIDE_ROI_HEIGHT");
        // 上下卡尺工具参数
        int topBottleCaliperOffsetX = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)? m_stParamsB.fParams.at("PINGKA_TOP_CALIPER_OFFSET_X") : m_stParamsB.fParams.at("PINGKA_BOTTLE_CALIPER_OFFSET_X");
        int topBottleCaliperOffsetY = (nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES) ? m_stParamsB.fParams.at("PINGKA_TOP_CALIPER_OFFSET_Y") : m_stParamsB.fParams.at("PINGKA_BOTTLE_CALIPER_OFFSET_Y");
        int topBottleCaliperWidth = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_CALIPER_WIDTH");
        int topBottleCaliperHeight = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_CALIPER_HEIGHT");
        // int topBottleCaliperLength = m_stParamsB.fParams.at("PINGKA_TOP_BOTTLE_CALIPER_LENGTH");
        // 左右侧面卡尺工具参数
        int sideCaliperOffsetX = m_stParamsB.fParams.at("PINGKA_SIDE_CALIPER_OFFSET_X");
        int sideCaliperOffsetY = m_stParamsB.fParams.at("PINGKA_SIDE_CALIPER_OFFSET_Y");
        int sideCaliperWidth = m_stParamsB.fParams.at("PINGKA_SIDE_CALIPER_WIDTH");
        int sideCaliperHeight = m_stParamsB.fParams.at("PINGKA_SIDE_CALIPER_HEIGHT");
        // int sideCaliperLength = m_stParamsB.fParams.at("PINGKA_SIDE_CALIPER_LENGTH");
        // 通用卡尺工具参数
        int caliperToolNums = m_stParamsB.fParams.at("PINGKA_CALIPERTOOL_NUMS");
        float caliperToolRatio = m_stParamsB.fParams.at("PINGKA_CALIPERTOOL_RATIO");
        float edgeThreshold = m_stParamsB.fParams.at("PINGKA_CALIPERTOOL_EDGE_THRESHOLD");
        int minEdgeDistance = m_stParamsB.fParams.at("PINGKA_CALIPERTOOL_MIN_EDGE_DISTANCE");
        int maxEdgeDistance = m_stParamsB.fParams.at("PINGKA_CALIPERTOOL_MAX_EDGE_DISTANCE");
        EdgeType topCaliperType = getEdgeTypeFromInt((int)m_stParamsB.fParams.at("PINGKA_TOP_CALIPERTYPE"));
        EdgeType bottleCaliperType = getEdgeTypeFromInt((int)m_stParamsB.fParams.at("PINGKA_BOTTLE_CALIPERTYPE"));
        EdgeType leftCaliperType = getEdgeTypeFromInt((int)m_stParamsB.fParams.at("PINGKA_LEFT_CALIPERTYPE"));
        EdgeType rightCaliperType = getEdgeTypeFromInt((int)m_stParamsB.fParams.at("PINGKA_RIGHT_CALIPERTYPE"));

        // 创建卡尺工具
        CaliperTool caliper;
        caliper.setImage(image);

        bool bIsOK = true;
        Rect globalRC(0, 0, image.cols, image.rows);
        
        // 定位上下位置
        Rect tbRC1(roiRC.x, roiRC.y, topBottleRoiWidth, topBottleRoiHeight); 
        Rect tbRC2(roiRC.br().x-topBottleRoiWidth, roiRC.y, topBottleRoiWidth, topBottleRoiHeight);
        int y1, y2, x1, x2;
        if(nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
        {
            tbRC1.x += topBottleRoiOffsetX;
            tbRC2.x -= topBottleRoiOffsetX;
            tbRC1.y += topBottleRoiOffsetY;
            tbRC2.y += topBottleRoiOffsetY;
            tbRC1 &= globalRC;
            tbRC2 &= globalRC;

            if (tbRC1.height <= 0 || tbRC1.width <= 0 || tbRC2.height <= 0 || tbRC2.width <= 0)
            {
                return bIsOK;
            }

            Mat tbROI1 = image(tbRC1);
            Mat tbROI2 = image(tbRC2);

            if (!findVerticalEdge(tbROI1, y1, gapTopThresh, false, true))
            {
                return bIsOK;
            }

            if (!findVerticalEdge(tbROI2, y2, gapTopThresh, false, true))
            {
                return bIsOK;
            }
        }
        else{
            tbRC1.x += topBottleRoiOffsetX;
            tbRC2.x -= topBottleRoiOffsetX;
            tbRC1.y = roiRC.br().y - topBottleRoiOffsetY - tbRC1.height;
            tbRC2.y = roiRC.br().y - topBottleRoiOffsetY - tbRC2.height;
            tbRC1 &= globalRC;
            tbRC2 &= globalRC;

            if (tbRC1.height <= 0 || tbRC1.width <= 0 || tbRC2.height <= 0 || tbRC2.width <= 0)
            {
                return bIsOK;
            }

            Mat tbROI1 = image(tbRC1);
            Mat tbROI2 = image(tbRC2);

            if (!findVerticalEdge(tbROI1, y1, gapBottleThresh, true, true))
            {
                return bIsOK;
            }

            if (!findVerticalEdge(tbROI2, y2, gapBottleThresh, true, true))
            {
                return bIsOK;
            }
            
        }
        x1 = tbRC1.x + topBottleCaliperOffsetX;
        x2 = tbRC2.br().x + topBottleCaliperOffsetX;
        y1 = nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES ? y1+tbRC1.y+topBottleCaliperOffsetY : y1+tbRC1.y-topBottleCaliperOffsetY;
        y2 = nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES ? y2+tbRC2.y+topBottleCaliperOffsetY : y2+tbRC2.y-topBottleCaliperOffsetY;
        // 检测上下间隙大小
        float k,b;
        if(x2-x1 != 0)
        {
            k = (y2-y1)/(x2-x1);
            b = y1-k*x1;
        }
        else
        {
            k = INFINITY;
            b = INFINITY;
        }
        
        // x = (y-b)/k;
        int step = (x2-x1)/(caliperToolNums-1);
        vector<float> vDistance;
        vector<Point> vPoint;
        if(m_stParamsB.fParams.at("IS_DEBUG")){
            line(processedImage,Point(x1,y1), Point(x2,y2), Scalar(255,255,0),3);
        }
        
        for(int num=0;num<caliperToolNums;num++)
        {
            int x = x1 + step*(num);
            int y = k*x+b ;
            Rect roi(x-topBottleCaliperWidth/2, y-topBottleCaliperHeight/2, topBottleCaliperWidth, topBottleCaliperHeight);
            roi &= globalRC;
            
            // 设置卡尺参数
            CaliperParams params;
            params.roi = roi;  // 测量区域
            params.edgeType = nCaptureTimes==(int)CaptureImageTimes::FIRST_TIMES?topCaliperType:bottleCaliperType;            // 检测边缘模式
            params.edgeThreshold = edgeThreshold;              // 边缘强度阈值
            params.minEdgeDistance = minEdgeDistance;            // 最小边缘间距
            params.maxEdgeDistance = maxEdgeDistance;           // 最大边缘间距
            params.autoSmooth = false;               // 自动平滑
            params.subpixelPrecision = false;        // 亚像素精度

            Mat roiImage = image(params.roi);
            
            caliper.setParams(params);
            
            // 执行测量
            MeasurementResult result = caliper.measure();
            if(result.success)
            {
                vDistance.push_back(result.distance);
                vPoint.push_back(Point(cvRound(result.startPoint.x), cvRound(result.startPoint.y)));
                vPoint.push_back(Point(cvRound(result.endPoint.x), cvRound(result.endPoint.y)));
            }
        }
        if((float)vDistance.size()/caliperToolNums>caliperToolRatio)
        {
            float avgDistance = accumulate(vDistance.begin(), vDistance.end(), 0.0f) / vDistance.size();            
            if(avgDistance > topBottleGapWidth)
            {
                LogDEBUG << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                         << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                         << " capturetime " << nCaptureTimes << " pingka bot or bottle gap width:" << avgDistance
                         << "> thr:" << topBottleGapWidth;
                bIsOK = false;
                vector<Point> hull;
                convexHull(vPoint, hull);
                vector<vector<Point>> hullContours = {hull};
                drawContours(processedImage, hullContours, -1, Scalar(0, 0, 255), 4);
                Rect defectRC = boundingRect(hullContours[0]);
                vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(defectRC.x), to_string(defectRC.y), to_string(defectRC.width), to_string(defectRC.height), to_string(defectRC.width*defectRC.height)};
                m_defectInformations.push_back(defectInfor);
            }
            if(m_stParamsB.fParams.at("IS_DEBUG"))
            {
                stringstream ss;
                string text1;
                ss.setf(ios::fixed);
                ss << setprecision(2) << avgDistance;
                text1 = ss.str();
                string text = "间隙大小：" + text1;
                if(nCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES){
                    ft2->putText(processedImage, text, cv::Point(tbRC1.x, y1+70), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
                else{
                    ft2->putText(processedImage, text, cv::Point(tbRC1.x, y1-70), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                }
            }
        }


        // 定位左侧位置
        Rect leftRC1(roiRC.x, roiRC.y, sideRoiWidth, sideRoiHeight); 
        Rect leftRC2(roiRC.x, roiRC.br().y-sideRoiHeight, sideRoiWidth, sideRoiHeight);
        leftRC1.x += sideRoiOffsetX;
        leftRC2.x += sideRoiOffsetX;
        leftRC1.y += sideRoiOffsetY;
        leftRC2.y -= sideRoiOffsetY;
        leftRC1 &= globalRC;
        leftRC2 &= globalRC;
        if (leftRC1.height > 0 || leftRC1.width > 0 || leftRC2.height > 0 || leftRC2.width > 0)
        {
            Mat leftROI1 = image(leftRC1);
            Mat leftROI2 = image(leftRC2);
            findHorizontalEdge(leftROI1, x1, sideLeftThresh, false, true);
            findHorizontalEdge(leftROI2, x2, sideLeftThresh, false, true);
            if(x1!=-1 && x2!=-1)
            {
                x1 += leftRC1.x + sideCaliperOffsetX;
                x2 += leftRC2.x + sideCaliperOffsetX;
                y1 = leftRC1.y + sideCaliperOffsetY;
                y2 = leftRC2.br().y + sideCaliperOffsetY;
                // 检测左侧间隙大小
                float k,b;
                if(x2-x1 != 0)
                {
                    k = (y2-y1)/(x2-x1);
                    b = y1-k*x1;
                }
                else
                {
                    k = INFINITY;
                    b = INFINITY;
                }
                
                // x = (y-b)/k;
                int step = (y2-y1)/(caliperToolNums-1);
                vector<float> vDistance;
                vector<Point> vPoint;
                if(m_stParamsB.fParams.at("IS_DEBUG")){
                    line(processedImage,Point(x1,y1), Point(x2,y2), Scalar(255,255,0),2);
                }
                for(int num=0;num<caliperToolNums;num++)
                {
                    int y = y1 + step*(num);
                    int x = k!=INFINITY?(y - b) / k:x1;
                    Rect roi(x-sideCaliperWidth/2, y-sideCaliperHeight/2, sideCaliperWidth, sideCaliperHeight);
                    roi &= globalRC;
                    
                    // 设置卡尺参数
                    CaliperParams params;
                    params.roi = roi;  // 测量区域
                    params.edgeType = leftCaliperType;            // 检测边缘模式
                    params.edgeThreshold = leftCaliperType;              // 边缘强度阈值
                    params.minEdgeDistance = minEdgeDistance;            // 最小边缘间距
                    params.maxEdgeDistance = maxEdgeDistance;           // 最大边缘间距
                    params.autoSmooth = false;               // 自动平滑
                    params.subpixelPrecision = false;        // 亚像素精度

                    Mat roiImage = image(params.roi);
                    
                    caliper.setParams(params);
                    
                    // 执行测量
                    MeasurementResult result = caliper.measure();
                    if(result.success)
                    {
                        vDistance.push_back(result.distance);
                        vPoint.push_back(Point(cvRound(result.startPoint.x), cvRound(result.startPoint.y)));
                        vPoint.push_back(Point(cvRound(result.endPoint.x), cvRound(result.endPoint.y)));
                    }
                }
                if((float)vDistance.size()/caliperToolNums>caliperToolRatio)
                {
                    float avgDistance = accumulate(vDistance.begin(), vDistance.end(), 0.0f) / vDistance.size();
                    if(avgDistance > leftSideGapWidth)
                    {
                        LogDEBUG << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                 << " capturetime " << nCaptureTimes << " pingka left gap width:" << avgDistance
                                 << "> thr:" << leftSideGapWidth;
                        bIsOK = false;
                        vector<Point> hull;
                        convexHull(vPoint, hull);
                        vector<vector<Point>> hullContours = {hull};
                        drawContours(processedImage, hullContours, -1, Scalar(0, 0, 255), 4);
                        Rect defectRC = boundingRect(hullContours[0]);
                        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(defectRC.x), to_string(defectRC.y), to_string(defectRC.width), to_string(defectRC.height), to_string(defectRC.width*defectRC.height)};
                        m_defectInformations.push_back(defectInfor);
                    }
                    if(m_stParamsB.fParams.at("IS_DEBUG"))
                    {
                        stringstream ss;
                        string text1;
                        ss.setf(ios::fixed);
                        ss << setprecision(2) << avgDistance;
                        text1 = ss.str();
                        string text = "间隙大小：" + text1;
                        ft2->putText(processedImage, text, cv::Point(x1, y1), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                    }
                }
            }
        }
        
        // 定位右侧位置
        Rect rightRC1(roiRC.br().x-sideRoiWidth, roiRC.y, sideRoiWidth, sideRoiHeight); 
        Rect rightRC2(roiRC.br().x-sideRoiWidth, roiRC.br().y-sideRoiHeight, sideRoiWidth, sideRoiHeight);
        rightRC1.x -= sideRoiOffsetX;
        rightRC2.x -= sideRoiOffsetX;
        rightRC1.y += sideRoiOffsetY;
        rightRC2.y -= sideRoiOffsetY;
        rightRC1 &= globalRC;
        rightRC2 &= globalRC;
        if (rightRC1.height > 0 || rightRC1.width > 0 || rightRC2.height > 0 || rightRC2.width > 0)
        {
            Mat rightROI1 = image(rightRC1);
            Mat rightROI2 = image(rightRC2);
            findHorizontalEdge(rightROI1, x1, sideRightThresh, true, true);
            findHorizontalEdge(rightROI2, x2, sideRightThresh, true, true);
            if(x1!=-1 && x2!=-1)
            {
                x1 += rightRC1.x - sideCaliperOffsetX;
                x2 += rightRC2.x - sideCaliperOffsetX;
                y1 = rightRC1.y + sideCaliperOffsetY;
                y2 = rightRC2.br().y + sideCaliperOffsetY;
                // 检测右侧间隙大小
                float k,b;
                if(x2-x1 != 0)
                {
                    k = (y2-y1)/(x2-x1);
                    b = y1-k*x1;
                }
                else
                {
                    k = INFINITY;
                    b = INFINITY;
                }
                
                // x = (y-b)/k;
                int step = (y2-y1)/(caliperToolNums-1);
                vector<float> vDistance;
                vector<Point> vPoint;
                if(m_stParamsB.fParams.at("IS_DEBUG")){
                    line(processedImage,Point(x1,y1), Point(x2,y2), Scalar(255,255,0),2);
                }
                for(int num=0;num<caliperToolNums;num++)
                {
                    int y = y1 + step*(num);
                    int x = k!=INFINITY?(y - b) / k:x1;
                    Rect roi(x-sideCaliperWidth/2, y-sideCaliperHeight/2, sideCaliperWidth, sideCaliperHeight);
                    roi &= globalRC;
                    
                    // 设置卡尺参数
                    CaliperParams params;
                    params.roi = roi;  // 测量区域
                    params.edgeType = rightCaliperType;            // 检测边缘模式
                    params.edgeThreshold = edgeThreshold;              // 边缘强度阈值
                    params.minEdgeDistance = minEdgeDistance;            // 最小边缘间距
                    params.maxEdgeDistance = maxEdgeDistance;           // 最大边缘间距
                    params.autoSmooth = false;               // 自动平滑
                    params.subpixelPrecision = false;        // 亚像素精度

                    Mat roiImage = image(params.roi);
                    
                    caliper.setParams(params);
                    
                    // 执行测量
                    MeasurementResult result = caliper.measure();
                    if(result.success)
                    {
                        vDistance.push_back(result.distance);
                        vPoint.push_back(Point(cvRound(result.startPoint.x), cvRound(result.startPoint.y)));
                        vPoint.push_back(Point(cvRound(result.endPoint.x), cvRound(result.endPoint.y)));
                    }
                }
                if((float)vDistance.size()/caliperToolNums>caliperToolRatio)
                {
                    float avgDistance = accumulate(vDistance.begin(), vDistance.end(), 0.0f) / vDistance.size();
                    if(avgDistance > rightSideGapWidth)
                    {
                        LogDEBUG << "Algo Board[" << m_stParamsA.boardId << "-" << m_stParamsA.logicId << "]"
                                 << (m_nCaptureTimes > 0 ? " Cap" + std::to_string(m_nCaptureTimes) : std::string())
                                 << " capturetime " << nCaptureTimes << " pingka right gap width:" << avgDistance
                                 << "> thr:" << rightSideGapWidth;
                        bIsOK = false;
                        vector<Point> hull;
                        convexHull(vPoint, hull);
                        vector<vector<Point>> hullContours = {hull};
                        drawContours(processedImage, hullContours, -1, Scalar(0, 0, 255), 4);
                        Rect defectRC = boundingRect(hullContours[0]);
                        vector<string> defectInfor = {m_stParamsB.strParams.at("IPU"), to_string(m_nCaptureTimes), to_string(m_stParamsA.boardId), to_string(m_productCount), "13", to_string(defectRC.x), to_string(defectRC.y), to_string(defectRC.width), to_string(defectRC.height), to_string(defectRC.width*defectRC.height)};
                        m_defectInformations.push_back(defectInfor);
                    }
                    if(m_stParamsB.fParams.at("IS_DEBUG"))
                    {
                        stringstream ss;
                        string text1;
                        ss.setf(ios::fixed);
                        ss << setprecision(2) << avgDistance;
                        text1 = ss.str();
                        string text = "间隙大小：" + text1;
                        ft2->putText(processedImage, text, cv::Point(x1-400, y1), 70, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA, true);
                    }
                }
            }
        }
        return bIsOK;
    }
    return true;
}
