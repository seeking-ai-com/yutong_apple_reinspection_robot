#include "xj_app_workflow.h"
#include "xj_app_config.h"
#include "xj_app_data.h"
#include "xj_app_running_result.h"
#include "customized_json_config.h"
#include "xj_app_json_config.h"
#include "camera_manager.h"
#include "itek_camera_config.h"
#include "haikang_camera_config.h"

#include "shared_utils.h"
#include "opencv_utils.h"
#include "running_status.h"
#include <boost/foreach.hpp>
#include "database.h"
#include "db_utils.h"
#include <cmath>
#include <iterator>
#include <numeric>
#include <regex>


using namespace boost::property_tree;
using namespace std;
using namespace cv;
namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;

namespace {
constexpr int kFirstDefectResult = ClassifierResultConstant::Good + 1;
}
using tcp = boost::asio::ip::tcp;

AppWorkflow::AppWorkflow(const int workflowId, const std::shared_ptr<WorkflowConfig> &pConfig) : 
			BaseWorkflow(workflowId, pConfig),
			m_pSaveImageMultiThread(nullptr),
			m_pAlgorithm(make_shared<XJAppAlgorithm>(m_mapAutoUpdateParams)),
			m_iSaveImageType((int)SaveImageType::ALL),
			m_purgeMode((int)PurgeMode::NORMAL),
			m_runMode((int)RunMode::RUN_DETECT),
			m_sProductName("N/A"),
			m_sProductLot("N/A"),
			m_numNGHistory(0),
			m_iProductNumber(0),
			m_nCaptureImageTimes(0),
			m_nTotalCaptureTimes(0)
{
	const bool bIsMultiThread =  CustomizedJsonConfig::instance().get<bool>("IS_USE_MULTI_THREAD_PER_CAMERA");
	if(bIsMultiThread)
	{
		const int maxBufferImageNumber =  CustomizedJsonConfig::instance().get<int>("MAX_BUFFER_IMAGE_SAVE_NUM");
		m_pSaveImageMultiThread = make_shared<MultiThreadImageSaveBase>(maxBufferImageNumber);
	}

	
}

void AppWorkflow::setLogicContext(const int logicId)
{
	if (m_logicId == logicId)
	{
		return;
	}
	m_logicId = logicId;
	if (m_parameters_ready && !m_pAlgorithm->setContext(logicId))
	{
		m_parameters_ready = false;
		LogERROR << "App Board[" << boardId() << "] failed to apply logicId " << logicId;
	}
}

bool AppWorkflow::InitDefectMapping(const std::vector<float>& category_counts)
{
	auto& config = CustomizedJsonConfig::instance();
	ptree board_categories, logic_categories, labels, pingyin;
	auto board_stream = config.getJsonStream("UISetting.common.DetectorToCategory");
	auto logic_stream = config.getJsonStream("UISetting.common.LogicToCategory");
	auto label_stream = config.getJsonStream("UISetting.i18n.chn.common.label");
	auto pingyin_stream = config.getJsonStream("CHINESE_TO_PINYING");
	read_json(board_stream, board_categories);
	read_json(logic_stream, logic_categories);
	read_json(label_stream, labels);
	read_json(pingyin_stream, pingyin);

	const int board_id = boardId();
	if (board_id < 0 || static_cast<std::size_t>(board_id) >= board_categories.size())
	{
		LogERROR << "App Board[" << board_id << "] missing DetectorToCategory row";
		return false;
	}
	const auto& board_row = std::next(board_categories.begin(), board_id)->second;
	if (board_row.empty())
	{
		LogERROR << "App Board[" << board_id << "] empty DetectorToCategory row";
		return false;
	}

	m_board_categories.clear();
	m_board_defect_initials.clear();
	m_logic_defect_results.clear();
	std::map<std::string, int> board_results;
	for (const auto& item : board_row)
	{
		const auto& key = item.second.data();
		const int category = ClassifierResult::getResult(key);
		const auto label = labels.get_optional<std::string>(key);
		const int board_result = kFirstDefectResult + static_cast<int>(m_board_categories.size());
		if (category < kFirstDefectResult || !label || !board_results.emplace(key, board_result).second)
		{
			LogERROR << "App Board[" << board_id << "] invalid or duplicate category " << key;
			return false;
		}
		if (ClassifierResult::getNameByBoard(board_id, board_result) != key)
		{
			LogERROR << "App Board[" << board_id << "] framework category order differs at result "
			         << board_result << ", expected " << key;
			return false;
		}
		m_board_categories.push_back(category);
		m_board_defect_initials.push_back(convertToInitials(*label, pingyin));
	}

	const bool multi_logic = m_logic_ids.size() > 1;
	for (const int logic_id : m_logic_ids)
	{
		const auto index = static_cast<std::size_t>(logic_id);
		if (logic_id < 0 || index >= logic_categories.size() || index >= category_counts.size())
		{
			LogERROR << "App Board[" << board_id << "-" << logic_id << "] missing logic category configuration";
			return false;
		}
		const auto& logic_row = std::next(logic_categories.begin(), logic_id)->second;
		const auto& source = multi_logic ? logic_row : board_row;
		const float count = category_counts.at(index);
		if ((!multi_logic && !logic_row.empty()) || source.empty() ||
		    !std::isfinite(count) || count < 1 || count != static_cast<float>(source.size() - 1) ||
		    source.front().second.data() != board_row.front().second.data())
		{
			LogERROR << "App Board[" << board_id << "-" << logic_id << "] invalid category count or boundary category";
			return false;
		}

		auto& results = m_logic_defect_results[logic_id];
		for (const auto& item : source)
		{
			const auto& key = item.second.data();
			const auto result = board_results.find(key);
			if (result == board_results.end())
			{
				LogERROR << "App Board[" << board_id << "-" << logic_id << "] category " << key
				         << " missing from DetectorToCategory";
				return false;
			}
			results.push_back(result->second);
		}
	}
	return true;
}

int AppWorkflow::MapAlgoDefectToBoardResult(const int algorithm_result) const
{
	if (algorithm_result <= ClassifierResultConstant::Good)
	{
		return algorithm_result;
	}
	const auto logic = m_logic_defect_results.find(m_logicId);
	const auto index = static_cast<std::size_t>(algorithm_result - kFirstDefectResult);
	if (logic != m_logic_defect_results.end() && index < logic->second.size())
	{
		return logic->second.at(index);
	}

	LogERROR << "App Board[" << boardId() << "-" << m_logicId << "] unmapped defect " << algorithm_result;
	// 沿用原有的 NG 兜底，未配置的算法结果归到工位首项。
	return kFirstDefectResult;
}

int AppWorkflow::GetRegisteredDefectResult(const int board_result) const
{
	if (board_result <= ClassifierResultConstant::Good)
	{
		return board_result;
	}
	const auto index = static_cast<std::size_t>(board_result - kFirstDefectResult);
	if (index >= m_board_categories.size())
	{
		LogERROR << "App Board[" << boardId() << "] invalid board defect result " << board_result;
		return ClassifierResultConstant::Error;
	}
	return m_board_categories.at(index);
}

std::string AppWorkflow::GetDefectInitials(const int board_result) const
{
	if (board_result == ClassifierResultConstant::Good)
	{
		return "Good";
	}
	if (board_result == ClassifierResultConstant::Classifying)
	{
		return "Classifying";
	}
	const auto index = static_cast<std::size_t>(board_result) - kFirstDefectResult;
	if (index < m_board_defect_initials.size())
	{
		return m_board_defect_initials.at(index);
	}
	LogERROR << "App Board[" << boardId() << "] invalid board defect result " << board_result;
	return std::to_string(board_result);
}

std::string AppWorkflow::getAppFormatImageNameByCurrentTimeXJ(const std::string& sTime, const std::string& result, int iProductNumber, int boardId, int defectIdx, int m_nCaptureImageTimes, const std::string& sCustomerEnd)
{
    bool bIsLanguagEnglish = false;
    std::string sFileName;
	try{
		bIsLanguagEnglish = CustomizedJsonConfig::instance().get<string>("MAIN_LANGUAGE") == "ENGLISH";
	} catch (...) {
		bIsLanguagEnglish = false;
	}

    if (bIsLanguagEnglish) {
		try{
			// 根据印度产线的要求修改命名格式
			const string& sNode = "UISetting.i18n.eng.common.label";
			string sLabel, sCamera, sWorkStation, sCPU, sSurface, sDefect;

			sLabel = CustomizedJsonConfig::instance().get<string>(sNode + ".workstation-" + to_string(boardId+1));

			std::regex pattern(R"(\((.*?)\))");   // 使用正则表达式进行匹配
			std::smatch match;
			if (std::regex_search(sLabel, match, pattern)) {
				sSurface = match[1].str();
			}
			sWorkStation = std::to_string(boardId + 1);
			sLabel = CustomizedJsonConfig::instance().get<string>(sNode + ".workstation-" + to_string(boardId+1) + "-camera-" + to_string(workflowId()+1));
			sCamera = sLabel.substr(string("Camera").size());
			sLabel = CustomizedJsonConfig::instance().get<string>("PRIVATED_ALGORITHM_STRING_PARAMS_CONFIG.IPU");
			sCPU = (sLabel.find_first_of("0123456789") != std::string::npos) ? sLabel.substr(sLabel.find_first_of("0123456789")) : "";
			if (defectIdx == ClassifierResultConstant::Good) {
				sDefect = "Good";
			} else if (defectIdx == ClassifierResultConstant::Classifying) {
				sDefect = "Classifying";
			} else {
				sDefect = CustomizedJsonConfig::instance().get<string>(sNode + "." + ClassifierResult::getName(GetRegisteredDefectResult(defectIdx)));
			}
			sFileName = result +'_'+to_string(iProductNumber) +  "_" + sSurface +  "_" + sDefect + "_CPU"+ sCPU +"_WS" + sWorkStation + "_C" + sCamera + "-" +to_string(m_nCaptureImageTimes) + "_TM" + sTime;
		} catch (...) {
			bIsLanguagEnglish = false;
		}
	}

	if (!bIsLanguagEnglish || sFileName.empty()) {
        sFileName = result +'-'+to_string(iProductNumber) +  "-B" + to_string(boardId) +"-"+GetDefectInitials(defectIdx)+"-"+to_string(m_nCaptureImageTimes)+ "-TM" + sTime;
    } 
    
    if (!sCustomerEnd.empty())
    {
        sFileName += ("-" + sCustomerEnd);
    }
    return sFileName;
}

bool AppWorkflow::initParamsA(stConfigParamsA &stParamsA, const int currentRunStatus)
{
	stParamsA.fParams.clear();

	//step1: intial basic params
	stParamsA.sProductName = m_sProductName;
	stParamsA.sProductLot  = m_sProductLot;
	stParamsA.boardId = boardId();
	stParamsA.logicIds = m_logic_ids;
	stParamsA.logicId = m_logicId;

	stParamsA.viewId = workflowId();
	stParamsA.numTargetInView = getView()->targetsSize();
	stParamsA.runStatus = currentRunStatus;
	stParamsA.saveImageType = m_iSaveImageType;
	stParamsA.pSaveImageMultiThread = m_pSaveImageMultiThread;

	//step2: intial params from db and configurantion.json file
	ProductSetting::PRODUCT_SETTING setting;
	if(currentRunStatus == (int)RunStatus::PRODUCT_RUN)
	{
		setting = RunningInfo::instance().GetProductSetting().GetSettings();
		if (!m_sProductName.empty())
		{
			Database db;
			if (db.prod_setting_read(m_sProductName, setting))
			{
				LogERROR << "App Board[" << boardId() << "] Read product setting in database failed";
				return false;
			}
		}
	}
	else
	{
		setting = RunningInfo::instance().GetTestProductSetting().GetSettings();
		int phase = RunningInfo::instance().GetTestProductSetting().getPhase();
		stParamsA.phase = phase;
	}
	
	//step3: 初始化瑕疵参数
	ptree ptCamGroups;
	string sNodeName = ("UISetting.setup.flawParams-" + to_string(stParamsA.boardId));
	std::stringstream ss = CustomizedJsonConfig::instance().getJsonStream(sNodeName);
	read_json(ss, ptCamGroups);
	for(const auto &group:ptCamGroups)//1)组
	{
		const string sGroupId = group.second.get<string>("id");
		const auto &items = group.second.get_child("params");
		for(const auto &item:items)//2)项
		{
			const int item_index = item.second.get<int>("index");
			const string sItemId = item.second.get<string>("id");
			if (item_index < 0 || static_cast<std::size_t>(item_index) >= setting.float_settings.size())
			{
				LogERROR << "App Board[" << boardId() << "] Item:" << sItemId << " index:" << item_index
				         << " is out of range of bool_setting size";
				return false;
			}

			stParamsA.fParams[item_index] = setting.float_settings[item_index];

			const auto &params = item.second.get_child("paramsList");
			for(const auto &param:params)//3)参数
			{
				const int param_index = param.second.get<int>("index");
				const string sParamId = param.second.get<string>("id");
				if (param.second.get_child_optional("isRecordToDB"))
				{
					if (!param.second.get<bool>("isRecordToDB"))
					{
						const string& sJsonNodeName = "flawParams-"+ to_string(stParamsA.boardId) + "." + sGroupId + "." + sItemId + "." + sParamId;
						stParamsA.fParams[param_index] = AppJsonConfig::instance().get<float>(sJsonNodeName);
						continue;
					}
				}

				if(param_index >= setting.float_settings.size() || param_index < 0)
				{
					LogERROR << "App Board[" << boardId() << "] param:" << sParamId << " index:" << param_index
					         << " is out of range of floot_setting size";
					return false;
				}
				stParamsA.fParams[param_index] = setting.float_settings[param_index];
			}
		}
	}

	//step4:初始化画框参数
	stParamsA.mapBox.clear();
	const vector<int> vecMax = CustomizedJsonConfig::instance().getVector<int>("UISetting.setup.draw.maxLimit");			
	const vector<int> vecMin = CustomizedJsonConfig::instance().getVector<int>("UISetting.setup.draw.minLimit");
	const int startIndex = CustomizedJsonConfig::instance().get<int>("UISetting.setup.draw.startIndex");			
	if(vecMax.size() != vecMin.size())
	{
		LogERROR << "App Board[" << boardId() << "] draw box size is not right!!!";
		return false;
	}
	
	const int camIdx = boardId();
	const int totalBoxNum = accumulate(vecMax.begin(), vecMax.end(), 0);
	int rectIdx = startIndex + camIdx * totalBoxNum * 4;
	const int numBoxGroup = vecMax.size();		
	for (int i = 0; i < numBoxGroup; ++i)
	{
		const int numBox = vecMax[i];
		for(int j = 0; j < numBox; ++j)
		{
			if((rectIdx +  3) >= setting.float_settings.size())
			{
				LogERROR << "App Board[" << boardId() << "] box seeting index:" << (rectIdx + 3)
				         << " is out of range of floot_setting size";
				return false;
			}

			int x = setting.float_settings[rectIdx +  0];
			int y = setting.float_settings[rectIdx +  1];
			int w = setting.float_settings[rectIdx +  2];
			int h = setting.float_settings[rectIdx +  3];
			rectIdx += 4;

			Rect box(x, y, w, h);
			if(x > 0 && y > 0 && w > 0 && h > 0 && box.area() > 0)
			{
				stParamsA.mapBox[i].emplace_back(box);
			}
			
		}			
	}

	LogINFO << "App Board[" << boardId() << "] initial parmsA successfully";
	return true;
}

bool AppWorkflow::initParamsB(stConfigParamsB& stParamsB)
{
	//intial params from configurantion.json file
	ptree fParams;
	string sNodeName1 = "PRIVATED_ALGORITHM_FLOAT_PARAMS_CONFIG";
	std::stringstream ss1 = CustomizedJsonConfig::instance().getJsonStream(sNodeName1);
	read_json(ss1, fParams);
	for(const auto &param:fParams)
	{
		const string sKey = param.first;
		const float fValue = stof(param.second.data());
		stParamsB.fParams[sKey] = fValue;
	}
	// 检测模式必须加载模型，空跑模式才使用配置值。
	const auto init_models = stParamsB.fParams.find("IS_INIT_MODELS_IN_EMPTY_RUN_MODE");
	if (init_models == stParamsB.fParams.end() ||
	    (init_models->second != 0.0f && init_models->second != 1.0f))
	{
		LogERROR << "App IS_INIT_MODELS_IN_EMPTY_RUN_MODE must be 0 or 1 in " << sNodeName1;
		return false;
	}
	if (m_runMode != static_cast<int>(RunMode::RUN_EMPTY))
	{
		init_models->second = 1.0f;
	}

	ptree strParams;
	string sNodeName2 = "PRIVATED_ALGORITHM_STRING_PARAMS_CONFIG";
	std::stringstream ss2 = CustomizedJsonConfig::instance().getJsonStream(sNodeName2);
	read_json(ss2, strParams);
	for(const auto &param:strParams)
	{
		const string sKey = param.first;
		const string sText(param.second.data());
		stParamsB.strParams[sKey] = sText;
	}

	ptree vFParams;
	string sNodeName3 = ("PRIVATED_ALGORITHM_VECTOR_FLOAT_PARAMS_CONFIG");
	std::stringstream ss3 = CustomizedJsonConfig::instance().getJsonStream(sNodeName3);
	read_json(ss3, vFParams);
	for (const auto &param:vFParams) 
	{
		const string sKey = param.first;
		const vector<float> vecFloat = CustomizedJsonConfig::instance().getVector<float>("PRIVATED_ALGORITHM_VECTOR_FLOAT_PARAMS_CONFIG."+sKey);
		stParamsB.vecFParams[sKey] = vecFloat;
	}

	stParamsB.vCameraNames = CustomizedJsonConfig::instance().getVector<string>("CAMERA_NAME");
	LogINFO << "App Board[" << boardId() << "] initial parmsB successfully";
	return true;
}

bool AppWorkflow::initCameraParams(const int currentRunStatus)
{
	const string sCam = to_string(boardId());
	// step1: 判断是否需要更新相机参数
	string cameraName = "CAM" + sCam;
	if(getView()->getCamera() == nullptr)
	{
		LogERROR << "App Invalid camera" << cameraName;
		return false;
	}
	if(getView()->getCamera()->deviceName().substr(0, 4) == "Mock")
	{
		return true;
	}

	//step2: 解析配置json和读取数据库参数
	string sProd;
	ProductSetting::PRODUCT_SETTING setting;
	if(currentRunStatus == (int)RunStatus::PRODUCT_RUN)
	{
		setting = RunningInfo::instance().GetProductSetting().GetSettings();
		sProd = RunningInfo::instance().GetProductionInfo().GetCurrentProd();
	}
	else {
		setting = RunningInfo::instance().GetTestProductSetting().GetSettings();
		sProd = RunningInfo::instance().GetTestProductionInfo().GetCurrentProd();
	}
	if (!sProd.empty())
	{
		Database db;
		if (db.prod_setting_read(sProd, setting))
		{
			LogERROR << "App Read product setting in database failed";
			return false;
		}
	}
	ptree camConfigParams;
	string sNodeName = "UISetting.setup.cameraParams-" + sCam;
	std::stringstream ss1 = CustomizedJsonConfig::instance().getJsonStream(sNodeName);
	read_json(ss1, camConfigParams);
	map<string, float> mapCameraParams;
	for(const auto &paramconfig:camConfigParams)
	{
		const string sID = paramconfig.second.get<string>("id");
		if(!paramconfig.second.get_child_optional("index") || !paramconfig.second.get_child_optional("id"))
		{
			LogERROR << "App no complete child node[index, id] in parent node [" << sNodeName << "]";
			return false;
		}
		// step3: 判断是从数据库读取还是从配置文件中读取 
		// tip: 如果从配置文件中获取，则所有工程的相机参数共用一个，此处与数据库中读取的情况不一致
		if (paramconfig.second.get_child_optional("isRecordToDB"))
		{
			if (!paramconfig.second.get<bool>("isRecordToDB"))
			{
				const string& sJsonNodeName = "cameraParams-"+ sCam + "." + sID;
				mapCameraParams.insert(make_pair(sID, AppJsonConfig::instance().get<float>(sJsonNodeName)));
				continue;
			}
		}
		// 否则从数据库读取
		const int index = paramconfig.second.get<int>("index");
		if(index >= setting.float_settings.size() || index < 0)
		{
			LogERROR << "App cameraParams-" << sCam << "." << sID << " index:" << index
			         << " is out of range of floot_setting size";
			return false;
		}
		mapCameraParams.insert(make_pair(sID, setting.float_settings[index]));	
	}
	int exposure = int(mapCameraParams["exposure"]);
	float gain = mapCameraParams["gain"];
	bool gammaEnable = is_double_equal(mapCameraParams["gammaEnable"], 1., 10e-3);
	float gammaValue = mapCameraParams["gammaValue"];

	//step4:相机参数解析，相机设置
	vector<string> vCamType = CustomizedJsonConfig::instance().getVector<string>("CAMERA_TYPE");
	if (!getView()->getCamera()->cameraStarted())
	{
		if (!getView()->getCamera()->start())
		{
			LogERROR << "App Start " << cameraName << " failed";
			return false;
		}
	}
	shared_ptr<CameraConfig> config = getView()->getCamera()->config();
	if ("AreaArray" == vCamType.at(boardId()))
	{
		dynamic_pointer_cast<HaikangCameraConfig>(config)->setExposure(exposure);
		dynamic_pointer_cast<HaikangCameraConfig>(config)->setGain(gain);
		if (gammaEnable)
		{
			dynamic_pointer_cast<HaikangCameraConfig>(config)->setGammaEnable(gammaEnable);
			dynamic_pointer_cast<HaikangCameraConfig>(config)->setGamma(gammaValue);
		}
		else
		{
			dynamic_pointer_cast<HaikangCameraConfig>(config)->setGammaEnable(gammaEnable);
			dynamic_pointer_cast<HaikangCameraConfig>(config)->setGamma(-1);
		}
		dynamic_pointer_cast<HaikangCameraConfig>(config)->setConfig();
	}
	else if ("LineScan" == vCamType.at(boardId()))
	{
		dynamic_pointer_cast<ItekCameraConfig>(config)->setExposure(exposure);
		// dynamic_pointer_cast<ItekCameraConfig>(config)->setGain(gain);  // has no member named ‘setGain’
		if (gammaEnable)
		{
			dynamic_pointer_cast<ItekCameraConfig>(config)->setGammaEnable(gammaEnable);
			dynamic_pointer_cast<ItekCameraConfig>(config)->setGamma(gammaValue);
		}
		else
		{
			dynamic_pointer_cast<ItekCameraConfig>(config)->setGammaEnable(gammaEnable);
			dynamic_pointer_cast<ItekCameraConfig>(config)->setGamma(-1);
		}
		dynamic_pointer_cast<ItekCameraConfig>(config)->setConfig();
	}
	else 
	{
	}

	return true;
}

bool AppWorkflow::reconfigParameters(const int currentRunStatus)
{
	m_parameters_ready = false;
	// 是否需要加载带工程名的配置文件
	if (CustomizedJsonConfig::instance().get<bool>("IS_LOAD_PARA_CONFIG_WITH_PROJECT_NAME")) {
		std::string sProd = (currentRunStatus == (int)RunStatus::PRODUCT_RUN) ? RunningInfo::instance().GetProductionInfo().GetCurrentProd() : RunningInfo::instance().GetTestProductionInfo().GetCurrentProd();
		string sOldParaConfigPath = AppJsonConfig::instance().getCurJsonPath();
		string sNewParaConfigPath = appendFieldToPath(AppJsonConfig::instance().getBaseJsonPath(), sProd);
		AppJsonConfig::instance().setCurJsonPath(sNewParaConfigPath);
		
		if (!AppJsonConfig::instance().checkPathExistAndCreate(true)) {
			AppJsonConfig::instance().setCurJsonPath(sOldParaConfigPath);
			LogERROR << "App invaild para config json path:" << sNewParaConfigPath;
			return false;
		}
	}

	if (!initCameraParams(currentRunStatus))
	{
		LogERROR << "App Board[" << boardId() << "] initial camera parameters failed!";
		return false;
	}

	m_runStatus = currentRunStatus;
	if(currentRunStatus == (int)RunStatus::PRODUCT_RUN)
	{
		m_sProductName = RunningInfo::instance().GetProductionInfo().GetCurrentProd();
		m_sProductLot = RunningInfo::instance().GetProductionInfo().GetCurrentLot();
		if (!RunningInfo::instance().GetProductSetting().UpdateCurrentProductSettingFromDB(m_sProductName))
		{
			LogERROR << "App Board[" << boardId() << "] Read " << m_sProductName << " setting from database failed!";
			return false;
		}
	}
	else
    {
		m_sProductName = RunningInfo::instance().GetTestProductionInfo().GetCurrentProd();
		m_sProductLot = RunningInfo::instance().GetTestProductionInfo().GetCurrentLot();
        m_pView->resetResult();
		//自动更新项目参数
		m_mapAutoUpdateItem.clear();
		ptree ptCamGroups;
		string sNodeName = ("UISetting.setup.flawParams-" + to_string(boardId()));
		std::stringstream ss1 = CustomizedJsonConfig::instance().getJsonStream(sNodeName);
		read_json(ss1, ptCamGroups);
		for(const auto &ptGroup:ptCamGroups)
		{
			const string sGroupId = ptGroup.second.get<string>("id");
			const auto &items = ptGroup.second.get_child("params");
			for(const auto &item:items)
			{
				const int item_index = item.second.get<int>("index");
				const string sItemId = item.second.get<string>("id");
				m_mapAutoUpdateItem[item_index] = sItemId;
			}
		}
    }

	RunningInfo::instance().GetRunningData().clearCustomerData();
	LogINFO << "App Board[" << boardId() << "] load product " << m_sProductName << " parameters begin!";
	if(currentRunStatus == (int)RunStatus::PRODUCT_RUN)
	{
		m_iSaveImageType = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting(int(ProductSettingFloatMapper::SAVE_IMAGE_TYPE));
		m_purgeMode = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::PURGE_SIGNAL_TYPE);
		m_runMode = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::RUN_MODE);
	}
	else
	{
		m_iSaveImageType = (const int)RunningInfo::instance().GetTestProductSetting().GetFloatSetting(int(ProductSettingFloatMapper::SAVE_IMAGE_TYPE));
		m_purgeMode = (const int)RunningInfo::instance().GetTestProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::PURGE_SIGNAL_TYPE);
		m_runMode = (const int)RunningInfo::instance().GetTestProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::RUN_MODE);
	}
	LogINFO << "App Board[" << boardId() << "] software status: save image type = " << m_iSaveImageType
	        << ", purge mode = " << m_purgeMode << ", run mode = " << m_runMode;

	stConfigParamsA stParamsA{};
	stConfigParamsB stParamsB{};
	if (!initParamsA(stParamsA, currentRunStatus) || !initParamsB(stParamsB))
	{
		LogERROR << "App Board[" << boardId() << "] failed to initial app params";
		return false;
	}

	const auto category_counts = stParamsB.vecFParams.find("NUM_CATEGORY");
	if (category_counts == stParamsB.vecFParams.end() || !InitDefectMapping(category_counts->second))
	{
		LogERROR << "App Board[" << boardId() << "] failed to initialize defect mapping";
		return false;
	}

	if (!m_pAlgorithm || !m_pAlgorithm->init(stParamsA, stParamsB))
	{
		LogERROR << "App Board[" << boardId() << "] failed to initial agorithm params";
		return false;
	}

	m_parameters_ready = true;
	m_iQRTotalNums = 0;
	m_iQROKNums = 0;
	
	LogINFO << "App Board[" << boardId() << "] load product " << m_sProductName << " parameters end!";
	return true;
}

bool AppWorkflow::imagePreProcess()
{
	// 重载失败后阻止使用部分初始化的算法参数或模型。
	if (!m_parameters_ready)
	{
		return false;
	}

	// extract frame into image in targets of the view
	shared_ptr<View> pView = getView();
	if (pView == nullptr || !pView->isValid() || m_workflowImage.empty())
	{
		return false;
	}

	try
	{
		if(m_workflowImage.channels() == 1)
		{
			cvtColor(m_workflowImage, m_workflowImage, COLOR_GRAY2BGR);
		}
		
		//是否要挂起存图线程
		const bool bIsHangUp =  CustomizedJsonConfig::instance().get<bool>("IS_NEED_HANGUP_IMAGE_SAVE_THREAD_BEFORE_IMAGE_PROCESS");
		if(bIsHangUp)
		{
			m_pSaveImageMultiThread->HangUpSaveThread();
		}

		//单target统计多瑕疵
		const bool bIsEnable =  CustomizedJsonConfig::instance().get<bool>("IS_COUNT_MULTI_DEFECTS_PER_TARGET");
		if(bIsEnable)
		{
			m_mapDefects.clear();
		}
		
		const int numTargets = pView->targetsSize();
		if(m_runMode == (int)RunMode::RUN_DETECT)
		{
			const string sIP = CustomizedJsonConfig::instance().get<string>("CUSTOM_WEB_SERVER_IP");
			const string iPort = CustomizedJsonConfig::instance().get<string>("CUSTOM_WEB_SERVER_PORT");
			std::vector<cv::Mat>().swap(m_vTargeImages);
			string s2dCodeResult = "";
			vector<vector<string>> defectInformations;
			vector<vector<int>> vTotalResultType = m_pAlgorithm->detectAnalyze(m_workflowImage, m_workflowProcessedImage, m_vTargeImages, m_iProductNumber, m_nCaptureImageTimes, s2dCodeResult, defectInformations);
			// 统计QR码成功率， 测试使用
			ptree fParams;
			string sNodeName1 = "PRIVATED_ALGORITHM_FLOAT_PARAMS_CONFIG";
			std::stringstream ss1 = CustomizedJsonConfig::instance().getJsonStream(sNodeName1);
			read_json(ss1, fParams);
			auto iIsQRCheck = fParams.get_optional<int>("IS_CHECK_QR");
			auto iQRBoard = fParams.get_optional<int>("CHECK_NEIDUANQR_BOARD");
			if (1 == iIsQRCheck && iQRBoard == boardId())
			{
				if (s2dCodeResult.empty())
				{
					putText(m_workflowProcessedImage, "NG", Point(m_workflowProcessedImage.cols / 2 - 200, 100), FONT_HERSHEY_SIMPLEX, 3, Scalar(0, 0, 255), 5);
				} else {
					m_iQROKNums++;
					putText(m_workflowProcessedImage, ("OK_" + s2dCodeResult), Point(m_workflowProcessedImage.cols / 2 - 200, 100), FONT_HERSHEY_SIMPLEX, 3, Scalar(0, 255, 0), 5);
				}
				m_iQRTotalNums++;
				LogDEBUG << "App Board[" << boardId() << "-" << m_logicId << "]"
				         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
				         << " QR code detect total number:" << m_iQRTotalNums << ", OK nums: " << m_iQROKNums
				         << ", Result:" << s2dCodeResult;
			}

			try
			{
				cout << "App Board[" << boardId() << "-" << m_logicId << "]"
				     << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
				     << " defectInformations size:" << defectInformations.size() << endl;
				if(defectInformations.size()>0)
				{
					// 合并 UI 明细使用工控机注册类别编号。
					for (auto &detail : defectInformations)
					{
						const int board_result = MapAlgoDefectToBoardResult(std::stoi(detail.at(4)));
						detail.at(4) = std::to_string(GetRegisteredDefectResult(board_result));
						detail.push_back(std::to_string(m_logicId));
					}
					if (!postDefectInformations(sIP, iPort, boardId(), defectInformations))
					{
						LogERROR << "App Board[" << boardId() << "-" << m_logicId << "]"
						         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
						         << " failed to post defect details";
					}
				}	
			}
			catch (const std::exception& e) {
				LogERROR << "App Board[" << boardId() << "-" << m_logicId << "]"
				         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
				         << " " << e.what();
			}

			if(vTotalResultType.size() != numTargets)
			{
				LogERROR << "App Board[" << boardId() << "-" << m_logicId << "]"
				         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
				         << " result no match number of targets";
				return false;
			}
			
			for (int targetIdx = 0; targetIdx != numTargets; targetIdx++)
			{	
				vector<int> &vResult = vTotalResultType[targetIdx];
				for (auto &result : vResult)
				{
					result = MapAlgoDefectToBoardResult(result);
				}
				if(vResult.size() == 0)
				{
					pView->getTarget(targetIdx)->setResult(ClassifierResultConstant::Good);	
				}
				else
				{
					//单target统计多瑕疵
					if(bIsEnable)
					{
						for(const auto& result:vResult)
						{
							m_mapDefects[result]++;
						}
					}
					pView->getTarget(targetIdx)->setResult(vResult[0]);		
				}		
			}

			//自动更新参数
			if(m_runStatus == (int)RunStatus::TEST_RUN)
			{
				int phase = RunningInfo::instance().GetTestProductSetting().getPhase();
				if(m_mapAutoUpdateItem.find(phase) != m_mapAutoUpdateItem.end())
				{
					ProductSetting::PRODUCT_SETTING setting = RunningInfo::instance().GetTestProductSetting().GetSettings();
					for(const auto & param :m_mapAutoUpdateParams)
					{
						setting.float_settings[param.first] = param.second;
						LogINFO << "App Board[" << boardId() << "-" << m_logicId << "]"
						        << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
						        << " auto update " << m_mapAutoUpdateItem[phase] << " param: index = " << param.first
						        << ", value = " << param.second;
					}

					m_mapAutoUpdateParams.clear();
					RunningInfo::instance().GetTestProductSetting().UpdateCurrentProductSetting(setting);
					phase = (int)TestProcessPhase::AUTO_UPDATE_PARAMS_FINISH;
					RunningInfo::instance().GetTestProductSetting().setPhase(phase);
				}		
			}
		}
		else
		{
			for (int targetIdx = 0; targetIdx != numTargets; targetIdx++)
			{
				pView->getTarget(targetIdx)->setResult(ClassifierResultConstant::Good);																
			}	
		}
	}
	catch (const Exception &e)
	{
		LogERROR << "App Board[" << boardId() << "-" << m_logicId << "]"
		         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
		         << " Catch opencv exception: " << e.what();
		return false;
	}
	catch (const exception &e)
	{
		LogERROR << "App Board[" << boardId() << "-" << m_logicId << "]"
		         << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
		         << " Catch standard exception: " << e.what();
		return false;
	}

	return true;
}

bool AppWorkflow::computerVisionProcess()
{
	// app need to write its own code to handle computer vision related process properly
	// this method only works with framework 5.0.0.0 and up
	return true;
}

void AppWorkflow::drawDesignedTargets(const double scale, const int thickness)
{
	if (m_workflowImage.empty() || m_pView == nullptr)
	{
		LogERROR << "App Board[" << boardId() << "] Invalid input iamge";
		return;
	}

	//1、获取结果
	bool bIsOK = true;
	ClassificationResult result = m_pView->getResult();
	if(result != ClassifierResultConstant::Good)
	{
		bIsOK = false;
	}

	//2、绘制图像
	if(m_workflowProcessedImage.empty() || m_runMode == (int)RunMode::RUN_EMPTY)
	{
		m_workflowProcessedImage = m_workflowImage.clone();
	}
	
	const int boardID = boardId();
	const vector<int> vPosX = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_DRAW_TEXT_POS_X");
	if(vPosX.size() <= boardID)
	{
		LogERROR << "App json config: CAMERA_IMAGE_DRAW_TEXT_POS_X";
		return;
	}
	const vector<int> vPosY = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_DRAW_TEXT_POS_Y");
	if(vPosY.size() <= boardID)
	{
		LogERROR << "App json config: CAMERA_IMAGE_DRAW_TEXT_POS_Y";
		return;
	}
	const vector<int> vFontScale = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_DRAW_TEXT_FONT_SCALE");
	if(vFontScale.size() <= boardID)
	{
		LogERROR << "App json config: CAMERA_IMAGE_DRAW_TEXT_FONT_SCALE";
		return;
	}

	const string& sImagePath = CustomizedJsonConfig::instance().get<string>("SAVE_IMAGE_PATH");
	std::string sCurTime = getTime();
    sCurTime.erase(std::remove(sCurTime.begin(), sCurTime.end(), ':'), sCurTime.end());
	Scalar color = bIsOK ? Scalar(0, 255, 0) : Scalar(0, 0, 255);
	string sText = "pic" + to_string(m_nCaptureImageTimes) + "/"  + to_string(m_nTotalCaptureTimes);
	sText += bIsOK ? "-OK": "-NG";
	sText += "-" + to_string(m_iProductNumber);
	if(m_nCaptureImageTimes == (int)CaptureImageTimes::UNKNOWN_TIMES || m_nCaptureImageTimes > m_nTotalCaptureTimes)
	{
		color = Scalar(255, 255, 255);
	}
	putText(m_workflowProcessedImage, sText, Point(vPosX[boardID], vPosY[boardID]), FONT_HERSHEY_SIMPLEX, vFontScale[boardID], color, thickness);

	//3、缩放结果图
	const bool bIsResize =  CustomizedJsonConfig::instance().get<bool>("IS_SAVE_RESIZE_RESULT_IMAGE");
	if(bIsResize)
	{
		resize(m_workflowProcessedImage, m_workflowProcessedImage, cv::Size(0, 0), scale, scale, INTER_NEAREST);
	}
	LogINFO << "App Board[" << boardId() << "-" << m_logicId << "]"
	        << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
	        << " STEP 1, vPosX size: " << vPosX.size() << "vPosY size: " << vPosY.size() << " vFontScale size"
	        << vFontScale.size();

	//4、保存结果图
	if(m_nCaptureImageTimes != (int)CaptureImageTimes::UNKNOWN_TIMES && m_nCaptureImageTimes <= m_nTotalCaptureTimes)
	{
		if(m_pSaveImageMultiThread)
		{
			if(bIsOK && (m_iSaveImageType == (int)SaveImageType::ALL || (int)SaveImageType::BOARD_START + boardID == m_iSaveImageType))
			{
				//1)保存OK原图
				const bool bIsSaveSource =  CustomizedJsonConfig::instance().get<bool>("IS_NEED_SAVE_SOURCE_IMAGE_IN_APP");
				string sCameraName = CustomizedJsonConfig::instance().getVector<string>("CAMERA_NAME")[boardID];
				string sCustomerEnd = "CNT" + to_string(m_iProductNumber) + "-PIC" + to_string(m_nCaptureImageTimes) + "_" + sCameraName;
				if(bIsSaveSource)
				{				
					string sSavePath = sImagePath + "history/good/";
					string sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, string("OK"),m_iProductNumber, boardId(), (int)result, m_nCaptureImageTimes, "original");
					m_pSaveImageMultiThread->AddImageData(m_workflowImage, sSavePath, sFileName);
				}
				
				//2)保存OK结果图
				const bool bIsSave =  CustomizedJsonConfig::instance().get<bool>("IS_NEED_SAVE_OK_RESULT_IMAGE");
				if(bIsSave)
				{
					string sSavePath = sImagePath + "history/resultImage/good/";
					string sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "OK",m_iProductNumber, boardId(), (int)result, m_nCaptureImageTimes);
					m_pSaveImageMultiThread->AddImageData(m_workflowProcessedImage, sSavePath, sFileName, ".jpg");
				}

				//3)保存训练图
			    for (int i = 0; i < (int)m_vTargeImages.size(); ++i)
				{
					string sSavePath = sImagePath + "history/good/";
					string sCustomerStr = (m_vTargeImages.size() == 1) ? "" : ("T" + to_string(i));
					string sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "OK", m_iProductNumber, boardId(), (int)result, m_nCaptureImageTimes, sCustomerStr);
					m_pSaveImageMultiThread->AddImageData(m_vTargeImages.at(i), sSavePath, sFileName, ".png");
				}	
			}	
			else if(!bIsOK && (m_iSaveImageType != (int)SaveImageType::NO && (int)SaveImageType::BOARD_START + boardID != m_iSaveImageType))
			{
				//1)保存NG原图
				const bool bIsSaveSource =  CustomizedJsonConfig::instance().get<bool>("IS_NEED_SAVE_SOURCE_IMAGE_IN_APP");
				string sCameraName = CustomizedJsonConfig::instance().getVector<string>("CAMERA_NAME")[boardID];
				string sCustomerEnd = "CNT" + to_string(m_iProductNumber) + "-PIC" + to_string(m_nCaptureImageTimes) + "_" + sCameraName;
				if(bIsSaveSource)
				{
					string sSavePath = sImagePath + "history/bad/";
					string sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "NG",m_iProductNumber, boardId(), (int)result, m_nCaptureImageTimes, "original");
					m_pSaveImageMultiThread->AddImageData(m_workflowImage, sSavePath, sFileName);
				}

				//2)保存训练图
			    for (int i = 0; i < (int)m_vTargeImages.size(); ++i)
				{
					// 多target时，总结果虽然是bad,但可能有其他target是good，需要保存到good文件夹
					string sSavePath, sCustomerStr, sFileName;
					const auto& targetReuslt = getView()->getTarget(i)->getResult();
					if (targetReuslt == ClassifierResultConstant::Good)
					{
						if (m_iSaveImageType == (int)SaveImageType::ALL) {
							sSavePath = sImagePath + "history/good/";		
							sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "OK", m_iProductNumber, boardId(), (int)targetReuslt, m_nCaptureImageTimes, sCustomerStr);
						}
					} else {
						sSavePath = sImagePath + "history/bad/";
						sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "NG", m_iProductNumber, boardId(), (int)targetReuslt, m_nCaptureImageTimes, sCustomerStr);
					}
					sCustomerStr = (m_vTargeImages.size() == 1) ? "" : ("T" + to_string(i));
					m_pSaveImageMultiThread->AddImageData(m_vTargeImages.at(i), sSavePath, sFileName, ".png");
				}

				//3)保存NG结果图
				string sSavePath = sImagePath + "history/resultImage/bad/";
				string sFileName = getAppFormatImageNameByCurrentTimeXJ(sCurTime, "NG", m_iProductNumber, boardId(), (int)result, m_nCaptureImageTimes);
				m_pSaveImageMultiThread->AddImageData(m_workflowProcessedImage, sSavePath, sFileName, ".jpg");

				//4)走马灯
				m_numNGHistory ++;
				const int num = CustomizedJsonConfig::instance().get<int>("UISetting.operation.historyNg.num");
				m_numNGHistory = m_numNGHistory > num ? 1 : m_numNGHistory;
				string sID = to_string(boardId()) + "-" + to_string(m_numNGHistory);
				RunningInfo::instance().GetRunningData().setCustomerDataByName(sID, sSavePath + sFileName + ".jpg");
			}	
			m_pSaveImageMultiThread->WakeUpSaveThread();//唤醒存图线程
		}
	}

	//5、缩放图像到UI显示结果图
	if(!bIsResize)
	{
		resize(m_workflowProcessedImage, m_workflowProcessedImage, cv::Size(0, 0), scale, scale, INTER_NEAREST);
	}
	LogINFO << "App Board[" << boardId() << "-" << m_logicId << "]"
	        << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
	        << " STEP 2";
	//6.设置结果
	int nCaptureImageTimes = (m_nCaptureImageTimes == (int)CaptureImageTimes::UNKNOWN_TIMES) ? (int)CaptureImageTimes::FIRST_TIMES : m_nCaptureImageTimes;
	AppRunningResult::instance().setCurrentResultMap(m_workflowProcessedImage, result, "CAM" + to_string(boardID),  nCaptureImageTimes);
	LogINFO << "App Board[" << boardId() << "-" << m_logicId << "]"
	        << (m_nCaptureImageTimes > 0 ? " Cap" + std::to_string(m_nCaptureImageTimes) : std::string())
	        << " STEP 3";
}

bool AppWorkflow::postDefectInformations(string ip, string port, int camStn, vector<vector<string>> defectInformations)
{
	boost::asio::io_context ioContext;
	boost::asio::ip::tcp::resolver resolver(ioContext);
	boost::asio::ip::tcp::socket socket(ioContext);
	auto endpoints = resolver.resolve(ip, port);
	// auto endpoints = resolver.resolve("192.168.1.30", "9010");
	
	boost::property_tree::ptree root;
	boost::property_tree::ptree children;
	for(int i=0;i<defectInformations.size();i++)
	{
		boost::property_tree::ptree children2;
		for(int j=0;j<defectInformations[i].size();j++)
		{
			boost::property_tree::ptree item;
			item.put("", defectInformations[i][j]);
            children2.push_back(std::make_pair("", item));
		}
		children.push_back(make_pair("", children2));
	}
	root.add_child("defectInformations", children);
	std::stringstream ss;
	boost::property_tree::json_parser::write_json(ss, root);
	std::string jsonString = ss.str();
	LogINFO << "App postDefectInformations data: " << jsonString;
	boost::beast::http::request<boost::beast::http::string_body> req{boost::beast::http::verb::post, "/colect_defects_informations", 11};
	req.set(boost::beast::http::field::host, ip);
	req.set(boost::beast::http::field::content_type, "application/json");
	req.body() = jsonString;
	req.prepare_payload();

	const int timeout = CustomizedJsonConfig::instance().get<int>("POST_DEFECT_INFORMATIONS_TIMEOUT_MS");
	boost::beast::flat_buffer buffer;
	boost::beast::http::response<boost::beast::http::string_body> res;
	boost::system::error_code request_error;
	boost::asio::steady_timer timer(ioContext, std::chrono::milliseconds(timeout));
	timer.async_wait([&](const boost::system::error_code &error)
	{
		if (!error)
		{
			boost::system::error_code close_error;
			socket.close(close_error);
			if (close_error)
			{
				LogERROR << "App Board[" << camStn << "] close defect connection: " << close_error.message();
			}
		}
	});
	const auto finish = [&](const boost::system::error_code &error)
	{
		request_error = error;
		boost::system::error_code cancel_error;
		const auto cancelled = timer.cancel(cancel_error);
		if (cancel_error)
		{
			LogERROR << "App Board[" << camStn << "] cancel defect request timer: " << cancel_error.message();
		}
		if (cancelled == 0 && !request_error && !socket.is_open())
		{
			request_error = boost::asio::error::timed_out;
		}
	};
	// 同一个连接完成连接、写请求、读响应，避免明细在连接前被发送。
	boost::asio::async_connect(socket, endpoints.begin(), endpoints.end(),
		[&](const beast::error_code &error, boost::asio::ip::tcp::resolver::iterator)
		{
			if (error)
			{
				finish(error);
				return;
			}
			boost::beast::http::async_write(socket, req, [&](const beast::error_code &write_error, std::size_t)
			{
				if (write_error)
				{
					finish(write_error);
					return;
				}
				boost::beast::http::async_read(socket, buffer, res,
					[&](const beast::error_code &read_error, std::size_t) { finish(read_error); });
			});
		});
	const auto completed = ioContext.run();
	if (completed == 0 || request_error || res.result_int() != 200)
	{
		LogERROR << "App Board[" << camStn << "] defect request: " << request_error.message()
		         << ", HTTP " << res.result_int();
		return false;
	}

	boost::property_tree::ptree pt;
	std::istringstream is(res.body());
	boost::property_tree::read_json(is, pt);
	return pt.get<bool>("data");
}

