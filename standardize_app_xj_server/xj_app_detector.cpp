#include "xj_app_detector.h"
#include "xj_app_io_manager.h"
#include "xj_app_tracker.h"
#include "xj_app_data.h"
#include "xj_app_running_result.h"

#include "customized_json_config.h"
#include "running_status.h"
#include "classifier_result.h"

using namespace std;
using namespace boost::property_tree;

AppDetector::AppDetector(const std::shared_ptr<AppDetectorConfig> &pConfig, const std::shared_ptr<BaseTracker> &pTracker,
		const std::shared_ptr<Board> &pBoard) : BaseDetector(pConfig, pTracker, pBoard), m_iCaptureTimes(0), m_iTotalCaptureTimes(0)
{
		initWorkflows<AppWorkflow>();
		// set expose target result flag here if defined
		pConfig->exposeTargetResults(true);
		const auto logicIds = CustomizedJsonConfig::instance().getVector<int>("BOARD_APP_TO_LOGIC");
		m_iLogicId = logicIds.at(pBoard->boardId());
		m_iTotalCaptureTimes  = CustomizedJsonConfig::instance().getVector<int>("PRIVATED_ALGORITHM_VECTOR_FLOAT_PARAMS_CONFIG.CAMERA_TOTAL_IMAGES").at(m_iLogicId);
}

bool AppDetector::createBoardTrackingHistory(const int plcDistance)
{
	if (m_pTracker == nullptr || m_pBoard == nullptr)
	{
		return false;
	}

	if (!m_pTracker->getHistory(m_pBoard->boardId()))
	{
		m_pTracker->setHistory(m_pBoard->boardId(), make_shared<AppTrackingHistory>(plcDistance));
	}
	m_pTrackingHistory = dynamic_pointer_cast<AppTrackingHistory>(m_pTracker->getHistory(m_pBoard->boardId()));

	return true;
}

bool AppDetector::addToTrackingHistory()
{
	if (m_pBoard == nullptr)
	{
		return false;
	}

	shared_ptr<AppTrackingObject> pObject = make_shared<AppTrackingObject>();
	pObject->setBoard(m_pBoard);
	m_pTrackingHistory->addToTrackingHistory(pObject);
	return true;
}

bool AppDetector::decideToSave(const cv::Mat &img, const ClassificationResult result, const std::string &imgName)
{
	//不需要在框架存图
	return true;
}

//获取强制信号
int AppDetector::getSignalByPurgeMode(const bool bIsResultOK)
{
	int resultSiganal = (int)PLCSinal::OK;
	switch(m_purgeMode)
	{
		case int(PurgeMode::NORMAL):
			resultSiganal = bIsResultOK ? (int)PLCSinal::OK : (int)PLCSinal::NG;
			break;
		case int(PurgeMode::ALL_OK):
			resultSiganal = (int)PLCSinal::OK;
			break;
		case int(PurgeMode::ALL_NG):
			resultSiganal = (int)PLCSinal::NG;
			break;
		case int(PurgeMode::OK_NG):
			// resultSiganal = (productCount() - 1)%2 ?  (int)PLCSinal::OK : (int)PLCSinal::NG;
			resultSiganal = (m_iPlcProductNumber - 1)%2 ?  (int)PLCSinal::OK : (int)PLCSinal::NG;
			break;
		default:
			resultSiganal = (int)PLCSinal::NG;
			break;
	}
	return resultSiganal;
}

//往PLC发送剔除信号
bool AppDetector::sendResultSignalToPLC(const bool bIsResultOK, const std::vector<ClassificationResult>& vDefectResults)
{
	//mock视频默认不发信号，如果要发信号，可以在配置文件开启
	if (m_pBoard->getViewCamera(0)->deviceName().substr(0, 4) == "Mock")
	{
		const bool bIsSend = CustomizedJsonConfig::instance().get<bool>("IS_ENABLE_SEND_SIGNAL_IN_MOCK_VIDEO");
		if(!bIsSend)
		{
			return true;
		}
	}

	std::shared_ptr<AppTimer> timer = make_shared<AppTimer>();
	timer->reset();
	
	const int boardID = m_pBoard->boardId();
	const bool bIsUseIoCard = CustomizedJsonConfig::instance().get<bool>("IS_USE_IO_CARD");
	const bool bIsSendProdNo = CustomizedJsonConfig::instance().get<bool>("IS_SEND_PROD_NO");
	const bool bIsUiCombineSignal = CustomizedJsonConfig::instance().get<bool>("IS_UI_COMBINE_RESULT_SIGNAL");
	const bool bIsUseMergeServer = CustomizedJsonConfig::instance().get<bool>("IS_USE_MERGE_SERVER");
	const int purgeSignal = getSignalByPurgeMode(bIsResultOK);
	const int iOKData = CustomizedJsonConfig::instance().get<int>("PLC_MODBUS_TCP_OK_RESULT_VALUE");//OK信号数值
	const int iNGData = CustomizedJsonConfig::instance().get<int>("PLC_MODBUS_TCP_NG_RESULT_VALUE");//NG信号数值
	const int iResultData = (purgeSignal == (int)PLCSinal::OK) ? iOKData : iNGData;//发送数据

	// 如果由UI合并剔除信号，最后经 merge_server 发送合并信号
	if (bIsUiCombineSignal && bIsUseMergeServer)
	{
		// 往合并UI发送检测结果数据
		string sIPU = CustomizedJsonConfig::instance().get<string>("PRIVATED_ALGORITHM_STRING_PARAMS_CONFIG.IPU");
		const string sIPC = sIPU.substr(sIPU.find_first_of("0123456789"), 1);
		// 初始化自定义 web server
		const string sIP = CustomizedJsonConfig::instance().get<string>("CUSTOM_WEB_SERVER_IP");
		const int iPort = CustomizedJsonConfig::instance().get<int>("CUSTOM_WEB_SERVER_PORT");
		// m_pCustomWebServer = std::make_shared<AppCustomizedWebServer>(sIP, iPort);
		AppCustomizedWebServer customWebServer = AppCustomizedWebServer(sIP, iPort);
		bool b_isValided = customWebServer.isVailded();
		if (!b_isValided)
		{
			LogERROR << "extern: Board[" << boardID << "] init customized web server failed!";
		}

		if (customWebServer.postResultData(sIPC, boardID, m_iLogicId, m_iPlcProductNumber, iResultData, m_bIsMesSendData, vDefectResults))
		{
			LogINFO << "extern: Board[" << boardID << "] custom webserver post result data sucessful!";
		}
		else
		{
			LogERROR << "extern: Board[" << boardID << "] custom webserver post result data failed!";
			return false;
		}
	}
	else  // 通用模式：单个board发送结果信号，由PLC自行合并
	{
		if(bIsUseIoCard)
			{
				const vector<int> vAddress = CustomizedJsonConfig::instance().getVector<int>("IO_CARD_CAMERA_RESULT_BIT_ADDRESS");//发送结果信号IO点位
				const int signalTime = CustomizedJsonConfig::instance().get<int>("IO_CARD_SIGNAL_TIME_MS");//信号持续时间
				const int channel = 0;//通道： 0-对应0-7点, 1-对应8-15点
				const int address = vAddress[boardID];//io点(数值：0-7)
				if (address < 0)
				{
					LogWARNING << "extern: Board[" << boardID << "] IO result address is not configured";
					return true;
				}
				if(purgeSignal == (int)PLCSinal::OK)
				{
					dynamic_pointer_cast<AppIoManagerIOCard>(ioManager())->writeBit(channel, address, iOKData);  // 设置成OK时的电平，一般为1高电平
					std::this_thread::sleep_for(std::chrono::milliseconds(signalTime));
					dynamic_pointer_cast<AppIoManagerIOCard>(ioManager())->writeBit(channel, address, iNGData);  // 随后设置成NG时的电平，一般为0低电平
					LogDEBUG << "extern: Board[" << boardID << "] send ok result signal to IO bit address: " << address;
			}
		}
		else
		{
			const vector<int> vAddress = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_RESULT_REGISTER_ADDRESS");//发送结果信号PLC寄存器地址
			const int address = vAddress[boardID];//PLC寄存器器地址（根据实际信号分配填写）
			if (address < 0)
			{
				LogWARNING << "extern: Board[" << boardID << "] PLC result address is not configured";
				return true;
			}
			if(!dynamic_pointer_cast<AppIoManagerPLC>(ioManager())->writeRegister(address, iResultData))
			{
				LogERROR << "extern: Board[" << boardID << "] failed to send result data:" << iResultData << " to PLC register address:" << address;
				const double t1 = timer->elapsed();
				LogDEBUG << "extern: Board[" << boardID << "] Time: send result signal to plc time cost " << t1  << " seconds";
				return false;
			}
			string sPrintMessage = "";
			if (bIsSendProdNo)
			{
				const vector<int> vProdNoAddress = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_WRITE_PRODCOUNT_REGISTER_ADDRESS"); // 发送剔除产品编号的寄存器地址
				const int iProdNoAddress = vProdNoAddress.at(m_iLogicId);
				if (iProdNoAddress < 0)
				{
					LogWARNING << "extern: Board[" << boardID << "] PLC product number address is not configured";
					return true;
				}
				if(!dynamic_pointer_cast<AppIoManagerPLC>(ioManager())->writeRegister(iProdNoAddress, m_iPlcProductNumber))
				{
					LogERROR << "extern: Board[" << boardID << "] failed to send prod no. data:" << m_iPlcProductNumber << " to PLC register address:" << iProdNoAddress;
					const double t1 = timer->elapsed();
					LogDEBUG << "extern: Board[" << boardID << "] Time: send result signal to plc time cost " << t1  << " seconds";
					return false;
				}
				sPrintMessage = ", send prod no data:" + to_string(m_iPlcProductNumber) + " to PLC register address:" + to_string(iProdNoAddress);
			}
			LogINFO << "extern: Board[" << boardID << "] send " << (purgeSignal == (int)PLCSinal::OK ? "ok" : "ng") << " result data:" << iResultData << " to PLC register address:" << address << sPrintMessage;
		}
	}

	const double t1 = timer->elapsed();
	LogDEBUG << "extern: Board[" << boardID << "] Time: send result signal to plc time cost " << t1  << " seconds";

	return true;
}

bool AppDetector::recordProductResultData(const std::vector<ClassificationResult>& vDefectResults)
{
	const int boardID = m_pBoard->boardId();
	const int iRecentResultNum = CustomizedJsonConfig::instance().get<int>("RECENT_RESULT_NUMBER");
	const bool bIsUseIoCard = CustomizedJsonConfig::instance().get<bool>("IS_USE_IO_CARD");
	const bool bIsMockCamera = (m_pBoard->getViewCamera(0)->deviceName().substr(0, 4) == "Mock");

	std::shared_ptr<AppTimer> timer = make_shared<AppTimer>();
	timer->reset();
	if (iRecentResultNum > 0)
	{
		// 记录最近的结果
		if ((int)m_vRecentResults.size() >= iRecentResultNum)
		{
			m_vRecentResults.erase(m_vRecentResults.begin());
			m_vRecentResults.emplace_back(vDefectResults);
			std::vector<ClassificationResult> defects;
			getContinuousDefects(defects);
			AppRunningResult::instance().addContinuousDefects(defects);
		}
		else
		{
			m_vRecentResults.emplace_back(vDefectResults);
		}
	}

	// 瑕疵品需记录到db.defect表格中
	const int iProductCount = getRealProductCount();
	string product = RunningInfo::instance().GetProductionInfo().GetCurrentProd();
	string lot = RunningInfo::instance().GetProductionInfo().GetCurrentLot();
	if (0 != vDefectResults.size())
	{
		thread record_data_thread([=]() {
			std::shared_ptr<AppTimer> timer1 = make_shared<AppTimer>();
			AppRunningResult::instance().recordDefectData(product, boardID, lot, iProductCount, vDefectResults);
			const double t = timer1->elapsed();
			LogDEBUG << "extern: Board[" << boardID << "] Time: record defect data time cost " << t  << " seconds";
		});
		record_data_thread.detach();
	}

	const double t1 = timer->elapsed();
	LogDEBUG << "extern: Board[" << boardID << "] Time: record product result data time cost " << t1  << " seconds";

	return true;
}

bool AppDetector::purgeBoardResult(const std::vector<std::vector<ClassificationResult>> &result, const bool needCalculateResult)
{
	bool ret = true;
	if(m_iCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES)
	{
		m_vTotalResult.clear();
	}

	//step0:merge all target result
	const bool bIsEnable =  CustomizedJsonConfig::instance().get<bool>("IS_COUNT_MULTI_DEFECTS_PER_TARGET");
	if(!bIsEnable)
	{
		const int viewNum = result.size();
		for(int i = 0; i != viewNum; ++ i)
		{		
			const int targetNum = result[i].size();
			for(int j = 0; j != targetNum; ++j)
			{
				//m_vTotalResult.emplace_back(convertDefectType(result[i][j]));
				m_vTotalResult.emplace_back(result[i][j]);
			}
		}
	}
	else//单target统计多瑕疵
	{
		const map<int, int> &mapDefects = dynamic_pointer_cast<AppWorkflow>(m_workflows[0])->getDefects();
		for(const auto &iter : mapDefects)
		{
			//m_vTotalResult.emplace_back(convertDefectType(iter.first));
			m_vTotalResult.emplace_back(iter.first);
		}

		if(m_vTotalResult.size() == 0)
		{
			m_vTotalResult.emplace_back((int)ClassifierResultConstant::Good);
		}
	}

	if(m_iCaptureTimes == m_iTotalCaptureTimes)
	{
		//step1: send data to UI
		if(needCalculateResult)
		{
			const int boardID = m_pBoard->boardId();
			RunningInfo::instance().GetRunningData().ProcessClassifyResult(boardID, m_vTotalResult, productCount());
		}

		// vector中只留下Defect Result
		m_vTotalResult.erase(std::remove(m_vTotalResult.begin(), m_vTotalResult.end(), (int)ClassifierResultConstant::Good), m_vTotalResult.end());
		bool bIsOK = (0 == m_vTotalResult.size());

		// 记录生产信息
		recordProductResultData(m_vTotalResult);	
		//step3:send signal to PLC
		ret = sendResultSignalToPLC(bIsOK, m_vTotalResult);

		m_vTotalResult.clear();
	}
	else if(m_iCaptureTimes == (int)CaptureImageTimes::UNKNOWN_TIMES)
	{
		ret = sendResultSignalToPLC(false);
	}

	return ret;
}

//参数重置
bool AppDetector::reconfigParameters(const int currentRunStatus)
{
	if(currentRunStatus == (int)RunStatus::PRODUCT_RUN)
	{
		m_runMode = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::RUN_MODE);
		const bool bIsUseIoCard = CustomizedJsonConfig::instance().get<bool>("IS_USE_IO_CARD");
		if(!bIsUseIoCard)
		{
			const bool bIsSend = CustomizedJsonConfig::instance().get<bool>("IS_ENABLE_SEND_SIGNAL_IN_MOCK_VIDEO");
			if(bIsSend)
			{
				setPlcParameters();
			}
			
		}
	}
	else
	{
		m_runMode = (const int)RunningInfo::instance().GetTestProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::RUN_MODE);
	}
	
	m_purgeMode = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::PURGE_SIGNAL_TYPE);
	const bool bIsMesEnable = CustomizedJsonConfig::instance().get<bool>("IS_USE_MES_SYSTEM");
	const bool bIsMockCamera = (m_pBoard->getViewCamera(0)->deviceName().substr(0, 4) == "Mock");
	// m_bIsMesSendData = (bIsMesEnable && !bIsMockCamera) && (int(PurgeMode::NORMAL) == m_purgeMode && (int)RunStatus::PRODUCT_RUN == currentRunStatus);
	// 取消剔除模式为'正常剔除'才发送MES数据的限制
	m_bIsMesSendData = (bIsMesEnable && !bIsMockCamera) && ((int)RunStatus::PRODUCT_RUN == currentRunStatus);

	for(const auto &iter : m_workflows)
	{
		if(!dynamic_pointer_cast<AppWorkflow>(iter)->reconfigParameters(currentRunStatus))
		{
			return false;
		}
		dynamic_pointer_cast<AppWorkflow>(iter)->setCaptureImageTimes((int)CaptureImageTimes::UNKNOWN_TIMES);
	}

	return true;
}

void AppDetector::setImageSave(const shared_ptr<MultiThreadImageSaveBase> &pSave)
{
	for (const auto &itr : m_workflows)
	{
        dynamic_pointer_cast<AppWorkflow>(itr)->setImageSave(pSave);
	}
}

void AppDetector::setPlcParameters()
{
	const int boardID = m_pBoard->boardId();
	if(boardID != 0)
	{
		return;
	}

	ptree params;
	string sNodeName = ("UISetting.setup.plcParams");
	std::stringstream ss = CustomizedJsonConfig::instance().getJsonStream(sNodeName);
	read_json(ss, params);
	for(const auto &param:params)
	{
		if(!param.second.get_child_optional("index") || !param.second.get_child_optional("id"))
		{
			LogERROR << "UISetting.setup.plcParams sub params is less";
			continue;
		}

		const int index = param.second.get<float>("index");
		const string sId = param.second.get<string>("id");
		if(param.second.get_child_optional("address"))
		{
			const int address = param.second.get<float>("address");
			const int value = (const int)RunningInfo::instance().GetProductSetting().GetFloatSetting(index);
			dynamic_pointer_cast<AppIoManagerPLC>(ioManager())->writeRegister(address, value);
		}
	}
}

int AppDetector::getProductCountSequence()
{
	// step1: 当 m_iPreProductCount < 0 代表软件刚启动, 则本次无法判断
	if (m_iPreProductCount < 0)
	{
		return (int)ProdCountSequence::UNKNOWN;
	}

	// step2: 清机后运行的第一个产品，这种情况不做判断
	const int iCurrentProductCount = getRealProductCount();
	const int boardID = m_pBoard->boardId(); // wuboshun
	LogDEBUG << "Board[" << boardID << "] iCurrentProductCount: " << iCurrentProductCount << ", m_iPreProductCount: " << m_iPreProductCount;  // wuboshun
	if (m_iPreProductCount > iCurrentProductCount || 1 >= iCurrentProductCount)
	{
		return (int)ProdCountSequence::UNKNOWN;
	}

	// step3: 判断
	const int iDelta = iCurrentProductCount - m_iPreProductCount;
	if (0 == iDelta)
	{
		return (int)ProdCountSequence::SAME;
	}
	else if (1 == iDelta)
	{
		return (int)ProdCountSequence::ADJANCENT;
	}
	else if (iDelta >= 2)
	{
		return (int)ProdCountSequence::JUMP;
	}
	else
	{
		return (int)ProdCountSequence::UNKNOWN;
	}

	return (int)ProdCountSequence::UNKNOWN;
}

void AppDetector::setCaptueImageTimesBySignal()
{
	const int boardID = m_pBoard->boardId();
	const int iSequence = getProductCountSequence();
	if(m_iTotalCaptureTimes > 1) // 大于一次拍照
	{
		LogDEBUG << "Board[" << boardID << "] m_iCaptureTimes: " << m_iCaptureTimes << ", iSequence: " << (int)iSequence;  // wuboshun
		if(m_iCaptureTimes == (int)CaptureImageTimes::UNKNOWN_TIMES || m_iCaptureTimes == m_iTotalCaptureTimes)
		{
			int value = 0;
			const int address = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_INPUT_REGISTER_ADDRESS").at(m_iLogicId);
			bool bRet = dynamic_pointer_cast<AppIoManagerPLC>(ioManager())->readRegister(address, value);
			LogINFO << "extern: Board[" << boardID << "] read input data for first image capture signal:" << value << " from PLC register address:" << address << ", sequence: " << iSequence << ", return:" << bRet;
			LogDEBUG << "Board[" << boardID << "] bRet: " << bRet << ", value: " << value;  // wuboshun
			if(bRet && value == 1 && ((int)ProdCountSequence::UNKNOWN == iSequence || (int)ProdCountSequence::ADJANCENT == iSequence))
			{
				LogINFO << "extern: Board[" << boardID << "] read input data for first image capture signal:" << value << " from PLC register address:" << address;
				m_iCaptureTimes = (int)CaptureImageTimes::FIRST_TIMES;
			}
			else
			{
				m_iCaptureTimes = (int)CaptureImageTimes::UNKNOWN_TIMES;
				LogERROR << "extern: Board[" << boardID << "] maybe first capture times but not! capture signal:" << value;
			}
		}
		else if(m_iCaptureTimes == (int)CaptureImageTimes::FIRST_TIMES && m_iCaptureTimes < m_iTotalCaptureTimes 
				&& ((int)ProdCountSequence::UNKNOWN == iSequence || (int)ProdCountSequence::SAME == iSequence))
		{
			m_iCaptureTimes = (int)CaptureImageTimes::SECOND_TIMES;
		}
		else if(m_iCaptureTimes == (int)CaptureImageTimes::SECOND_TIMES && m_iCaptureTimes < m_iTotalCaptureTimes 
				&& ((int)ProdCountSequence::UNKNOWN == iSequence || (int)ProdCountSequence::SAME == iSequence))
		{
			m_iCaptureTimes = (int)CaptureImageTimes::THIRD_TIMES;
		}
		else
		{
			m_iCaptureTimes = (int)CaptureImageTimes::UNKNOWN_TIMES;
			LogERROR << "extern: Board[" << boardID << "] maybe second or third capture times but not!";
		}
	}
	else
	{
		m_iCaptureTimes = (int)CaptureImageTimes::FIRST_TIMES;
	}

	for (const auto &itr : m_workflows)
	{
		dynamic_pointer_cast<AppWorkflow>(itr)->setCaptureImageTimes(m_iCaptureTimes);
	}
}

bool AppDetector::setCaptureSequence(const int captureTimes)
{
	if (captureTimes != (int)CaptureImageTimes::FIRST_TIMES &&
		(m_captureProductNumber != m_iPlcProductNumber || m_captureLogicId != m_iLogicId ||
		 m_iCaptureTimes < (int)CaptureImageTimes::FIRST_TIMES || captureTimes != m_iCaptureTimes + 1))
	{
		m_iCaptureTimes = (int)CaptureImageTimes::UNKNOWN_TIMES;
		return false;
	}
	m_captureProductNumber = m_iPlcProductNumber;
	m_captureLogicId = m_iLogicId;
	m_iCaptureTimes = captureTimes;
	for (const auto &workflow : m_workflows)
	{
		dynamic_pointer_cast<AppWorkflow>(workflow)->setCaptureImageTimes(captureTimes);
	}
	return true;
}

bool AppDetector::updateSurfaceContext()
{
	auto &config = CustomizedJsonConfig::instance();
	const int boardId = m_pBoard->boardId();
	const int defaultLogicId = config.getVector<int>("BOARD_APP_TO_LOGIC").at(boardId);
	const auto addresses = config.getVector<int>("PLC_MODBUS_TCP_SURFACE_TYPE_REGISTER_ADDRESS");
	const int address = addresses.at(defaultLogicId);
	int surface = 0;
	auto plc = dynamic_pointer_cast<AppIoManagerPLC>(ioManager());
	if (!plc || address < 0 || !plc->readRegister(address, surface))
	{
		return false;
	}
	// A cleared surface register is normal for subsequent captures of the same face.
	if (surface == 0)
	{
		return m_hasSurfaceContext && m_iCaptureTimes > 0 && m_iCaptureTimes < m_iTotalCaptureTimes;
	}
	if (surface < 1 || surface > 3)
	{
		return false;
	}
	const int logicId = defaultLogicId + surface - 1;
	const int total = config.getVector<int>("PRIVATED_ALGORITHM_VECTOR_FLOAT_PARAMS_CONFIG.CAMERA_TOTAL_IMAGES").at(logicId);
	if (!plc->writeRegister(address, 0))
	{
		return false;
	}
	m_hasSurfaceContext = true;
	m_iLogicId = logicId;
	m_iTotalCaptureTimes = total;
	for (const auto &workflow : m_workflows)
	{
		auto appWorkflow = dynamic_pointer_cast<AppWorkflow>(workflow);
		appWorkflow->setTotalCaptureTimes(total);
		appWorkflow->setLogicContext(logicId);
	}
	return true;
}

void AppDetector::setCaptueImageTimesByProductCount()
{
	if(m_iCaptureTimes < m_iTotalCaptureTimes)
	{
		m_iCaptureTimes++;
	}
	else
	{
		m_iCaptureTimes  = (int)CaptureImageTimes::FIRST_TIMES;
	}

	for (const auto &itr : m_workflows)
	{
		dynamic_pointer_cast<AppWorkflow>(itr)->setCaptureImageTimes(m_iCaptureTimes);
	}

}

void AppDetector::updateProductCountofWorkflow()
{
	for (const auto &itr : m_workflows)
	{
		dynamic_pointer_cast<AppWorkflow>(itr)->setProductNumber(productCount());
	}
}

void AppDetector::updateProductCountofWorkflow(const int iProductCount)
{
	m_iPlcProductNumber = iProductCount;
	for (const auto &itr : m_workflows)
	{
		dynamic_pointer_cast<AppWorkflow>(itr)->setProductNumber(iProductCount);
	}
}

int AppDetector::getRealProductCount()
{
	int iResult = 0;
	const bool bIsUseIoCard = CustomizedJsonConfig::instance().get<bool>("IS_USE_IO_CARD");
	if (m_pBoard->getViewCamera(0)->deviceName().substr(0, 4) == "Mock" || bIsUseIoCard)
	{
		iResult = productCount();
	}
	else
	{
		iResult = m_iPlcProductNumber;
	}
	return iResult;
}

void AppDetector::autoUpdatePreProductCount()
{
	m_iPreProductCount = getRealProductCount();
}

bool AppDetector::getContinuousDefects(std::vector<ClassificationResult>& defects)
{
	// 如果中间存在OK产品，则不属于连续瑕疵
	auto iter = find(m_vRecentResults.begin(), m_vRecentResults.end(), vector<ClassificationResult>());
	if (m_vRecentResults.end() != iter)
	{
		defects.clear();
		m_vRecentResults.erase(m_vRecentResults.begin(), iter);
		return true;
	}
	auto firstItem = m_vRecentResults.at(0);
	firstItem.erase(std::unique(firstItem.begin(), firstItem.end()), firstItem.end());
	vector<bool> bIsContinuousDefect((int)firstItem.size(), true);
	for (int i = 0; i < (int)firstItem.size(); ++i)
	{
		for (int j = 1; j < (int)m_vRecentResults.size(); ++j)
		{
			if (m_vRecentResults.at(j).end() == find(m_vRecentResults.at(j).begin(), m_vRecentResults.at(j).end(), firstItem.at(i)))
			{
				bIsContinuousDefect.at(i) = false;
				break;
			}
		}
	}

	for (int k = 0; k < (int)bIsContinuousDefect.size(); ++k)
	{
		if (bIsContinuousDefect.at(k))
		{
			defects.emplace_back(firstItem.at(k));
		}
	}

	// 如果有连续瑕疵出现，则重新开始记录，防止太多连续瑕疵导致弹窗关不掉
	if ((int)defects.size() > 0)
	{
		m_vRecentResults.clear();
		m_vRecentResults.shrink_to_fit();
	}

	return true;
}

bool AppDetector::sendProductCountToMergeServer(int boardProductCount)
{
	try
	{
		string sIPU = CustomizedJsonConfig::instance().get<string>("PRIVATED_ALGORITHM_STRING_PARAMS_CONFIG.IPU");
		const string sIPC = sIPU.substr(sIPU.find_first_of("0123456789"), 1);
		// 初始化自定义 web server
		const string sIP = CustomizedJsonConfig::instance().get<string>("CUSTOM_WEB_SERVER_IP");
		const string iPort = CustomizedJsonConfig::instance().get<string>("CUSTOM_WEB_SERVER_PORT");
		boost::asio::io_context ioContext;
		boost::asio::ip::tcp::resolver resolver(ioContext);
		boost::asio::ip::tcp::socket socket(ioContext);
		auto endpoints = resolver.resolve(sIP, iPort);
		// boost::asio::connect(socket, endpoints);
		boost::property_tree::ptree root;
		root.put("IPC", sIPC);
		root.put("board", m_pBoard->boardId());
		root.put("logicId", m_iLogicId);
		root.put("productCount", boardProductCount);
		root.put("captureImageTime", m_iCaptureTimes);
		std::stringstream ss;
		boost::property_tree::json_parser::write_json(ss, root);
		std::string jsonString = ss.str();
		boost::beast::http::request<boost::beast::http::string_body> req{boost::beast::http::verb::post, "/colect_productcount", 11};
		req.set(boost::beast::http::field::host, sIP);
		req.set(boost::beast::http::field::content_type, "application/json");
		req.body() = jsonString;
		req.prepare_payload();

		boost::beast::flat_buffer buffer;
		boost::beast::http::response<boost::beast::http::string_body> res;
		boost::asio::steady_timer timer(ioContext, std::chrono::milliseconds(100));
		timer.async_wait([&](const boost::system::error_code& ec) {
			if (!ec)
			{
				boost::system::error_code ignored;
				socket.close(ignored);
			}
		});
		boost::system::error_code requestError;
		boost::asio::async_connect(socket, endpoints.begin(), endpoints.end(),
			[&](const beast::error_code& ec, boost::asio::ip::tcp::resolver::iterator) {
				if (ec)
				{
					requestError = ec;
					timer.cancel();
					return;
				}
				boost::beast::http::async_write(socket, req, [&](const beast::error_code& writeError, std::size_t) {
					if (writeError)
					{
						requestError = writeError;
						timer.cancel();
						return;
					}
					boost::beast::http::async_read(socket, buffer, res, [&](const beast::error_code& readError, std::size_t) {
						requestError = readError;
						timer.cancel();
					});
				});
			});
		ioContext.run();
		if (requestError || res.result_int() != 200)
		{
			return false;
		}
		boost::property_tree::ptree pt;
		std::istringstream is(res.body());
		boost::property_tree::read_json(is, pt);
		return pt.get<bool>("data");
	}
	catch (std::exception const& e)
	{
		LogERROR << "extern: Board[" << m_pBoard->boardId() << "] custom webserver error, return: " << e.what();
		return false;
	}
}
