#include "xj_app_server.h"
#include "xj_app_tracker.h"
#include "xj_app_data.h"
#include "xj_app_database.h"
#include "xj_app_io_manager.h"
#include "xj_app_running_result.h"

#include "haikang_camera.h"
#include "haikang_camera_config.h"
#ifdef EURESYS
#include "euresys_itek_camera.h"
#include "euresys_itek_camera_config.h"
#endif

#include "itek_camera.h"
#include "itek_camera_config.h"

#include "mock_camera.h"
#include "mock_camera_config.h"
#include "running_status.h"
#include "shared_utils.h"
#include "timer_utils.hpp"

#include "customized_json_config.h"
#include "xj_app_json_config.h"

#include <boost/foreach.hpp>
#include <algorithm>
#include <thread>
#include <chrono>

#define DATABASE_ELAPSE_MINUTE 60     // the minutes to update report in database

using namespace boost::property_tree;
using namespace std;
using namespace cv;


atomic_bool XJAppServer::m_bIsStop(false);
mutex XJAppServer::m_productNameMutex;

XJAppServer::XJAppServer(const std::shared_ptr<CameraManager> &pCameraManager, const int plcDistance) : m_pCameraManager(pCameraManager),
																										m_pIoManager(nullptr),
																										m_pSaveImageMultiThread(nullptr),
                                                                                                        m_pProductLine(nullptr),
                                                                                                        m_iPlcDistance(plcDistance),
                                                                                                        m_sProductName(RunningInfo::instance().GetProductionInfo().GetCurrentProd())
{
	m_pDetectors.clear();
	m_cameras.clear();
}

XJAppServer::DetectorRunStatus::Status XJAppServer::DetectorRunStatus::getStatus()
{
	int runStatus = RunningInfo::instance().GetProductionInfo().GetRunStatus();
	int testStatus = RunningInfo::instance().GetTestProductionInfo().GetTestStatus();
	int triggerCameraImageStatus = RunningInfo::instance().GetTestProductionInfo().GetTriggerCameraImageStatus();

	if (runStatus == 1)
	{
		return XJAppServer::DetectorRunStatus::Status::PRODUCT_RUN;
	}

	if (testStatus == 1)
	{
		return XJAppServer::DetectorRunStatus::Status::TEST_RUN;
	}

	if (triggerCameraImageStatus == 1)
	{
		return XJAppServer::DetectorRunStatus::Status::TEST_RUN_WITH_CAMERA;
	}

	return XJAppServer::DetectorRunStatus::Status::NOT_RUN;
}

bool XJAppServer::initXJApp(std::shared_ptr<BaseIoManager> &pPlcManager)
{
	m_pIoManager = pPlcManager;

	// initial json configuration
#ifdef __linux__
	ClassifierResult appDefects("standardize_app", "/opt/config/standardize_app_config.json");
#else
	ClassifierResult appDefects("standardize_app", "C:\\opt\\config\\standardize_app_config.json");
#endif

	AppDatabase database;
	if (!database.EnsureDefectColumns())
	{
		return false;
	}

	// initial product line
	if (!initProductLine())
	{
		LogERROR << "Initial product line failed";
		return false;
	}

	//bIsMultiThread为false：所有detector共用一个存图线程， bIsMultiThread为true:每个workflow单独一个存图线程
	const bool bIsMultiThread =  CustomizedJsonConfig::instance().get<bool>("IS_USE_MULTI_THREAD_PER_CAMERA");
	if(!bIsMultiThread)
	{
		const int maxBufferImageNumber =  CustomizedJsonConfig::instance().get<int>("MAX_BUFFER_IMAGE_SAVE_NUM");
		m_pSaveImageMultiThread = make_shared<MultiThreadImageSaveBase>(maxBufferImageNumber);
	}

	// initial tracker, all detector will shared the same tracker here
	shared_ptr<AppTracker> pTracker = make_shared<AppTracker>((const int)m_pProductLine->boardsSize());

	// initial board with multiple views, each view has 1 target in product line
	// if you have multiple targets here. please see me for details -- Luo Bin
	m_pDetectors.clear();
	for (int boardIdx = 0; boardIdx < (int)m_pProductLine->boardsSize(); boardIdx++)
	{
		shared_ptr<AppTimer> pTimer = make_shared<AppTimer>();
		m_vTimer.emplace_back(pTimer);

		shared_ptr<Board> pBoard = m_pProductLine->getBoard(boardIdx);
		shared_ptr<ProductLineConfig> pProdlineConfig = m_pProductLine->getConfig();

		// set initial margin in each target of the view
		if (!initTargetMarginInBoard(boardIdx))
		{
			LogERROR << "Initial target margin in board[" << boardIdx << "] failed";
			return false;
		}

		// initial detector config, the workflow number should be pulled out from product line configuration
		shared_ptr<AppDetectorConfig> pDetectorConfig = make_shared<AppDetectorConfig>(pProdlineConfig->viewsPerBoard(boardIdx));

		// initial detector
		shared_ptr<AppDetector> pDetector = make_shared<AppDetector>(pDetectorConfig, pTracker, pBoard, m_board_logic_ids.at(boardIdx));
		if (!pDetector->createBoardTrackingHistory(m_iPlcDistance))
		{
			LogERROR << "Create board tracking history failed";
			return false;
		}

		if(!bIsMultiThread && m_pSaveImageMultiThread)
		{
			pDetector->setImageSave(m_pSaveImageMultiThread);
		}
		
		pDetector->setIoManager(pPlcManager);
		m_pDetectors.emplace_back(ServerDetector(pDetector));
	}

	// set the running data status count to the last board ID
	const bool bIsUseKey = CustomizedJsonConfig::instance().get<bool>("IS_USE_BOARDID_KEY");
	if (bIsUseKey)
	{
		int boardIdKey = CustomizedJsonConfig::instance().get<int>("USE_BOARDID_KEY");
		const int idx = boardIdKey >= 0 ? boardIdKey : ((int)m_pDetectors.size() + boardIdKey);
		if (idx >= 0 && idx < (int)m_pDetectors.size()) {
			RunningInfo::instance().GetRunningData().boardIdKey(idx);
		} else {
			RunningInfo::instance().GetRunningData().boardIdKey(0);
		}	
	}
	else
	{
		RunningInfo::instance().GetRunningData().useBoardIdKey(false);
	}

	// log default product name which has be initialed in constructor
	LogDEBUG << "Default Product: " << m_sProductName;

	return true;
}

bool XJAppServer::initProductLine()
{
	try
	{
		ptree ptreeConfig;
		string sNodeName = ("PRODUCT_LINE_CONFIG");
		std::stringstream ss = CustomizedJsonConfig::instance().getJsonStream(sNodeName);
		read_json(ss, ptreeConfig);

		//board to  view config
		map<int, vector<int>> boardToView;
		ptree ptreeBoardToView = ptreeConfig.get_child("BOARD_TO_VIEW");
		int boardIdx = 0;
		for(const auto &iterBoard : ptreeBoardToView)
		{
			vector<int> vView;
			for(const auto &iterView : iterBoard.second)
			{
				const int camIdx = stoi(iterView.second.data());
				vView.emplace_back(camIdx);
			}
			boardToView[boardIdx] = vView;
			boardIdx++;
		}

		//view to board config
		map<int, int> viewToBoard;
		ptree ptreeViewToBoard = ptreeConfig.get_child("VIEW_TO_BOARD");
		int viewIdx = 0;
		for(const auto &iterView : ptreeViewToBoard)
		{
			const int boardIdx = stoi(iterView.second.data());
			viewToBoard[viewIdx] = boardIdx;
			viewIdx++;
		}

		//target int view config
		std::vector<int> targetsInView = CustomizedJsonConfig::instance().getVector<int>("PRODUCT_LINE_CONFIG.TAERGET_IN_VIEW");
		shared_ptr<AppProductLineConfig> pProdlineConfig = make_shared<AppProductLineConfig>(boardToView, viewToBoard, targetsInView);
		if (!pProdlineConfig->isValid())
		{
			LogERROR << "Invalid product line configuration";
			return false;
		}

		if (!LoadBoardLogicIds(boardToView.size()))
		{
			return false;
		}

		// save camera to board mapping in running data for trace back board id from camera index
		RunningInfo::instance().GetRunningData().setCameraToBoard(viewToBoard);

		pProdlineConfig->setConfig();
		m_pProductLine = make_shared<ProductLine>(pProdlineConfig);

	}
	catch (const exception &e)
	{
		LogERROR << "Catch standard exception: " << e.what();
		return false;
	}
	return m_pProductLine != nullptr;
}

bool XJAppServer::LoadBoardLogicIds(const std::size_t board_count)
{
	auto &config = CustomizedJsonConfig::instance();
	auto stream = config.getJsonStream("BOARD_APP_TO_LOGIC");
	boost::property_tree::ptree mapping;
	boost::property_tree::read_json(stream, mapping);
	const auto multi_surface = config.getVector<bool>("IS_BOARD_SUPPORTS_SURFACE_LOGIC");
	const auto counts = config.getVector<int>("PRIVATED_ALGORITHM_VECTOR_FLOAT_PARAMS_CONFIG.CAMERA_TOTAL_IMAGES");
	const auto surface_addresses = config.getVector<int>("PLC_MODBUS_TCP_SURFACE_TYPE_REGISTER_ADDRESS");
	const auto capture_addresses = config.getVector<int>("PLC_MODBUS_TCP_CAMERA_INPUT_REGISTER_ADDRESS");
	const auto product_addresses = config.getVector<int>("PLC_MODBUS_TCP_CAMERA_PROD_NO_REGISTER_ADDRESS");
	if (mapping.size() != board_count || multi_surface.size() != board_count ||
	    counts.empty() || surface_addresses.size() != counts.size() ||
	    capture_addresses.size() != counts.size() || product_addresses.size() != counts.size())
	{
		LogERROR << "Invalid BOARD_APP_TO_LOGIC or PLC/capture array dimensions";
		return false;
	}

	std::vector<std::vector<int>> boards;
	std::vector<bool> seen(counts.size(), false);
	for (const auto &board : mapping)
	{
		const auto board_id = boards.size();
		if (!board.first.empty() || board.second.empty() ||
		    (!multi_surface.at(board_id) && board.second.size() != 1))
		{
			LogERROR << "Invalid logical face list for board " << board_id;
			return false;
		}
		boards.emplace_back();
		auto &logic_ids = boards.back();
		for (const auto &entry : board.second)
		{
			const auto logic_id = entry.second.get_value_optional<int>();
			if (!entry.first.empty() || !entry.second.empty() || !logic_id || *logic_id < 0 ||
			    static_cast<std::size_t>(*logic_id) >= seen.size() || seen.at(*logic_id) ||
			    counts.at(*logic_id) <= 0 || capture_addresses.at(*logic_id) < 0 ||
			    product_addresses.at(*logic_id) < 0)
			{
				LogERROR << "Invalid or repeated logicId for board " << board_id;
				return false;
			}
			seen.at(*logic_id) = true;
			logic_ids.push_back(*logic_id);
		}
		if (multi_surface.at(board_id) && surface_addresses.at(logic_ids.front()) < 0)
		{
			LogERROR << "Missing PLC face register for board " << board_id;
			return false;
		}
	}
	if (std::find(seen.begin(), seen.end(), false) != seen.end())
	{
		LogERROR << "BOARD_APP_TO_LOGIC does not cover all configured logicIds";
		return false;
	}

	m_board_logic_ids = std::move(boards);
	return true;
}

bool XJAppServer::initTargetMarginInBoard(const int boardId)
{
	shared_ptr<Board> pBoard = m_pProductLine->getBoard(boardId);
	shared_ptr<ProductLineConfig> pProdlineConfig = m_pProductLine->getConfig();

	if (pBoard == nullptr || pProdlineConfig == nullptr)
	{
		LogERROR << "Invalid board or product line config";
		return false;
	}

	for (int viewIdx = 0; viewIdx < (int)pBoard->viewsSize(); viewIdx++)
	{
		shared_ptr<View> pView = pBoard->getView(viewIdx);
		for(int targetIdx = 0; targetIdx < pProdlineConfig->targetsInViewPerBoard(boardId); targetIdx++)
		{
			shared_ptr<TargetObject> pTarget = pView->getTarget(targetIdx);
			vector<unsigned int> margins = dynamic_pointer_cast<AppProductLineConfig>(pProdlineConfig)->boundBoxConfig(boardId, viewIdx);
			pTarget->setBoundMargin(margins[0], margins[1], margins[2], margins[3]);
		}
	}

	return true;
}

void XJAppServer::initProductCameras()
{
	shared_ptr<ProductLineConfig> pProductLineConfig = m_pProductLine->getConfig();

	//MvGvspPixelType
	map<string, MvGvspPixelType> mapPixelFormat = 
					{{"Mono8", PixelType_Gvsp_Mono8}, 
					 {"BayerRG8", PixelType_Gvsp_BayerRG8}, 
					 {"RGB8", PixelType_Gvsp_RGB8_Packed}};

	const int numCam = m_pProductLine->getConfig()->totalViews();
	vector<string> vCamIP = CustomizedJsonConfig::instance().getVector<string>("CAMERA_IP");
	vector<string> vCamType = CustomizedJsonConfig::instance().getVector<string>("CAMERA_TYPE");
	vector<int> vCamTimeOut = CustomizedJsonConfig::instance().getVector<int>("CAMERA_TIMEOUT");
	vector<int> vImageWidth = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_WIDTH");
	vector<int> vImageHeight = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_HEIGHT");	
	vector<int> vOffsetX = CustomizedJsonConfig::instance().getVector<int>("CAMERA_OFFSET_X");
	vector<int> vOffsetY = CustomizedJsonConfig::instance().getVector<int>("CAMERA_OFFSET_Y");
	vector<float> vFps = CustomizedJsonConfig::instance().getVector<float>("CAMERA_FPS");
	vector<float> vExposure = CustomizedJsonConfig::instance().getVector<float>("CAMERA_EXPOSURE");
	vector<float> vGamma = CustomizedJsonConfig::instance().getVector<float>("CAMERA_GAMMA");
	vector<float> vGain = CustomizedJsonConfig::instance().getVector<float>("CAMERA_GAIN");
	vector<int> vTriggerMode = CustomizedJsonConfig::instance().getVector<int>("CAMERA_TRIGGER_MODE");
	vector<string> vPixelFormat = CustomizedJsonConfig::instance().getVector<string>("CAMERA_PIXEL_FORMAT");
	vector<int> vDebouncerTime = CustomizedJsonConfig::instance().getVector<int>("CAMERA_LINE_DEBOUNCER_TIME");
	const vector<bool> vIsSoftTrigger = CustomizedJsonConfig::instance().getVector<bool>("CAMERA_SOFT_TRIGGER_ENABLE");
	
	map<int, pair<string, string>> cameraNames;
	for(int camIdx = 0; camIdx != numCam; camIdx ++)
	{
		cameraNames[camIdx] = make_pair("CAM" + to_string(camIdx), vCamIP[camIdx]);
		if(vCamType[camIdx] == "LineScan")
		{
			const int overlap = 0;
			const string sTriggerMode = vTriggerMode[camIdx] ? "On": "Off";
			shared_ptr<ItekCameraConfig> pConfig = make_shared<ItekCameraConfig>(vCamTimeOut[camIdx], "null.pb", vImageWidth[camIdx], vImageHeight[camIdx], vFps[camIdx], vOffsetX[camIdx], vOffsetY[camIdx], vExposure[camIdx], sTriggerMode, 8192, 200, 10, 0.0, vPixelFormat[camIdx]);			
			pConfig->setOverlap(overlap);
        	pConfig->setBufferNumbers(1);	
			pConfig->setGammaEnable(true);
			pConfig->setGamma(vGamma[camIdx]);
			if(vIsSoftTrigger[camIdx])
			{
				pConfig->setSoftTriggerWaitTime(10);
				pConfig->setSoftTriggerEnable(true);
			}

			shared_ptr<ItekCamera> pCamera = make_shared<ItekCamera>(cameraNames[camIdx].first, cameraNames[camIdx].second, pConfig);	
			m_pCameraManager->addCamera(pCamera);
			m_cameras[pProductLineConfig->getBoard(camIdx)].emplace_back(pCamera);
		}
		else if (vCamType[camIdx] == "LineScan_CameraLink")
		{
			#ifdef EURESYS
			const int overlap = 0;
			const vector<string> vConfigFileName = CustomizedJsonConfig::instance().getVector<string>("CAMERA_CONFIG_FILE_NAME");
			const vector<int> vLineRate = CustomizedJsonConfig::instance().getVector<int>("CAMERA_LINE_RATE");
			shared_ptr<EuresysItekCameraConfig> pConfig = make_shared<EuresysItekCameraConfig>(vCamTimeOut[camIdx], "null.pb", vConfigFileName.at(camIdx), vImageWidth.at(camIdx), vImageHeight.at(camIdx), vLineRate.at(camIdx), overlap, 
				vOffsetX.at(camIdx), vOffsetY.at(camIdx), (int)vExposure.at(camIdx), vTriggerMode.at(camIdx));

			shared_ptr<EuresysItekCamera> pCamera = make_shared<EuresysItekCamera>(cameraNames[camIdx].first, cameraNames[camIdx].second, pConfig);
			m_pCameraManager->addCamera(pCamera);
			m_cameras[pProductLineConfig->getBoard(camIdx)].emplace_back(pCamera);
			#else
				LogERROR << "CAM" << camIdx << " Preprocessor macro EURESYS is required. Please define it before compilation.";
				return;
			#endif
		}
		else
		{
			if(mapPixelFormat.find(vPixelFormat[camIdx]) == mapPixelFormat.end())
			{
				LogERROR << "CAM" << camIdx << " pixel format not support in /opt/config/configuration.json file, right type such as: Mono8, BayerRG8, RGB8";
				return;
			}
			const int pixelFormat = mapPixelFormat[vPixelFormat[camIdx]];
			shared_ptr<HaikangCameraConfig> pConfig = make_shared<HaikangCameraConfig>(vCamTimeOut[camIdx], "null.pb", vImageWidth[camIdx], vImageHeight[camIdx], vFps[camIdx], vOffsetX[camIdx], vOffsetY[camIdx], pixelFormat, vExposure[camIdx]);
			pConfig->setBalanceAutoEnable(false);
			pConfig->setBayerGammaType(MV_CC_GAMMA_TYPE::MV_CC_GAMMA_TYPE_USER_CURVE);
			pConfig->setTriggerMode(vTriggerMode[camIdx]);
			pConfig->setGainEnable(true);
			pConfig->setGain(vGain[camIdx]);
			pConfig->setGammaEnable(true);
			pConfig->setGamma(vGamma[camIdx]);
			pConfig->setLineDebouncerTime(vDebouncerTime[camIdx]);//过滤信号防止误触发
			if(vIsSoftTrigger[camIdx])
			{
				pConfig->setSoftTriggerWaitTime(10);
				pConfig->setSoftTriggerImageNodeNumber(1);
				pConfig->setSoftTriggerEnable(true);
			}
			
			shared_ptr<HaikangCamera> pCamera = make_shared<HaikangCamera>(cameraNames[camIdx].first, cameraNames[camIdx].second, pConfig);	
			m_pCameraManager->addCamera(pCamera);
			m_cameras[pProductLineConfig->getBoard(camIdx)].emplace_back(pCamera);		
		}
	}

}

void XJAppServer::initMockCameras(const string &filePath)
{
	const string sMockPath = CustomizedJsonConfig::instance().get<string>("MOCK_VIDEO_PATH");
	const vector<string> vMockFile = CustomizedJsonConfig::instance().getVector<string>("MOCK_VIDEO_FILES");
	const int numCam = m_pProductLine->getConfig()->totalViews();

	shared_ptr<MockCameraConfig> pConfig[numCam];
	map<int, pair<string, string>> cameraNames;
	for(int camIdx = 0 ; camIdx < numCam; camIdx ++)
	{
		cameraNames[camIdx] = make_pair("CAM" + to_string(camIdx), "Mock Camera " + to_string(camIdx + 1));
		pConfig[camIdx] = make_shared<MockCameraConfig>("null.pb", sMockPath + vMockFile[camIdx]);
	}

	// init mock cameras
	initCameras<MockCamera, MockCameraConfig>(cameraNames, pConfig);
}

bool XJAppServer::initCameraManager(const string &cameraType, const string &filePath)
{
	m_sCameraType = cameraType;
	if (cameraType == "haikang")
	{
		LogDEBUG << "Adding Haikang cameras";
		initProductCameras();
	}
	else if (cameraType == "mock")
	{
		LogDEBUG << "Adding Mock cameras";
		initMockCameras(filePath);
	}

	// set cameras in product line
	for (const auto &itr : m_cameras)
	{
		m_pProductLine->setBoardCamera(itr.first, itr.second);
	}

	return true;
}

bool XJAppServer::camerasAreReady(const int boardId)
{
	vector<string> startedCameras;

	startedCameras.clear();
	for (const auto &itr : m_cameras[boardId])
	{
		if (itr->cameraStarted())
		{
			startedCameras.emplace_back(itr->cameraName());
		}
	}

	return !startedCameras.empty();
}

bool XJAppServer::updateDatabaseReport(const int boardId)
{
	string product = RunningInfo::instance().GetProductionInfo().GetCurrentProd();
	string lot = RunningInfo::instance().GetProductionInfo().GetCurrentLot();

	return RunningInfo::instance().GetRunningData().saveToDatabase(product, boardId, lot);
}

bool XJAppServer::initBoardParameters(const int boardId)
{
	// reset save image type, size, and save image handler
	m_pDetectors[boardId].m_pDetector->saveImageType((const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::SAVE_IMAGE_TYPE));
	m_pDetectors[boardId].m_pDetector->saveImageSize((const int)RunningInfo::instance().GetProductSetting().GetFloatSetting((const int)ProductSettingFloatMapper::IMAGE_SAVE_SIZE));
	m_pDetectors[boardId].m_pDetector->resetSaveImageHandler();

	DetectorRunStatus runStatus;
	return m_pDetectors[boardId].m_pDetector->reconfigParameters((int)runStatus.getStatus());
}

bool XJAppServer::requestReloadParameters(const int boardId)
{
	if (boardId < 0 || boardId >= (int)m_pDetectors.size())
	{
		return false;
	}

	m_pDetectors[boardId].m_pReloadParameters->store(true);
	return true;
}

bool XJAppServer::isProductSwitched()
{
	unique_lock<mutex> lock(m_productNameMutex);
	string currentProductName = RunningInfo::instance().GetProductionInfo().GetCurrentProd();
	if (currentProductName != m_sProductName)
	{
		m_sProductName = currentProductName;
		return true;
	}
	return false;
}

void XJAppServer::runFailedCleanup(const int boardId)
{
	// send NG signal to PLC
	const bool bIsResultOK = false;
	m_pDetectors[boardId].m_pDetector->sendResultSignalToPLC(bIsResultOK);
	m_pDetectors[boardId].m_pDetector->setCaptureImageTimes((int)CaptureImageTimes::UNKNOWN_TIMES);
	// AppRunningResult::instance().setProductCountResult(boardId, m_pDetectors[boardId].m_pDetector->productCount(), false);
	return;
}

bool XJAppServer::runDetector(const int boardId)
{
	if (boardId < 0 || boardId >= m_pDetectors.size())
	{
		LogERROR << "extern: Invalid board Id: " << boardId;
		return false;
	}

	const vector<double> vScale = CustomizedJsonConfig::instance().getVector<double>("CAMERA_IMAGE_DRAW_SCALE");
	const vector<int> vThickness = CustomizedJsonConfig::instance().getVector<int>("CAMERA_IMAGE_DRAW_THICKNESS");

	const bool bPlcRecordProdCount = CustomizedJsonConfig::instance().get<bool>("IS_PLC_RECORD_BOARD_PROD_COUNT");

	if(vScale.size() <= boardId)
	{
		LogERROR << "extern: json config: DRAW_SCALE";
		return false;
	}
	if(vThickness.size() <= boardId)
	{
		LogERROR << "extern: json config: DRAW_SCALE";
		return false;
	}

	if(m_sCameraType == "mock")
	{
		const int timeInterval = CustomizedJsonConfig::instance().get<int>("MOCK_VIDEO_FRAME_TIME_INTERVAL_MS");
		std::this_thread::sleep_for(std::chrono::milliseconds(timeInterval));

		//////////////////////////// STEP1: get next image ////////////////////////////
		// product count will be increased if get next frame sucessfully, to make log//
		// consistant, we add 1 here instead                                         //
		m_vTimer[boardId]->reset();
		LogDEBUG << "extern: Board[" << boardId << "] get next frame started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount() + 1;
		if (!m_pDetectors[boardId].m_pDetector->getNextFrame())
		{
			LogERROR << "extern: Board[" << boardId << "] get next image failed";
			return false;
		}
		const double t1 = m_vTimer[boardId]->elapsed();
		LogDEBUG << "extern: Board[" << boardId << "]: get image time cost " << t1  << " seconds";
	}
	else
	{
		//////////////////////////// STEP1: get next image ////////////////////////////
		// product count will be increased if get next frame sucessfully, to make log//
		// consistant, we add 1 here instead                                         //
		m_vTimer[boardId]->reset();
		LogDEBUG << "extern: Board[" << boardId << "] get next frame started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount() + 1;
		if (!m_pDetectors[boardId].m_pDetector->getNextFrame())
		{
			LogERROR << "extern: Board[" << boardId << "] get next image failed";
			const string& sNodeName = "cameraParams-" + to_string(boardId) + ".isRestartCamera";
			bool bIsRestartCamera = true;   // 默认重连(没有这个字段)或者字段设为true，则需要重连相机
			if (AppJsonConfig::instance().isContain(sNodeName)) {
				bIsRestartCamera = AppJsonConfig::instance().get<bool>(sNodeName);
			}
			if (bIsRestartCamera)
			{
				// 对该工位的所有相机进行重连
				for (int workflowId = 0; workflowId < m_pDetectors[boardId].m_pDetector->totalWorkflows(); workflowId++)
				{
					LogERROR << "extern: Board[" << boardId << "]'s camera" << workflowId <<  " deadly crashed, trying to restart camera";
					if(!m_pDetectors[boardId].m_pDetector->restartWorkflowCamera(workflowId))
					{	
						LogERROR << "extern: Board[" << boardId << "] Failed to restart camera" << workflowId;
					}else
					{
						LogDEBUG << "extern: Board[" << boardId << "] Finished camera" << workflowId << " restart";
						break;
					}
				}
			}
			return false;
		}	
		const double t1 = m_vTimer[boardId]->elapsed();
		LogDEBUG << "extern: Board[" << boardId << "]: get image time cost " << t1  << " seconds";
	}

	//////////////////////////// STEP2: update productioncount ////////////////////////////	
	m_vTimer[boardId]->reset();
	LogDEBUG << "extern: Board[" << boardId << "] process image started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount();
	const auto supportsSurfaceLogic = CustomizedJsonConfig::instance().getVector<bool>("IS_BOARD_SUPPORTS_SURFACE_LOGIC");
	const bool multiSurface = supportsSurfaceLogic.at(boardId);
	if (nullptr != m_pIoManager && bPlcRecordProdCount && m_sCameraType != "mock")
	{
		const auto detector = m_pDetectors[boardId].m_pDetector;
		if (multiSurface && !detector->updateSurfaceContext())
		{
			LogERROR << "Board[" << boardId << "] failed to read surface context";
			return false;
		}
		const int logicId = detector->logicId();
		auto plc = dynamic_pointer_cast<AppIoManagerPLC>(m_pIoManager);
		const auto productAddresses = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_PROD_NO_REGISTER_ADDRESS");
		int boardProductCount = 0;
		if (!plc || !plc->readRegister(productAddresses.at(logicId), boardProductCount) || boardProductCount <= 0)
		{
			LogERROR << "Board[" << boardId << "] failed to read product count";
			return false;
		}
		detector->updateProductCountofWorkflow(boardProductCount);
		const auto capture_addresses = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_INPUT_REGISTER_ADDRESS");
		const int address = capture_addresses.at(logicId);
		int capture_times = 0;
		const int total = detector->getCaptureImageTotalTimes();
		if (address < 0 || !plc->readRegister(address, capture_times) ||
		    capture_times < 1 || capture_times > total || !detector->setCaptureSequence(capture_times))
		{
			detector->setCaptureImageTimes(static_cast<int>(CaptureImageTimes::UNKNOWN_TIMES));
			LogERROR << "Board[" << boardId << "] invalid capture count for logicId " << logicId
			         << " at register " << address << ", value " << capture_times;
			return false;
		}

		// 机器人多面工位逐帧确认取图，前置工位在末帧确认。
		if ((multiSurface || capture_times == total) && !plc->writeRegister(address, 0))
		{
			detector->setCaptureImageTimes(static_cast<int>(CaptureImageTimes::UNKNOWN_TIMES));
			LogERROR << "Board[" << boardId << "] failed to clear capture register " << address;
			return false;
		}
		if (!multiSurface && !detector->sendProductCountToMergeServer(boardProductCount))
		{
			LogDEBUG << "Board[" << boardId << "] capture notification was not accepted";
		}
	}
	else
	{
		//set capture image times in detector
		m_pDetectors[boardId].m_pDetector->updateProductCountofWorkflow(m_pDetectors[boardId].m_pDetector->productCount());
		m_pDetectors[boardId].m_pDetector->setCaptueImageTimesByProductCount();
		LogDEBUG << "extern: Board[" << boardId << "] current capture image Times: " << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes();
		// m_pDetectors[boardId].m_pDetector->sendProductCountToMergeServer(m_pDetectors[boardId].m_pDetector->productCount());
	}

	const int totalTimes = m_pDetectors[boardId].m_pDetector->getCaptureImageTotalTimes();
	const int times = m_pDetectors[boardId].m_pDetector->getCaptureImageTimes();
	if(times != totalTimes && (m_pDetectors[boardId].m_pDetector->productCount() != 1))
	{
		m_pDetectors[boardId].m_pDetector->resetProductCount(m_pDetectors[boardId].m_pDetector->productCount() - 1);
	}

	const int iSequence = m_pDetectors[boardId].m_pDetector->getProductCountSequence();
	// 更新上次的计数结果
	const int iPreProdCount = m_pDetectors[boardId].m_pDetector->preProductCount();
	const int iPC = m_pDetectors[boardId].m_pDetector->getRealProductCount(); // wuboshun
	LogDEBUG << "step1 Signal Board[" << boardId << "] iPreProdCount: " << iPreProdCount << ", iCurProductCount: " << iPC << ", iSequence: " << (int)iSequence;  // wuboshun
    m_pDetectors[boardId].m_pDetector->autoUpdatePreProductCount();
	LogDEBUG << "step2 Signal Board[" << boardId << "] iPreProdCount: " << iPreProdCount << ", iCurProductCount: " << iPC << ", iSequence: " << (int)iSequence;  // wuboshun

	const bool reject_jump = m_pDetectors[boardId].m_pDetector->markProductCountJump(iSequence);
	if (iSequence == static_cast<int>(ProdCountSequence::JUMP))
	{
		LogWARNING << "Board[" << boardId << "] product count gap: "
		           << iPreProdCount << " -> " << iPC << ", reject=" << reject_jump;
		if (reject_jump)
		{
			auto &config = CustomizedJsonConfig::instance();
			const bool merge_enabled = config.get<bool>("IS_USE_MERGE_SERVER") &&
				config.get<bool>("IS_UI_COMBINE_RESULT_SIGNAL");
			if (!merge_enabled)
			{
				runFailedCleanup(boardId);
				return false;
			}
		}
	}

	//////////////////////////// STEP2: pre-process next image ////////////////////////////	
	if (!m_pDetectors[boardId].m_pDetector->imagePreProcess())
	{
		LogERROR << "extern: Board[" << boardId << "] process next image failed";
		runFailedCleanup(boardId);
		return false;
	}
	const double t2 = m_vTimer[boardId]->elapsed();
	LogDEBUG << "extern: Board[" << boardId << "] Time" << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes() << " : pre-process time cost " << t2 << " seconds";

	//////////////////////////// STEP3: computer vision process and classify next image ////////////////////////////
	m_vTimer[boardId]->reset();
	LogDEBUG << "extern: Board[" << boardId << "] classify started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount();
	if (!m_pDetectors[boardId].m_pDetector->classifyBoard())
	{
		LogERROR << "extern: Board[" << boardId << "] classify board failed";
		runFailedCleanup(boardId);
		return false;
	}
	const double t3 = m_vTimer[boardId]->elapsed();
	LogDEBUG << "extern: Board[" << boardId << "] Time" << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes() << " : classify board time cost " << t3 << " seconds";

	//////////////////////////// STEP4: purge and cleanup next image ////////////////////////////
	m_vTimer[boardId]->reset();
	LogDEBUG << "extern: Board[" << boardId << "] cleanup started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount();
	if (!m_pDetectors[boardId].m_pDetector->cleanupBoard())
	{
		LogERROR << "extern: Board[" << boardId << "] cleanp board and PLC remove failed";
		m_pDetectors[boardId].m_pDetector->setCaptureImageTimes((int)CaptureImageTimes::UNKNOWN_TIMES);
		return false;
	}
	const double t4 = m_vTimer[boardId]->elapsed();
	LogDEBUG << "extern: Board[" << boardId << "] Time" << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes() << " : cleanp board and PLC remove time cost " << t4 << " seconds";

	//////////////////////////// STEP5: draw next image ////////////////////////////
	m_vTimer[boardId]->reset();
	LogDEBUG << "extern: Board[" << boardId << "] drawing started. \t Product count: " << m_pDetectors[boardId].m_pDetector->productCount();
	if (!m_pDetectors[boardId].m_pDetector->drawBoard(vScale[boardId]))
	{
		LogERROR << "extern: Board[" << boardId << "] draw board failed";
		return false;
	}
	const double t5 = m_vTimer[boardId]->elapsed();
	LogDEBUG << "extern: Board[" << boardId << "] Time" << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes() << " : draw board time cost " << t5 << " seconds";
	LogINFO << "extern: Board[" << boardId << "] Time" << m_pDetectors[boardId].m_pDetector->getCaptureImageTimes() << " : total detect time cost except for getting image " << t2 + t3 + t4 + t5 << " seconds";

	return true;
}

bool XJAppServer::parametersTest(const int boardId)
{
	if (boardId < 0 || boardId >= m_pDetectors.size())
	{
		LogERROR << "extern: Invalid board Id: " << boardId;
		return false;
	}

	string productName = RunningInfo::instance().GetTestProductionInfo().GetCurrentProd();
	if (productName == "N/A")
	{
		LogERROR << "extern: Test product is unavailable";
		return false;
	}

	string imageFileName = RunningInfo::instance().GetTestProductSetting().getImageName();
	if (imageFileName == "N/A")
	{
		LogERROR << "extern: Invalid processed image name: " << imageFileName;
		return false;
	}

	int phase = RunningInfo::instance().GetTestProductSetting().getPhase();
	LogINFO << "extern: Parameter test under " << productName << " start...";

	//////////////////////////// STEP1: read image from file ////////////////////////////
	LogDEBUG << "extern: Board[" << boardId << "] read next frame from " << imageFileName << " started.";
	if (!m_pDetectors[boardId].m_pDetector->readFrameFromFile(imageFileName))
	{
		LogERROR << "extern: Board[" << boardId << "] read next image from " << imageFileName << " failed";
		return false;
	}

	if (phase != (int)TestProcessPhase::NO_PROCESS)
	{
		//////////////////////////// STEP2: pre-process next image /////////////////////////
		LogDEBUG << "extern: Board[" << boardId << "] process image started.";
		const bool bPlcRecordProdCount = CustomizedJsonConfig::instance().get<bool>("IS_PLC_RECORD_BOARD_PROD_COUNT");
		if (nullptr != m_pIoManager && bPlcRecordProdCount)
		{
			const auto productAddresses = CustomizedJsonConfig::instance().getVector<int>("PLC_MODBUS_TCP_CAMERA_PROD_NO_REGISTER_ADDRESS");
			const int boardCountAddress = productAddresses.at(m_pDetectors.at(boardId).m_pDetector->defaultLogicId());
			int boardProductCount = 0;
			dynamic_pointer_cast<AppIoManagerPLC>(m_pIoManager)->readRegister(boardCountAddress, boardProductCount);
			m_pDetectors[boardId].m_pDetector->updateProductCountofWorkflow(boardProductCount);
			LogDEBUG << "extern: Board[" << boardId << "] read product count from plc, address : " << boardCountAddress << ", value: " << boardProductCount;
		}
		else
		{
			m_pDetectors[boardId].m_pDetector->updateProductCountofWorkflow(m_pDetectors[boardId].m_pDetector->productCount());
		}
		
		if (!m_pDetectors[boardId].m_pDetector->imagePreProcess())
		{
			LogERROR << "extern: Board[" << boardId << "] process next image failed";
			return false;
		}
	}

	if (phase == (int)TestProcessPhase::PRE_PROCESS_AND_CLASSIFY)
	{
		//////////////////////////// STEP3: computer vision and classify next image ////////////////////////////
		LogDEBUG << "extern:Board[" << boardId << "] classify started.";
		if (!m_pDetectors[boardId].m_pDetector->classifyBoard())
		{
			LogERROR << "extern: Board[" << boardId << "] classify board failed";
			return false;
		}
	}

	//////////////////////////// STEP4: draw next image ///////////////////////////////
	LogDEBUG << "extern: Board[" << boardId << "] drawing started.";
	double scale = 0.1;
	if (!m_pDetectors[boardId].m_pDetector->drawBoard(scale))
	{
		LogERROR << "extern: Board[" << boardId << "] draw board failed";
		return false;
	}

	LogINFO << "extern: Parameter test under " << productName << " end.";
	return true;
}

bool XJAppServer::saveCameraTriggeredTestImages(const int boardId)
{
	if (boardId < 0 || boardId >= m_pDetectors.size())
	{
		LogERROR << "extern: Invalid board Id: " << boardId;
		return false;
	}

	string productName = RunningInfo::instance().GetTestProductionInfo().GetCurrentProd();
	if (productName == "N/A")
	{
		LogERROR << "extern: Test product is unavailable";
		return false;
	}

	LogINFO << "extern: Save camera triggered images under " << productName << " start...";

	// replace your own code to build your file path, and file name here if needed.
	// you can get camera name from RunningInfo::instance().GetTestProductSetting().getCameraName()
	// if it is available
#ifdef __linux__
	string filePath("/opt/products");
#else
	string filePath("C:\\opt\\products");
#endif
	string fileName = "TestImage";
	m_pDetectors[boardId].m_pDetector->saveFrameToFile(filePath, fileName);

	LogINFO << "extern: Save camera triggered images under " << productName << " end.";
	return true;
}

void XJAppServer::startDetector(const int boardId)
{
	bool areCamerasReady = false;
	const int iDatabaseElapseMin = CustomizedJsonConfig::instance().get<int>("DATABASE_ELAPSE_MINUTE");
	timer_utils::Timer<chrono::minutes> reportTimer;
	DetectorRunStatus runStatus;

	try
	{
		reportTimer.Reset();
		while (true)
		{
			if (m_bIsStop)
			{
				LogDEBUG << "extern: Board[" << boardId << "] exit...";
				break;
			}
			//////////////////////////// PRESTEP0: get current running status ////////////////////////////
			//  get current Run/Test/TriggerCameraImage status
			DetectorRunStatus::Status currentRunStatus = runStatus.getStatus();

			//////////////////////////// PRESTEP1: running status check ////////////////////////////
			//  if system is not running which is 0, sleep and continue
			if (currentRunStatus == DetectorRunStatus::Status::NOT_RUN)
			{
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
				if (isProductSwitched())
				{
					LogDEBUG << "extern: Board[" << boardId << "] current product: " << m_sProductName;
					// add your product reconfiguration code here
				}
				// set the first time start flag to true, wait for next time to initialize paramters
				m_pDetectors[boardId].m_bIsFirstStart = true;
				continue;
			}

			//////////////////////////// PRESTEP2: camera status check ////////////////////////////
			// if system is running, or trigger camera image status is true,
			// check if camera is ready, then we go to get next images
			if (currentRunStatus == DetectorRunStatus::Status::PRODUCT_RUN || currentRunStatus == DetectorRunStatus::Status::TEST_RUN_WITH_CAMERA)
			{
				if (!areCamerasReady)
				{
					if (!camerasAreReady(boardId))
					{
						std::this_thread::sleep_for(std::chrono::milliseconds(5));
						continue;
					}
					areCamerasReady = true;
				}
			}

			//////////////////////////// PRESTEP3: restarted status check ////////////////////////////
			// if the system is restarted then at the first time we will reinitialize parameters
			if (m_pDetectors[boardId].m_bIsFirstStart)
			{
				if (!initBoardParameters(boardId))
				{
					LogERROR << "extern: Board[" << boardId << "] initial parameters error, try again. ";
					std::this_thread::sleep_for(std::chrono::milliseconds(500));
					continue;
				}
				m_pDetectors[boardId].m_bIsFirstStart = false; // only initalize once when first time to start
			}

			if (m_pDetectors[boardId].m_pReloadParameters->exchange(false))
			{
				LogINFO << "extern: Board[" << boardId << "] reload product parameters begin";
				if (!initBoardParameters(boardId))
				{
					LogERROR << "extern: Board[" << boardId << "] reload product parameters failed";
				}
				else
				{
					LogINFO << "extern: Board[" << boardId << "] reload product parameters success";
				}
			}

			//////////////////////////// PRESTEP4: update database report ////////////////////////////
			//  update database report using report_add, it will update record with time, product, board...
			if (reportTimer.Elapsed().count() >= iDatabaseElapseMin)
			{
				reportTimer.Reset();
				if (!updateDatabaseReport(boardId))
				{
					LogERROR << "extern: Board[" << boardId << "] update report in database failed";
					continue;
				}
			}

			switch (currentRunStatus)
			{
				case DetectorRunStatus::Status::PRODUCT_RUN:
					runDetector(boardId);
					break;
				case DetectorRunStatus::Status::TEST_RUN:
					if (RunningInfo::instance().GetTestProductSetting().getBoardId() == boardId)
					{
						parametersTest(boardId);
						RunningInfo::instance().GetTestProductionInfo().SetTestStatus(0);
					}
					break;
				case DetectorRunStatus::Status::TEST_RUN_WITH_CAMERA:
					if (RunningInfo::instance().GetTestProductSetting().getBoardId() == boardId)
					{
						saveCameraTriggeredTestImages(boardId);
					}
					break;
				default:
					LogERROR << "extern: Detector has invalid running status";
					break;
			}
		}
	}
	catch(const cv::Exception &e)
	{
		LogERROR<<"extern: catch cv::exception, Board[" << boardId << "] :"<<e.what() << ", detector stop abnormally";
	}
	catch(const std::exception& e)
    {
		LogERROR<<"extern: catch std::exception, Board[" << boardId << "] :"<< e.what() << ", detector stop abnormally";
    }
	catch (...)
	{
		LogCRITICAL << "extern: Board[" << boardId << "] Critical error happens, detector stop abnormally...";
		RunningInfo::instance().GetRunningData().setCustomerDataByName("critical", "detector-stop-abnormally");
	}

	// update database before detector exits
	if (!updateDatabaseReport(boardId))
	{
		LogERROR << "extern: Board[" << boardId << "] update report in database failed";
	}

	return;
}

void XJAppServer::checkHeartBeat()
{
	const bool bIsUseIoCard = CustomizedJsonConfig::instance().get<bool>("IS_USE_IO_CARD");
	const int signal_change_interval_ms = CustomizedJsonConfig::instance().get<int>("HEART_BEAT_SIGNAL_TIME_INTERVAL_MS");
	const int iBit = CustomizedJsonConfig::instance().get<int>("IO_CARD_HEART_BEAT_BIT_ADDRESS");
	const int iAddress = CustomizedJsonConfig::instance().get<int>("PLC_MODBUS_TCP_HEART_BEAT_ADDRESS");
	const int shutDownTimeMS = CustomizedJsonConfig::instance().get<int>("SHUT_DOWN_SIGNAL_TIME_INTERVAL_MS");
	const bool bIsUseUPS = CustomizedJsonConfig::instance().get<bool>("IS_USE_UPS");

	int iSignalIndex = 0;
	DetectorRunStatus runStatus;
	timer_utils::Timer<std::chrono::milliseconds> checkTimer;
	timer_utils::Timer<std::chrono::milliseconds> shutDownTimer;
	checkTimer.Reset();
	shutDownTimer.Reset();
	while (true)
	{
		if (m_bIsStop)
		{
			 LogDEBUG<< "check heartbeat exit...";
			break;
		}

		if(bIsUseUPS && shutDownTimer.Elapsed().count() > shutDownTimeMS)
		{
			LogINFO << "shutdown system!";
			system("sync");
			system("shutdown -h now");
		}
		if(checkTimer.Elapsed().count() > signal_change_interval_ms)
		{
			checkTimer.Reset();

			iSignalIndex++;
			if(iSignalIndex == INT_MAX)
			{
				iSignalIndex = 0;
			}

			const int data = iSignalIndex%2;
			if(bIsUseIoCard)
			{
				dynamic_pointer_cast<AppIoManagerIOCard>(m_pIoManager)->writeBit(0, iBit, 1);
				std::this_thread::sleep_for(std::chrono::milliseconds(20));
				dynamic_pointer_cast<AppIoManagerIOCard>(m_pIoManager)->writeBit(0, iBit, 0);
				LogINFO << "send heart beat data:" << 1 << " to IO bit address:" << iBit;
			}
			else
			{
				dynamic_pointer_cast<AppIoManagerPLC>(m_pIoManager)->writeRegister(iAddress, data);					
				LogINFO << "send heart beat data:" << data << " to PLC register address:" << iAddress;
			}

			int valueTotalNum = 0;
			const int addressTotalNum = CustomizedJsonConfig::instance().get<int>("PLC_MODBUS_TCP_TOTAL_NUM_COUNT_ADDRESS");
            bool isConnet = dynamic_pointer_cast<AppIoManagerPLC>(m_pIoManager)->readRegister(addressTotalNum, valueTotalNum);
			if(isConnet)
			{
				shutDownTimer.Reset();
			}
			else if(bIsUseUPS)
			{
				LogERROR << "Fail to connect PLC!Shutdown countdown: " << shutDownTimeMS-shutDownTimer.Elapsed().count();
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(10));

			int valueTotalDefect = 0;
			const int addressTotalDefect = CustomizedJsonConfig::instance().get<int>("PLC_MODBUS_TCP_TOTAL_DEFECT_COUNT_ADDRESS");
			dynamic_pointer_cast<AppIoManagerPLC>(m_pIoManager)->readRegister(addressTotalDefect, valueTotalDefect);

			LogDEBUG << "update: valueTotalNum" << valueTotalNum << " valueTotalDefect:" << valueTotalDefect;
			AppRunningResult::instance().updateDisplayTotalInfo(valueTotalNum, valueTotalDefect);

		}

	}
}

void XJAppServer::stopDetectors()
{
	// TODO to set stop flag
	LogDEBUG << "Detectors ask to stop...";
	m_bIsStop = true;
}
