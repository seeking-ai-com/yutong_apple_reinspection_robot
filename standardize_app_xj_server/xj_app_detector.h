#ifndef XJ_APP_DETECTOR_H
#define XJ_APP_DETECTOR_H

#include "detector.h"
#include "xj_app_config.h"
#include "xj_app_workflow.h"
#include "xj_app_web_server.h"

class AppDetector : public BaseDetector
{
public:
	AppDetector(const std::shared_ptr<AppDetectorConfig> &pConfig, const std::shared_ptr<BaseTracker> &pTracker,const std::shared_ptr<Board> &pBoard);
	virtual ~AppDetector() {};
	virtual bool createBoardTrackingHistory(const int plcDistance);

	bool reconfigParameters(const int currentRunStatus);
	bool sendResultSignalToPLC(const bool bIsResultOK, const std::vector<ClassificationResult>& vDefectResults = {});

	void updateProductCountofWorkflow();
	void updateProductCountofWorkflow(const int iProductCount);
	void setPreProductCount(const int iProductCount) { m_iPreProductCount = iProductCount; };
	int preProductCount() { return m_iPreProductCount; };
	void resetPreProductCount() { m_iPreProductCount = -1; };
	void autoUpdatePreProductCount();
	/*
	@brief: 判断上一次和本次的产品计数是否连续
	@param[in]: 两次计数允许相差的值
	@return: 返回是否连续 false表示异常
	*/
    int getProductCountSequence();
	int getRealProductCount();

	void setImageSave(const std::shared_ptr<MultiThreadImageSaveBase> &pSave);

	void setCaptureImageTimes(const int iCaptureTimes) {m_iCaptureTimes = iCaptureTimes;}
	int getCaptureImageTimes(){return m_iCaptureTimes;}
	int getCaptureImageTotalTimes(){return m_iTotalCaptureTimes;}
	int logicId() const { return m_iLogicId; }

	void setCaptueImageTimesBySignal();
	bool updateSurfaceContext();
	bool setCaptureSequence(const int captureTimes);
	void setCaptueImageTimesByProductCount();

	// 记录生产信息 以便存储到数据库或者上传MES系统
	bool recordProductResultData(const std::vector<ClassificationResult>& vDefectResults);
	// 判断是否是连续瑕疵
	bool getContinuousDefects(std::vector<ClassificationResult>& defects);
	// 发送接受的PLC产品编号相关信息给合并UI
	bool sendProductCountToMergeServer(int boardProductCount);
	
protected:
	virtual bool addToTrackingHistory();
	virtual bool purgeBoardResult(const std::vector<std::vector<ClassificationResult>> &result, const bool needCalculateResult = true);
	virtual bool decideToSave(const cv::Mat &img, const ClassificationResult result, const std::string &imgName);

private:
	//根据不同剔除模式获取剔除信号
	int getSignalByPurgeMode(const bool bIsResultOK);

	//设置PLC参数
	void setPlcParameters();

	std::vector<ClassificationResult> m_vTotalResult;
	int m_purgeMode;//0-正常剔除， 1-全部OK， 2-全部NG, 3-OK-NG交替
	int m_iCaptureTimes;//当前拍照次数
	int m_iTotalCaptureTimes;//总拍照次数
	int m_iLogicId = 0;
	bool m_hasSurfaceContext = false;
	int m_captureProductNumber = 0;
	int m_captureLogicId = -1;
	int m_iPlcProductNumber = 0;   //每个工位上PLC寄存器的计数值
	int m_runMode = 0;
	bool m_bIsMesSendData = false;
	int m_iPreProductCount = -1;   // 工位计数器上一次的数值
	std::vector<std::vector<ClassificationResult>> m_vRecentResults;  // ；记录最近的运行结果，用来判断最近是否有连续相同的瑕疵等等
    std::shared_ptr<AppCustomizedWebServer> m_pCustomWebServer;
};

#endif // XJ_APP_DETECTOR_H
