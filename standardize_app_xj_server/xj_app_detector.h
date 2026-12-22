#ifndef XJ_APP_DETECTOR_H
#define XJ_APP_DETECTOR_H

#include "detector.h"
#include "xj_app_config.h"
#include "xj_app_workflow.h"
#include "xj_app_web_server.h"

class AppDetector : public BaseDetector
{
public:
	AppDetector(const std::shared_ptr<AppDetectorConfig> &pConfig, const std::shared_ptr<BaseTracker> &pTracker,const std::shared_ptr<Board> &pBoard,
	            const std::vector<int> &logic_ids);
	virtual ~AppDetector() {};
	virtual bool createBoardTrackingHistory(const int plcDistance);

	bool reconfigParameters(const int currentRunStatus);
	bool sendResultSignalToPLC(const bool bIsResultOK);

	void updateProductCountofWorkflow();
	void updateProductCountofWorkflow(const int iProductCount);
	void setPreProductCount(const int iProductCount) { m_iPreProductCount = iProductCount; };
	int preProductCount() { return m_iPreProductCount; };
	void resetPreProductCount() { m_iPreProductCount = -1; };
	void autoUpdatePreProductCount();
	/**
	 * @brief 按本机允许的最大产品号间隔判断当前工位的编号连续性。
	 * @return 产品号序列状态，同产品及清机重新编号单独处理。
	 */
	int getProductCountSequence();
	/**
	 * @brief 按配置标记当前帧是否因产品号跳码判 NG。
	 * @param sequence 当前工位的产品号序列状态。
	 * @return 开启跳码剔除且本帧发生跳码时返回 true。
	 */
	bool markProductCountJump(int sequence);
	int getRealProductCount();

	void setImageSave(const std::shared_ptr<MultiThreadImageSaveBase> &pSave);

	void setCaptureImageTimes(const int iCaptureTimes) {m_iCaptureTimes = iCaptureTimes;}
	int getCaptureImageTimes(){return m_iCaptureTimes;}
	int getCaptureImageTotalTimes(){return m_iTotalCaptureTimes;}
	int logicId() const { return m_iLogicId; }
	int defaultLogicId() const { return m_logic_ids.front(); }

	/**
	 * @brief 读取当前检测面，预留面类型寄存器给取图确认阶段清零。
	 * @param surface_ack_address 输出待清零的地址，续拍时为 -1。
	 * @return 能确定当前检测面时返回 true。
	 */
	bool updateSurfaceContext(int& surface_ack_address);
	/**
	 * @brief 检查产品号和当前逻辑面是否与上一有效帧一致。
	 * @param product_number 本帧从 PLC 读取的产品号。
	 * @return 同一产品的同一逻辑面时返回 true。
	 */
	bool MatchesCaptureContext(int product_number) const;
	/**
	 * @brief 读取并确认本次 PLC 触发，更新拍照帧序和产品号。
	 * @param multi_surface 当前物理工位是否支持多个检测面。
	 * @return 本次取图信息通过校验时返回 true。
	 */
	bool SetCaptureImageTimesBySignal(bool multi_surface);
	/**
	 * @brief 将已确认的当前帧结果加入合并 UI 发送队列。
	 * @param result_ok true 表示发送 OK，false 表示发送 NG。
	 * @return 成功加入发送队列时返回 true。
	 */
	bool PostCurrentFrameResult(bool result_ok);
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
	std::vector<int> m_logic_ids; ///< 按 PLC 面类型顺序列出本相机的逻辑面。
	int m_iLogicId = 0;
	bool m_hasSurfaceContext = false;
	int m_captureProductNumber = 0;
	int m_captureLogicId = -1;
	int m_iPlcProductNumber = 0;   //每个工位上PLC寄存器的计数值
	int m_runMode = 0;
	bool m_bIsMesSendData = false;
	bool m_reject_product_count_jump = true; ///< 是否把超限跳码判为 NG。
	bool m_frame_product_count_jump = false; ///< 当前帧是否须因跳码判 NG。
	int m_max_product_count_step = 1; ///< 本机允许的最大正向产品号间隔。
	int m_iPreProductCount = -1;   // 工位计数器上一次的数值
	std::vector<std::vector<ClassificationResult>> m_vRecentResults;  // ；记录最近的运行结果，用来判断最近是否有连续相同的瑕疵等等
};

#endif // XJ_APP_DETECTOR_H
