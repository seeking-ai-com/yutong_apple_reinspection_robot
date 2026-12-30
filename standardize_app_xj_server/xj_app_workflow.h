#ifndef XJ_APP_WORKFLOW_H
#define XJ_APP_WORKFLOW_H

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <boost/optional/optional.hpp>
#include <boost/foreach.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/version.hpp>
#include <boost/asio/connect.hpp>
#include <boost/asio/deadline_timer.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/chrono.hpp>
#include <boost/asio/streambuf.hpp>
#include <boost/asio.hpp>
#include <sys/stat.h>

#include <opencv2/opencv.hpp>
#include "workflow.h"
#include "xj_app_algorithm.h"


class AppWorkflow : public BaseWorkflow
{
public:
	AppWorkflow(const int workflowId, const std::shared_ptr<WorkflowConfig> &pConfig);
	virtual ~AppWorkflow() {}

	virtual bool imagePreProcess();
	virtual bool computerVisionProcess();

	//重置参数
	bool reconfigParameters(const int currentRunStatus);

	//设置多线程存图指针
	void setImageSave(const std::shared_ptr<MultiThreadImageSaveBase> &pSave){ m_pSaveImageMultiThread = pSave; }

	void setCaptureImageTimes(const int nTimes){m_nCaptureImageTimes = nTimes;}
	/**
	 * @brief 初始化相机可用逻辑面和默认面，供模型预加载使用。
	 * @param logic_ids 已校验且非空的逻辑面列表。
	 */
	void setBoardLogicIds(const std::vector<int> &logic_ids)
	{
		m_logic_ids = logic_ids;
		m_logicId = m_logic_ids.front();
	}
	void setLogicContext(const int logicId);
	void setTotalCaptureTimes(const int nTimes){ m_nTotalCaptureTimes = nTimes; }

	/**
	 * @brief 将物理工位编号转换为工控机注册类别编号。
	 * @param board_result 物理工位瑕疵结果。
	 * @return 注册类别编号，工位编号无效时返回 Error。
	 */
	int GetRegisteredDefectResult(int board_result) const;

	std::map<int, int>& getDefects(){ return m_mapDefects;}

	void setProductNumber(int iProductNumber){m_iProductNumber = iProductNumber;}
	int getProductNumber(){return m_iProductNumber;}
	bool postDefectInformations(std::string ip, std::string port, int camStn, std::vector<std::vector<std::string>> defectInformations);

protected:
	virtual void drawDesignedTargets(const double scale, const int thickness = 3);

private:
	//自动更新参数
	std::map<int, float> m_mapAutoUpdateParams;
	std::map<int, std::string> m_mapAutoUpdateItem;

	//运行状态
	int m_runStatus;

	int m_nCaptureImageTimes;//拍照次数
	int m_nTotalCaptureTimes;//总拍照次数
	std::vector<int> m_logic_ids; ///< 当前相机负责的逻辑面列表。
	int m_logicId = -1;

	//产品
	int m_iProductNumber;//产品数
	std::string m_sProductName;//产品名称
	std::string m_sProductLot;//产品批号
	
	//存图
	int m_numNGHistory;
	int m_iSaveImageType; //0-保存全部， 1-保存NG， 2-不保存
	int m_purgeMode;//0-正常剔除， 1-全部OK， 2-全部NG, 3-OK-NG交替
	int m_runMode;//0-检测  1-空跑
	bool m_parameters_ready = false;  ///< 当前运行模式的算法参数已初始化。
	std::vector<cv::Mat> m_vTargeImages;

	// 统计QR码成功率
	int m_iQRTotalNums = 0;
	int m_iQROKNums = 0;

	//多线程存图
	std::shared_ptr<MultiThreadImageSaveBase> m_pSaveImageMultiThread;
	//算法库调用指针
	std::shared_ptr<XJAppAlgorithm> m_pAlgorithm;
	
	std::map<int, int> m_mapDefects;//瑕疵映射表<瑕疵类别，个数>
	std::map<int, std::vector<int>> m_logic_defect_results;  ///< 各逻辑面按算法类别排列的物理工位结果。
	std::vector<int> m_board_categories;  ///< 工位瑕疵表顺序对应的工控机注册类别。
	std::vector<std::string> m_board_defect_initials;  ///< 工位瑕疵表顺序对应的中文缩写。

	/**
	 * @brief 将当前逻辑面的算法结果映射到物理工位。
	 * @param algorithm_result 算法返回的结果码。
	 * @return 物理工位结果码。
	 */
	int MapAlgoDefectToBoardResult(int algorithm_result) const;
	/**
	 * @brief 获取图片命名使用的瑕疵缩写。
	 * @param board_result 物理工位结果码。
	 * @return 对应的中文拼音缩写或状态名。
	 */
	std::string GetDefectInitials(int board_result) const;
	std::string getAppFormatImageNameByCurrentTimeXJ(const std::string& sTime, const std::string& result, int iProductNumber, int boardId, int defectIdx, int m_nCaptureImageTimes, const std::string& sCustomerEnd = "");

	bool initCameraParams(const int currentRunStatus);    // 从数据库/配置文件中初始化相机曝光、增益等设置
	bool initParamsA(stConfigParamsA &stParamsA, const int currentRunStatus);
	/**
	 * @brief 读取工控机算法配置和空跑模型初始化开关。
	 * @param stParamsB 输出算法参数。
	 * @return 配置读取成功时返回 true。
	 */
	bool initParamsB(stConfigParamsB& stParamsB);
	/**
	 * @brief 校验物理工位类别并建立各逻辑面的结果映射。
	 * @param category_counts 各逻辑面的模型类别数。
	 * @return 配置完整并建立映射时返回 true。
	 */
	bool InitDefectMapping(const std::vector<float>& category_counts);
};

#endif // XJ_APP_WORKFLOW_H
