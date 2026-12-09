#ifndef APP_WEB_SERVER_H
#define APP_WEB_SERVER_H

#include "apb_web_server.hpp"
#include "running_status.h"
#include <boost/optional/optional.hpp>
#include <functional>


class AppWebServer : public ApbWebServer
{
public:
    AppWebServer(const std::shared_ptr<CameraManager> pCameraManager);
	AppWebServer(const std::shared_ptr<CameraManager> pCameraManager, const std::string &address, const unsigned short port);
	virtual ~AppWebServer() {};
	using ReloadParametersHandler = std::function<bool(const int)>;
	void setReloadParametersHandler(ReloadParametersHandler handler) { m_reloadParametersHandler = handler; }

private:
	int addWebCmds();

    //产品
    int CreateTestProduction();
    int SetCurrentProd();
    int SetDefaultAutoParams();

    //读写数据库
    int ReadSetting();
    int SettingWrite();
	int ReloadProductParams();
    int TestSettingWrite();

    //显示图片路径
    int GetImagePath();
    int SetImagePath();

    //瑕疵参数和画框参数
    int GetDetectingParams();
    int GetTestingParams();//自动更新参数后刷新页面
    int SetRect();
    int SetParams();

    //相机参数
    int GetCameraParams();
    int SetCameraParams();
    int SaveCameraParams();
    int TriggerCamera();

    //PLC参数
	int GetPlcParams();
	int SetPlcParams();

    //公共参数
	int GetCommonParams();
	int SetCommonParams();

    int ImageProcessed();//图像处理
    int Preview();//测试预览
    int autoUpdateParams();//自动更新参数
    int GetDefect();   // Get defective data from database
    int GetRealReportWithLot();
    int GetMesData(); // Get Mes records;

    //by zhz 20231128 合并UI接口
    int GetCameraResultImage();
    int GetCurrentResult();
    int GetHistoryNg();//获取历史记录图片(走马灯)
    
    void sendImage(const std::shared_ptr<HttpServer::Response> &response, const cv::Mat &frame);

private:
    //by zhz 20231128
    std::shared_ptr<CameraManager> m_pCameraManager;
	ReloadParametersHandler m_reloadParametersHandler;
};



#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/version.hpp>
#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
namespace beast = boost::beast;
namespace http = beast::http;
namespace asio = boost::asio;
using tcp = asio::ip::tcp;

class AppCustomizedWebServer
{
public:
    /**
     * @brief 将一帧检测结果交给后台线程发送。
     * @param ipc 工控机编号。
     * @param board_id 物理相机编号。
     * @param logic_id 检测逻辑面编号。
     * @param product_number PLC 产品号。
     * @param capture 拍照序号，从 1 开始。
     * @param result 该帧的 OK/NG 值。
     * @return 放入发送队列时返回 true。
     */
    static bool PostFrameResult(const std::string &ipc, int board_id, int logic_id,
                                int product_number, int capture, int result);
};

#endif //APP_WEB_SERVER_H
