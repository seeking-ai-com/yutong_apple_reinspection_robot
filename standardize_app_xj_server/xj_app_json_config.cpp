#include <mutex>
#include "xj_app_json_config.h"
#include <boost/filesystem.hpp>


namespace fs = boost::filesystem;


AppJsonConfig* AppJsonConfig::m_instance = nullptr;
std::mutex AppJsonConfig::m_mutex;

AppJsonConfig &AppJsonConfig::instance()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    if(m_instance == nullptr)
    {
        m_instance = new AppJsonConfig();
    }
    return *m_instance;
}

AppJsonConfig::AppJsonConfig():m_sCurJsonPath(""), m_bIsLoaded(false)
{

}

AppJsonConfig::~AppJsonConfig()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    if(m_instance)
    {
        delete m_instance;
        m_instance = nullptr;
    }
}

void AppJsonConfig::loadJson()
{	
	try
	{
		// 已加载并且路径没变化，就无需重复加载，如果路径变了，则需要重新加载
		if (m_bIsLoaded && (m_sCurJsonPath == m_sLastJsonPath))
		{
			return;
		}
		if (m_sCurJsonPath.empty())
		{
			LogERROR << "App The path name of the json file is empty!";
			return;
		}
		std::ifstream file(m_sCurJsonPath, std::ios_base::in);
		if (!file.is_open())
		{
			LogERROR << "App Failed to open file with path name: " << m_sCurJsonPath
			         << ", please check if the file exists!";
			return;
		}
		std::unique_lock<std::mutex> lock(m_mutex);
		read_json(file, m_root); // 将json文件读入根节点
		file.close();
		
		LogINFO << "App Load json file: " << m_sCurJsonPath << " sucessful!";
		m_bIsLoaded = true;
		m_sLastJsonPath = m_sCurJsonPath;
	}
	catch (boost::property_tree::ptree_bad_path const &e)
	{
		LogERROR << "App " << e.what();
		throw;
	}
	catch (std::exception const &e)
	{
		LogERROR << "App unexpected error, " << e.what();
		throw;
	}
}


void AppJsonConfig::saveJson()
{
	try
	{
		if (m_sCurJsonPath.empty())
		{
			LogERROR << "App The path name of the json file is empty!";
			return;
		}
		
		std::unique_lock<std::mutex> lock(m_mutex);
		std::ofstream ofs(m_sCurJsonPath, std::ios_base::out);
		write_json(ofs, m_root);
		ofs.close();
	}
	catch (boost::property_tree::ptree_bad_path const &e)
	{
		LogERROR << "App " << e.what();
		throw;
	}
	catch (std::exception const &e)
	{
		LogERROR << "App unexpected error, " << e.what();
		throw;
	}
}

std::stringstream AppJsonConfig::getJsonStream(const std::string& nodeName) {
	std::stringstream ss;
	// 关键：设置流为「二进制模式+可读写」，避免 Linux 下文本模式换行符问题
	//ss.open("", std::ios::in | std::ios::out | std::ios::binary);
	// 启用流异常，捕获内存不足、流不可写等错误
	ss.exceptions(std::ios::failbit | std::ios::badbit);

	try {
		loadJson();
		// 1. 从根节点获取指定节点（支持多层路径）
		const boost::property_tree::ptree& targetNode = m_root.get_child(nodeName);
		// 2. 将节点（含所有子节点和数组）序列化到流
		// 第三个参数 true：美化输出（带缩进，便于调试）；false：紧凑输出（节省空间）
		boost::property_tree::write_json(ss, targetNode, true);
		// 3. 复位流指针到开头（核心！否则调用者读取时从流末尾开始，获取空数据）
		ss.seekg(0, std::ios::beg); // 读指针复位
		ss.seekp(0, std::ios::beg); // 写指针复位

		LogINFO << "App Node '" << nodeName << "' :" << ss.str();
	} catch (const boost::property_tree::ptree_bad_path& e) {
		// 节点不存在（如拼写错误、路径错误）
		LogERROR << "App Node '" << nodeName << "' not found. return: " << e.what();
		throw;
	} catch (const boost::property_tree::ptree_bad_data& e) {
		// 节点数据类型错误（如预期对象却得到普通值）
		LogERROR << "App Node '" << nodeName << "' data wrong. return: " << e.what();
		throw;
	} catch (const std::ios_base::failure& e) {
		// 流操作错误（如内存不足、流不可写）
		LogERROR << "App Byte stream operation failed. return: " << e.what();
		throw;
	} catch (const boost::property_tree::ptree_error& e) {
		// 其他 JSON 序列化错误
		LogERROR << "App JSON serialization failed. return: " << e.what();
		throw;
	} catch (std::exception const &e)
	{
		LogERROR << "App unexpected error, " << e.what();
		throw;
	}

	return ss;
}


bool AppJsonConfig::isContain(const std::string& nodeName)
{
	try {
		// 分割路径
		std::vector<std::string> parts;
		std::stringstream ss(nodeName);
		std::string part;
		while (std::getline(ss, part, '.')) {
			if (!part.empty()) {
				parts.emplace_back(part);
			}
		}
		if (parts.empty())  return false;
		const boost::property_tree::ptree* current = &m_root; // 用指针跟踪当前节点，避免拷贝(常量指针，只读)
		for (const auto& part : parts) {
			// 尝试获取当前层级的子节点
			auto child = current->get_child_optional(part);
			if (!child) { // 子节点不存在，直接返回 false
				return false;
			}
			current = &(*child); // 子节点存在，继续检查下一层
		}
	}
	catch (boost::property_tree::ptree_bad_path const &e)
	{
		LogERROR << "App " << e.what();
		throw;
	}
	catch (std::exception const &e)
	{
		LogERROR << "App unexpected error, " << e.what();
		throw;
	}
	return true;
}


// 检查目标JSON文件是否存在且为常规文件；如需要则从上一次的文件中复制
bool AppJsonConfig::checkPathExistAndCreate(const bool bIsCreate) 
{
    try {
        fs::path pathTarget(m_sCurJsonPath);

        // 1. 检查目标是否存在且为常规文件
        if (fs::is_regular_file(pathTarget)) {
            return true;
        }

        // 2. 目标无效，检查是否需要创建/复制
        if (!bIsCreate) {
            LogERROR << "App json path is invalid or does not exist: " << m_sCurJsonPath;
            return false;
        }

        // 3. 验证源文件是否有效
        fs::path pathSource(m_sBaseJsonPath);
        if (!fs::is_regular_file(pathSource)) {
            LogERROR << "App last json file is invalid or does not exist: " << m_sBaseJsonPath;
            return false;
        }

        // 4. 确保父目录存在
        fs::path pathTargetDir = pathTarget.parent_path();
        if (!pathTargetDir.empty() && !fs::exists(pathTargetDir)) {
            boost::system::error_code ec;
            fs::create_directories(pathTargetDir, ec);
            if (ec) {
                LogERROR << "App Failed to create target directory: " << pathTargetDir.string()
                         << ", error: " << ec.message();
                return false;
            }
        }

        // 5. 复制文件
        boost::system::error_code copyEc;
        fs::copy_file(
            pathSource,
            pathTarget,
            fs::copy_option::overwrite_if_exists, // Boost 只支持这个
            copyEc
        );

        if (copyEc) {
            LogERROR << "App Failed to copy file from " << m_sBaseJsonPath
                      << " to " << m_sCurJsonPath 
                      << ", error: " << copyEc.message();
            return false;
        }

        return true;

    } catch (const fs::filesystem_error& e) {
        LogERROR << "App Filesystem error occurred: " << e.what();
        return false;
    } catch (const std::exception& e) {
        LogERROR << "App Unexpected error occurred: " << e.what();
        return false;
    }
	return true;
}