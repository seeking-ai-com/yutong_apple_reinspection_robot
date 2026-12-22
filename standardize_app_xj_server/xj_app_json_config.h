#ifndef XJ_APP_JSON_CONFIG_H
#define XJ_APP_JSON_CONFIG_H

#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>

#include <vector>
#include <sstream>
#include <iostream>

#include "logger.h"

class AppJsonConfig
{
public:
	static AppJsonConfig &instance();

	template <typename T>
	T get(const std::string &nodeName)
	{
		// you need to try ... catch (const std::exception &e), if anything is wrong
		try
		{
			loadJson();
			return m_root.get<T>(nodeName);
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
	};

	template <typename T>
	std::vector<T> getVector(const std::string &nodeName)
	{
		// you need to try ... catch (const std::exception &e), if anything is wrong
		try
		{
			std::vector<T> value{};

			loadJson();
			for (const auto &itr : m_root.get_child(nodeName))
			{
				value.emplace_back(itr.second.get_value<T>());
			}
			return value;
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
	};

	template <typename T>
	void set(const std::string &nodeName, const T& value)
	{
		// you need to try ... catch (const std::exception &e), if anything is wrong
		try
		{
			loadJson();
			m_root.put(nodeName, value);
			saveJson();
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
	};

	/**
     * @brief 获取指定节点的 JSON 字节流
     * @param nodeName 节点名称
     * @return 包含 JSON 数据的 stringstream
     */
	std::stringstream getJsonStream(const std::string& nodeName);
	/**
     * @brief 判断是否存在指定节点
     * @param nodeName 节点名称
     * @return 返回是否存在，true：存在，false：不存在
     */
	bool isContain(const std::string& nodeName);
	// This method is used to load json configuration from use defined file path
	void setCurJsonPath(const std::string &path) { m_sCurJsonPath = path; };
	std::string getCurJsonPath() const { return m_sCurJsonPath; };
	void setBaseJsonPath(const std::string &path) { m_sBaseJsonPath = path; };
	std::string getBaseJsonPath() const { return m_sBaseJsonPath; };
	/**
	 * @brief 检查目标JSON文件是否存在且为常规文件；如需要则从上一次的文件中复制
	 * @param bIsCreate 当目标无效时是否从备份复制
	 * @return 操作成功时返回true；其他所有情况均返回false
	 */
	bool checkPathExistAndCreate(const bool bIsCreate = true);
private:
	AppJsonConfig();
	virtual ~AppJsonConfig();
	void loadJson();
	void saveJson();

	static std::mutex m_mutex;
	static AppJsonConfig *m_instance;
	boost::property_tree::ptree m_root;

	std::string m_sCurJsonPath;      // 当前路径
	std::string m_sLastJsonPath;  // 上次路径
	std::string m_sBaseJsonPath;   // 基础路径，当指定m_sJsonPath不存在时，可以从 m_sBaseJsonPath 复制创建
	bool m_bIsLoaded;
};

#endif
