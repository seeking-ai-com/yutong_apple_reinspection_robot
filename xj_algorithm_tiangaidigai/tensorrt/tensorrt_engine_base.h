#ifndef XJ_ALGORITHM_TENSORRT_ENGINE_BASE_H_
#define XJ_ALGORITHM_TENSORRT_ENGINE_BASE_H_

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace xj {

class TensorrtEngineBase {
 public:
  TensorrtEngineBase();
  ~TensorrtEngineBase();

  /**
   * @brief 加载并预热静态单瓦片 SegFormer 引擎。
   * @param path TensorRT 引擎路径。
   * @return 加载和预热成功时返回 true。
   */
  bool Load(const std::string& path);

  /** @brief 返回引擎要求的瓦片尺寸。 */
  cv::Size InputSize() const;
  /** @brief 返回概率图输出绑定名，顺序与 Infer 的输出一致。 */
  const std::vector<std::string>& OutputNames() const;

  /**
   * @brief 推理单块瓦片并读回各输出头的概率图。
   * @param tile 8 位灰度或 BGR 瓦片。
   * @param probabilities 输出各头的浮点概率图。
   * @return 推理和输出拷贝成功时返回 true。
   */
  bool Infer(const cv::Mat& tile, std::vector<cv::Mat>& probabilities);

 private:
  struct Resources;
  std::unique_ptr<Resources> m_resources;  ///< 当前引擎及其独立执行资源。
};

}  // namespace xj

#endif  // XJ_ALGORITHM_TENSORRT_ENGINE_BASE_H_
