# 异色点传统检测算法

该模块负责天盖 A 面、天盖平卡和地盖内托的亮、暗异色点检测，由 `xj_algorithm` 动态库内部调用。

## 目录

- `include/color_spot/config.hpp`：检测参数和配置加载接口。
- `include/color_spot/detector.hpp`：生产检测接口和结果结构。
- `src/config.cpp`：OpenCV YAML 配置解析。
- `src/detector.cpp`：盒体配准、局部背景差分和缺陷提取。

默认模板坐标、检测多边形及阈值位于：

```text
config/color_spot/default/
```

生产环境将整个目录部署为：

```text
/opt/config/color_spot/default/
```

加载配置时优先查找 `/opt/config/color_spot/<产品名>/<配置文件>`，不存在时回退到
`/opt/config/color_spot/default/<配置文件>`。平卡和内托分别使用 `_1.yml` 和 `_2.yml`
对应同一相机的第一、第二次拍照。

## 结果判定

```cpp
const color_spot::DetectionResult result = detector.detect(image);

if (!result.alignmentOk) {
    // 配准失败，结果不参与瑕疵判定。
} else if (!result.defects.empty()) {
    // 检测到异色点。
}
```

每个缺陷包含亮/暗类型、连通域面积以及原始输入图坐标系下的外接框。
