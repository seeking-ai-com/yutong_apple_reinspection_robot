#include "color_spot/config.hpp"

#include <opencv2/core.hpp>

#include <filesystem>

namespace color_spot {
namespace {

int readInt(const cv::FileStorage& fs, const char* key, int fallback) {
    const cv::FileNode node = fs[key];
    return node.empty() ? fallback : static_cast<int>(node);
}

std::string readString(const cv::FileStorage& fs, const char* key, const std::string& fallback) {
    const cv::FileNode node = fs[key];
    return node.empty() ? fallback : static_cast<std::string>(node);
}

}  // namespace

AppConfig defaultConfig() {
    return AppConfig{};
}

std::string modeToString(DetectMode mode) {
    switch (mode) {
        case DetectMode::Dark:
            return "dark";
        case DetectMode::Bright:
            return "bright";
        case DetectMode::Both:
        default:
            return "both";
    }
}

DetectMode modeFromString(const std::string& mode) {
    if (mode == "dark") {
        return DetectMode::Dark;
    }
    if (mode == "bright") {
        return DetectMode::Bright;
    }
    return DetectMode::Both;
}

std::string alignmentModeToString(AlignmentMode mode) {
    switch (mode) {
        case AlignmentMode::TopEdge:
            return "top_edge";
        case AlignmentMode::BottomEdge:
            return "bottom_edge";
        case AlignmentMode::FullBox:
        default:
            return "full_box";
    }
}

AlignmentMode alignmentModeFromString(const std::string& mode) {
    if (mode == "top_edge") {
        return AlignmentMode::TopEdge;
    }
    if (mode == "bottom_edge") {
        return AlignmentMode::BottomEdge;
    }
    return AlignmentMode::FullBox;
}

AppConfig loadConfig(const std::string& path) {
    AppConfig config = defaultConfig();
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        return config;
    }

    config.templateSize.width = readInt(fs, "template_width", config.templateSize.width);
    config.templateSize.height = readInt(fs, "template_height", config.templateSize.height);
    config.templateBoxOk = readInt(fs, "template_box_ok", config.templateBoxOk ? 1 : 0) != 0;
    config.params.mode = modeFromString(readString(fs, "mode", modeToString(config.params.mode)));
    config.params.alignmentMode = alignmentModeFromString(readString(
        fs,
        "alignment_mode",
        alignmentModeToString(config.params.alignmentMode)
    ));
    config.params.backgroundKernel = readInt(fs, "background_kernel", config.params.backgroundKernel);
    config.params.darkDelta = readInt(fs, "dark_delta", config.params.darkDelta);
    config.params.brightDelta = readInt(fs, "bright_delta", config.params.brightDelta);
    const int legacyMinArea = readInt(fs, "min_area", config.params.darkMinArea);
    const int legacyMaxArea = readInt(fs, "max_area", config.params.darkMaxArea);
    config.params.darkMinArea = readInt(fs, "dark_min_area", legacyMinArea);
    config.params.darkMaxArea = readInt(fs, "dark_max_area", legacyMaxArea);
    config.params.brightMinArea = readInt(fs, "bright_min_area", legacyMinArea);
    config.params.brightMaxArea = readInt(fs, "bright_max_area", legacyMaxArea);
    config.params.edgeMargin = readInt(fs, "edge_margin", config.params.edgeMargin);
    config.params.boxThreshold = readInt(fs, "box_threshold", config.params.boxThreshold);
    config.params.alignmentMaxDimension = readInt(fs, "alignment_max_dimension", config.params.alignmentMaxDimension);
    config.params.morphOpen = readInt(fs, "morph_open", config.params.morphOpen);
    config.params.morphClose = readInt(fs, "morph_close", config.params.morphClose);

    const cv::FileNode quad = fs["template_box_quad"];
    if (!quad.empty() && quad.isSeq()) {
        config.templateBoxQuad.clear();
        for (const auto& pointNode : quad) {
            const float x = static_cast<float>(pointNode["x"]);
            const float y = static_cast<float>(pointNode["y"]);
            config.templateBoxQuad.emplace_back(x, y);
        }
    }

    const cv::FileNode polygons = fs["polygons"];
    if (!polygons.empty() && polygons.isSeq()) {
        config.detectionPolygons.clear();
        for (const auto& polygonNode : polygons) {
            std::vector<cv::Point> polygon;
            for (const auto& pointNode : polygonNode) {
                const int x = static_cast<int>(pointNode["x"]);
                const int y = static_cast<int>(pointNode["y"]);
                polygon.emplace_back(x, y);
            }
            if (polygon.size() >= 3) {
                config.detectionPolygons.push_back(std::move(polygon));
            }
        }
    }
    return config;
}

void saveConfig(const std::string& path, const AppConfig& config) {
    const std::filesystem::path configPath(path);
    if (configPath.has_parent_path()) {
        std::filesystem::create_directories(configPath.parent_path());
    }

    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    fs << "template_width" << config.templateSize.width;
    fs << "template_height" << config.templateSize.height;
    fs << "template_box_ok" << static_cast<int>(config.templateBoxOk);
    fs << "template_box_quad" << "[";
    for (const auto& point : config.templateBoxQuad) {
        fs << "{" << "x" << point.x << "y" << point.y << "}";
    }
    fs << "]";
    fs << "mode" << modeToString(config.params.mode);
    fs << "alignment_mode" << alignmentModeToString(config.params.alignmentMode);
    fs << "background_kernel" << config.params.backgroundKernel;
    fs << "dark_delta" << config.params.darkDelta;
    fs << "bright_delta" << config.params.brightDelta;
    fs << "dark_min_area" << config.params.darkMinArea;
    fs << "dark_max_area" << config.params.darkMaxArea;
    fs << "bright_min_area" << config.params.brightMinArea;
    fs << "bright_max_area" << config.params.brightMaxArea;
    fs << "edge_margin" << config.params.edgeMargin;
    fs << "box_threshold" << config.params.boxThreshold;
    fs << "alignment_max_dimension" << config.params.alignmentMaxDimension;
    fs << "morph_open" << config.params.morphOpen;
    fs << "morph_close" << config.params.morphClose;
    fs << "polygons" << "[";
    for (const auto& polygon : config.detectionPolygons) {
        fs << "[";
        for (const auto& point : polygon) {
            fs << "{" << "x" << point.x << "y" << point.y << "}";
        }
        fs << "]";
    }
    fs << "]";
}

}  // namespace color_spot
