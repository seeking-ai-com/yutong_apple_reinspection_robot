#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace color_spot {

enum class DetectMode {
    Dark,
    Bright,
    Both,
};

enum class AlignmentMode {
    FullBox,
    TopEdge,
    BottomEdge,
};

struct DetectorParams {
    DetectMode mode = DetectMode::Both;
    AlignmentMode alignmentMode = AlignmentMode::FullBox;
    int backgroundKernel = 17;
    int darkDelta = 12;
    int brightDelta = 12;
    int darkMinArea = 1;
    int darkMaxArea = 600;
    int brightMinArea = 1;
    int brightMaxArea = 600;
    int edgeMargin = 3;
    int boxThreshold = 38;
    int alignmentMaxDimension = 1024;
    int morphOpen = 1;
    int morphClose = 1;
};

struct AppConfig {
    DetectorParams params;
    cv::Size templateSize;
    bool templateBoxOk = false;
    std::vector<cv::Point2f> templateBoxQuad;
    std::vector<std::vector<cv::Point>> detectionPolygons = {
        {
            {200, 120},
            {1350, 120},
            {1350, 650},
            {200, 650},
        },
    };
};

AppConfig defaultConfig();
AppConfig loadConfig(const std::string& path);
void saveConfig(const std::string& path, const AppConfig& config);

std::string modeToString(DetectMode mode);
DetectMode modeFromString(const std::string& mode);
std::string alignmentModeToString(AlignmentMode mode);
AlignmentMode alignmentModeFromString(const std::string& mode);

}  // namespace color_spot
