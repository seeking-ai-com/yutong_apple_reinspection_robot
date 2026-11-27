#pragma once

#include "color_spot/config.hpp"

#include <opencv2/core.hpp>

#include <vector>

namespace color_spot {

struct Defect {
    enum class Type {
        Dark,
        Bright,
    };

    Type type = Type::Dark;
    int area = 0;
    cv::Rect bbox;
};

struct DetectionResult {
    bool alignmentOk = false;
    double elapsedMs = 0.0;
    std::vector<Defect> defects;
};

struct DebugDetectionResult {
    DetectionResult result;
    cv::Mat alignedImage;
    cv::Mat detectionMaskImage;
    cv::Mat boxLocationImage;
    cv::Mat resultImage;
};

class Detector {
public:
    explicit Detector(AppConfig config);
    Detector(const cv::Mat& templateImage, AppConfig config);

    DetectionResult detect(const cv::Mat& image) const;
    DebugDetectionResult detectDebug(const cv::Mat& image) const;

private:
    DetectionResult detectInternal(const cv::Mat& image, cv::Mat* alignedOut, cv::Mat* candidateOut) const;

    AppConfig config_;
    cv::Size templateSize_;
    std::vector<cv::Point2f> templateBoxQuad_;
    bool templateBoxOk_ = false;
    cv::Mat detectMask_;
    cv::Mat innerMask_;
    cv::Rect detectRoi_;
    cv::Mat detectMaskRoi_;
    cv::Mat innerMaskRoi_;
    cv::Mat outsideMaskRoi_;
    cv::Mat roiShift_;
    bool hasInnerMaskPixels_ = false;
};

void setTemplateGeometryFromImage(AppConfig& config, const cv::Mat& templateImage);

}  // namespace color_spot
