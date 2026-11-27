#include "color_spot/detector.hpp"

#if __has_include(<opencv2/geometry/2d.hpp>)
#include <opencv2/geometry/2d.hpp>
#endif
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace color_spot {
namespace {

int oddKernel(int value, int maxSize) {
    value = std::max(3, value);
    if (value % 2 == 0) {
        ++value;
    }
    maxSize = std::max(3, maxSize);
    if (maxSize % 2 == 0) {
        --maxSize;
    }
    return std::max(3, std::min(value, maxSize));
}

int oddKernelNoUpperLimit(int value) {
    value = std::max(3, value);
    if (value % 2 == 0) {
        ++value;
    }
    return value;
}

std::vector<cv::Point2f> orderQuadPoints(const std::vector<cv::Point2f>& points) {
    std::vector<cv::Point2f> pts = points;
    cv::Point2f center(0.0F, 0.0F);
    for (const auto& point : pts) {
        center += point;
    }
    center.x /= static_cast<float>(pts.size());
    center.y /= static_cast<float>(pts.size());

    std::sort(pts.begin(), pts.end(), [center](const cv::Point2f& a, const cv::Point2f& b) {
        return std::atan2(a.y - center.y, a.x - center.x) < std::atan2(b.y - center.y, b.x - center.x);
    });

    auto start = std::min_element(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x + a.y < b.x + b.y;
    });
    std::rotate(pts.begin(), start, pts.end());

    const cv::Point2f edge1 = pts[1] - pts[0];
    const cv::Point2f edge2 = pts[2] - pts[1];
    if (edge1.x * edge2.y - edge1.y * edge2.x < 0.0F) {
        pts = {pts[0], pts[3], pts[2], pts[1]};
    }
    return pts;
}

std::vector<cv::Point2f> fullImageQuad(const cv::Mat& image) {
    const int width = image.cols;
    const int height = image.rows;
    return {
        {0.0F, 0.0F},
        {static_cast<float>(width - 1), 0.0F},
        {static_cast<float>(width - 1), static_cast<float>(height - 1)},
        {0.0F, static_cast<float>(height - 1)},
    };
}

bool largestContour(const cv::Mat& mask, double minArea, std::vector<cv::Point>& contourOut) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        return false;
    }

    auto best = std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
        return cv::contourArea(a) < cv::contourArea(b);
    });
    if (cv::contourArea(*best) < minArea) {
        return false;
    }
    contourOut = std::move(*best);
    return true;
}

bool findBoxQuadGray(
    const cv::Mat& gray,
    const DetectorParams& params,
    int morphologyKernelSize,
    std::vector<cv::Point2f>& quadOut
) {
    cv::Mat mask;
    cv::threshold(gray, mask, params.boxThreshold, 255, cv::THRESH_BINARY);
    const int kernelSize = oddKernel(morphologyKernelSize, std::min(gray.rows, gray.cols));
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {kernelSize, kernelSize});
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel, {-1, -1}, 2);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel, {-1, -1}, 1);

    std::vector<cv::Point> contour;
    const double minArea = std::max(500.0, static_cast<double>(gray.rows) * gray.cols * 0.05);
    if (!largestContour(mask, minArea, contour)) {
        return false;
    }

    const double peri = cv::arcLength(contour, true);
    std::vector<cv::Point> approx;
    for (double eps : {0.01, 0.015, 0.02, 0.03, 0.05}) {
        cv::approxPolyDP(contour, approx, eps * peri, true);
        if (approx.size() == 4) {
            quadOut.clear();
            quadOut.reserve(4);
            for (const auto& point : approx) {
                quadOut.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
            }
            quadOut = orderQuadPoints(quadOut);
            return true;
        }
    }

    cv::RotatedRect rect = cv::minAreaRect(contour);
    cv::Point2f points[4];
    rect.points(points);
    quadOut.assign(points, points + 4);
    quadOut = orderQuadPoints(quadOut);
    return true;
}

cv::Mat toGray(const cv::Mat& image) {
    if (image.channels() == 1) {
        return image;
    }

    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::invalid_argument("image must have 1, 3, or 4 channels");
    }
    return gray;
}

bool findBoxQuad(const cv::Mat& image, const DetectorParams& params, std::vector<cv::Point2f>& quadOut) {
    return findBoxQuadGray(toGray(image), params, 7, quadOut);
}

bool findBoxQuadFast(const cv::Mat& gray, const DetectorParams& params, std::vector<cv::Point2f>& quadOut) {
    const int longestSide = std::max(gray.cols, gray.rows);
    const int maxDimension = params.alignmentMaxDimension;
    if (maxDimension <= 0 || longestSide <= maxDimension) {
        return findBoxQuadGray(gray, params, 7, quadOut);
    }

    const double scale = static_cast<double>(maxDimension) / longestSide;
    const cv::Size smallSize(
        std::max(1, cvRound(gray.cols * scale)),
        std::max(1, cvRound(gray.rows * scale))
    );
    cv::Mat smallGray;
    cv::resize(gray, smallGray, smallSize, 0.0, 0.0, cv::INTER_AREA);

    std::vector<cv::Point2f> smallQuad;
    const int scaledKernel = std::max(3, cvRound(7.0 * scale));
    if (!findBoxQuadGray(smallGray, params, scaledKernel, smallQuad)) {
        return findBoxQuadGray(gray, params, 7, quadOut);
    }

    const float scaleX = static_cast<float>(gray.cols) / smallGray.cols;
    const float scaleY = static_cast<float>(gray.rows) / smallGray.rows;
    quadOut.clear();
    quadOut.reserve(smallQuad.size());
    for (const auto& point : smallQuad) {
        quadOut.emplace_back(point.x * scaleX, point.y * scaleY);
    }

    return true;
}

cv::Mat similarityMatrixFromEdge(
    const cv::Point2f& sourceStart,
    const cv::Point2f& sourceEnd,
    const cv::Point2f& targetStart,
    const cv::Point2f& targetEnd
) {
    const cv::Point2f sourceVector = sourceEnd - sourceStart;
    const cv::Point2f targetVector = targetEnd - targetStart;
    const double sourceLengthSq =
        static_cast<double>(sourceVector.x) * sourceVector.x +
        static_cast<double>(sourceVector.y) * sourceVector.y;
    if (sourceLengthSq <= 1.0) {
        throw std::runtime_error("source edge too short for alignment");
    }

    const double a =
        (static_cast<double>(targetVector.x) * sourceVector.x +
         static_cast<double>(targetVector.y) * sourceVector.y) /
        sourceLengthSq;
    const double b =
        (static_cast<double>(targetVector.y) * sourceVector.x -
         static_cast<double>(targetVector.x) * sourceVector.y) /
        sourceLengthSq;
    const double tx = targetStart.x - a * sourceStart.x + b * sourceStart.y;
    const double ty = targetStart.y - b * sourceStart.x - a * sourceStart.y;

    cv::Mat matrix = cv::Mat::eye(3, 3, CV_64F);
    matrix.at<double>(0, 0) = a;
    matrix.at<double>(0, 1) = -b;
    matrix.at<double>(0, 2) = tx;
    matrix.at<double>(1, 0) = b;
    matrix.at<double>(1, 1) = a;
    matrix.at<double>(1, 2) = ty;
    return matrix;
}

cv::Mat bottomEdgeSimilarityMatrix(
    const std::vector<cv::Point2f>& sourceQuad,
    const std::vector<cv::Point2f>& targetQuad
) {
    return similarityMatrixFromEdge(sourceQuad[3], sourceQuad[2], targetQuad[3], targetQuad[2]);
}

cv::Mat topEdgeSimilarityMatrix(
    const std::vector<cv::Point2f>& sourceQuad,
    const std::vector<cv::Point2f>& targetQuad
) {
    return similarityMatrixFromEdge(sourceQuad[0], sourceQuad[1], targetQuad[0], targetQuad[1]);
}

cv::Mat buildDetectionMask(cv::Size size, const std::vector<std::vector<cv::Point>>& polygons) {
    cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);
    for (const auto& polygon : polygons) {
        if (polygon.size() < 3) {
            continue;
        }
        std::vector<cv::Point> clipped;
        clipped.reserve(polygon.size());
        for (const auto& point : polygon) {
            clipped.emplace_back(
                std::clamp(point.x, 0, size.width - 1),
                std::clamp(point.y, 0, size.height - 1)
            );
        }
        const std::vector<std::vector<cv::Point>> polys = {clipped};
        cv::fillPoly(mask, polys, cv::Scalar(255));
    }
    return mask;
}

cv::Rect clampRect(const cv::Rect& rect, cv::Size size) {
    const int left = std::clamp(rect.x, 0, size.width);
    const int top = std::clamp(rect.y, 0, size.height);
    const int right = std::clamp(rect.x + rect.width, 0, size.width);
    const int bottom = std::clamp(rect.y + rect.height, 0, size.height);
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

cv::Rect mapRectToSource(const cv::Rect& rect, const cv::Mat& templateToSource, cv::Size sourceSize) {
    std::vector<cv::Point2f> alignedCorners = {
        {static_cast<float>(rect.x), static_cast<float>(rect.y)},
        {static_cast<float>(rect.x + rect.width), static_cast<float>(rect.y)},
        {static_cast<float>(rect.x + rect.width), static_cast<float>(rect.y + rect.height)},
        {static_cast<float>(rect.x), static_cast<float>(rect.y + rect.height)},
    };
    std::vector<cv::Point2f> sourceCorners;
    cv::perspectiveTransform(alignedCorners, sourceCorners, templateToSource);
    return clampRect(cv::boundingRect(sourceCorners), sourceSize);
}

void mapDefectsToSource(std::vector<Defect>& defects, const cv::Mat& templateToSource, cv::Size sourceSize) {
    for (auto& defect : defects) {
        defect.bbox = mapRectToSource(defect.bbox, templateToSource, sourceSize);
    }
}

cv::Mat erodeInner(const cv::Mat& mask, const DetectorParams& params) {
    if (params.edgeMargin <= 0) {
        return mask.clone();
    }
    cv::Mat eroded;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
    cv::erode(mask, eroded, kernel, {-1, -1}, std::min(params.edgeMargin, 4), cv::BORDER_CONSTANT, cv::Scalar(0));
    if (cv::countNonZero(eroded) >= 10) {
        return eroded;
    }
    return mask.clone();
}

cv::Rect maskBoundingRect(const cv::Mat& mask) {
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    if (points.empty()) {
        return {0, 0, mask.cols, mask.rows};
    }
    return cv::boundingRect(points);
}

cv::Mat localBackground(
    const cv::Mat& gray,
    const cv::Mat& outsideMask,
    const cv::Mat& innerMask,
    bool hasInnerMaskPixels,
    const DetectorParams& params
) {
    const double meanValue = hasInnerMaskPixels ? cv::mean(gray, innerMask)[0] : cv::mean(gray)[0];
    const uchar fillValue = cv::saturate_cast<uchar>(std::round(meanValue));

    cv::Mat validMask;
    cv::bitwise_not(outsideMask, validMask);

    cv::Mat gray32;
    cv::Mat validMask32;
    gray.convertTo(gray32, CV_32F);
    validMask.convertTo(validMask32, CV_32F, 1.0 / 255.0);

    const cv::Mat maskedGray = gray32.mul(validMask32);

    const int kernel = oddKernelNoUpperLimit(params.backgroundKernel);
    const int pad = kernel / 2 + 2;
    cv::Mat paddedGray;
    cv::Mat paddedMask;
    cv::copyMakeBorder(maskedGray, paddedGray, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::copyMakeBorder(validMask32, paddedMask, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::Mat graySum;
    cv::Mat weightSum;
    cv::blur(paddedGray, graySum, {kernel, kernel});
    cv::blur(paddedMask, weightSum, {kernel, kernel});

    cv::Mat graySumRoi = graySum(cv::Rect(pad, pad, gray.cols, gray.rows));
    cv::Mat weightSumRoi = weightSum(cv::Rect(pad, pad, gray.cols, gray.rows));

    cv::Mat noSupport;
    cv::compare(weightSumRoi, 1.0e-6, noSupport, cv::CMP_LE);

    cv::Mat denominator = weightSumRoi.clone();
    denominator.setTo(1.0F, noSupport);

    cv::Mat background32;
    cv::divide(graySumRoi, denominator, background32);
    background32.setTo(static_cast<float>(fillValue), noSupport);

    cv::Mat background;
    background32.convertTo(background, gray.type());
    return background;
}

void applyMorph(cv::Mat& mask, const DetectorParams& params) {
    if (params.morphOpen > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3});
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel, {-1, -1}, params.morphOpen);
    }
    if (params.morphClose > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3});
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel, {-1, -1}, params.morphClose);
    }
}

int minAreaForType(const DetectorParams& params, Defect::Type type) {
    return type == Defect::Type::Dark ? params.darkMinArea : params.brightMinArea;
}

int maxAreaForType(const DetectorParams& params, Defect::Type type) {
    const int minArea = minAreaForType(params, type);
    const int configuredMax = type == Defect::Type::Dark ? params.darkMaxArea : params.brightMaxArea;
    return std::max(minArea, configuredMax);
}

bool acceptsAreaForType(const DetectorParams& params, Defect::Type type, int area) {
    return area >= minAreaForType(params, type) && area <= maxAreaForType(params, type);
}

std::vector<Defect> extractDefects(
    const cv::Mat& candidate,
    const cv::Mat& darkDiff,
    const cv::Mat& brightDiff,
    const DetectorParams& params,
    const cv::Point& offset,
    cv::Mat* acceptedCandidate
) {
    if (acceptedCandidate != nullptr) {
        *acceptedCandidate = cv::Mat::zeros(candidate.size(), CV_8UC1);
    }

    const int candidateCount = cv::countNonZero(candidate);
    if (candidateCount == 0) {
        return {};
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int labelCount = cv::connectedComponentsWithStats(candidate, labels, stats, centroids, 8);

    const bool doDark = params.mode == DetectMode::Dark || params.mode == DetectMode::Both;
    const bool doBright = params.mode == DetectMode::Bright || params.mode == DetectMode::Both;

    std::vector<uchar> accepted(labelCount, 0);
    std::vector<double> darkSums(labelCount, 0.0);
    std::vector<double> brightSums(labelCount, 0.0);

    if (candidateCount < static_cast<int>(candidate.total() / 8)) {
        std::vector<cv::Point> candidatePoints;
        cv::findNonZero(candidate, candidatePoints);
        for (const cv::Point& point : candidatePoints) {
            const int label = labels.at<int>(point);
            if (label <= 0) {
                continue;
            }
            if (doDark) {
                darkSums[label] += darkDiff.at<uchar>(point);
            }
            if (doBright) {
                brightSums[label] += brightDiff.at<uchar>(point);
            }
        }
    } else {
        for (int y = 0; y < labels.rows; ++y) {
            const int* labelRow = labels.ptr<int>(y);
            const uchar* darkRow = darkDiff.ptr<uchar>(y);
            const uchar* brightRow = brightDiff.ptr<uchar>(y);
            for (int x = 0; x < labels.cols; ++x) {
                const int label = labelRow[x];
                if (label <= 0) {
                    continue;
                }
                if (doDark) {
                    darkSums[label] += darkRow[x];
                }
                if (doBright) {
                    brightSums[label] += brightRow[x];
                }
            }
        }
    }

    std::vector<Defect> defects;
    for (int label = 1; label < labelCount; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);

        const double darkMean = doDark ? darkSums[label] / area : 0.0;
        const double brightMean = doBright ? brightSums[label] / area : 0.0;
        const Defect::Type type = darkMean >= brightMean ? Defect::Type::Dark : Defect::Type::Bright;
        if (!acceptsAreaForType(params, type, area)) {
            continue;
        }
        accepted[label] = 1;

        Defect defect;
        defect.type = type;
        defect.area = area;
        defect.bbox = cv::Rect(
            stats.at<int>(label, cv::CC_STAT_LEFT),
            stats.at<int>(label, cv::CC_STAT_TOP),
            stats.at<int>(label, cv::CC_STAT_WIDTH),
            stats.at<int>(label, cv::CC_STAT_HEIGHT)
        ) + offset;
        defects.push_back(defect);
    }

    if (acceptedCandidate != nullptr) {
        for (int y = 0; y < labels.rows; ++y) {
            const int* labelRow = labels.ptr<int>(y);
            uchar* acceptedRow = acceptedCandidate->ptr<uchar>(y);
            for (int x = 0; x < labels.cols; ++x) {
                const int label = labelRow[x];
                acceptedRow[x] = label > 0 && accepted[label] ? 255 : 0;
            }
        }
    }
    return defects;
}

}  // namespace

void setTemplateGeometryFromImage(AppConfig& config, const cv::Mat& templateImage) {
    if (templateImage.empty()) {
        throw std::invalid_argument("template image is empty");
    }
    config.templateSize = templateImage.size();
    config.templateBoxOk = findBoxQuad(templateImage, config.params, config.templateBoxQuad);
    if (!config.templateBoxOk) {
        config.templateBoxQuad = fullImageQuad(templateImage);
    }
}

Detector::Detector(AppConfig config)
    : config_(std::move(config)) {
    templateSize_ = config_.templateSize;
    if (templateSize_.width <= 0 || templateSize_.height <= 0 || config_.templateBoxQuad.size() != 4) {
        throw std::invalid_argument("template geometry missing; save template features first");
    }
    templateBoxQuad_ = orderQuadPoints(config_.templateBoxQuad);
    templateBoxOk_ = config_.templateBoxOk;
    detectMask_ = buildDetectionMask(templateSize_, config_.detectionPolygons);
    innerMask_ = erodeInner(detectMask_, config_.params);
    detectRoi_ = maskBoundingRect(detectMask_);
    detectMaskRoi_ = detectMask_(detectRoi_).clone();
    innerMaskRoi_ = innerMask_(detectRoi_).clone();
    cv::bitwise_not(detectMaskRoi_, outsideMaskRoi_);
    hasInnerMaskPixels_ = cv::countNonZero(innerMaskRoi_) > 0;
    roiShift_ = cv::Mat::eye(3, 3, CV_64F);
    roiShift_.at<double>(0, 2) = -static_cast<double>(detectRoi_.x);
    roiShift_.at<double>(1, 2) = -static_cast<double>(detectRoi_.y);
}

Detector::Detector(const cv::Mat& templateImage, AppConfig config)
    : Detector([&]() {
        setTemplateGeometryFromImage(config, templateImage);
        return config;
    }()) {}

DetectionResult Detector::detect(const cv::Mat& image) const {
    return detectInternal(image, nullptr, nullptr);
}

DetectionResult Detector::detectInternal(const cv::Mat& image, cv::Mat* alignedOut, cv::Mat* candidateOut) const {
    if (image.empty()) {
        throw std::invalid_argument("image is empty");
    }

    const auto started = std::chrono::steady_clock::now();

    const cv::Mat sourceGray = toGray(image);
    std::vector<cv::Point2f> sourceBox;
    const bool sourceBoxOk = findBoxQuadFast(sourceGray, config_.params, sourceBox);
    if (!sourceBoxOk) {
        sourceBox = fullImageQuad(image);
    }

    const std::vector<cv::Point2f> orderedSourceBox = orderQuadPoints(sourceBox);
    cv::Mat matrix;
    cv::Mat templateToSource;
    if (config_.params.alignmentMode == AlignmentMode::TopEdge) {
        matrix = topEdgeSimilarityMatrix(orderedSourceBox, templateBoxQuad_);
        templateToSource = topEdgeSimilarityMatrix(templateBoxQuad_, orderedSourceBox);
    } else if (config_.params.alignmentMode == AlignmentMode::BottomEdge) {
        matrix = bottomEdgeSimilarityMatrix(orderedSourceBox, templateBoxQuad_);
        templateToSource = bottomEdgeSimilarityMatrix(templateBoxQuad_, orderedSourceBox);
    } else {
        matrix = cv::getPerspectiveTransform(orderedSourceBox, templateBoxQuad_);
        templateToSource = cv::getPerspectiveTransform(templateBoxQuad_, orderedSourceBox);
    }
    cv::Mat aligned;
    cv::Mat alignedRoi;
    if (alignedOut != nullptr) {
        cv::warpPerspective(
            image,
            aligned,
            matrix,
            templateSize_,
            cv::INTER_LINEAR,
            cv::BORDER_CONSTANT,
            cv::Scalar(0, 0, 0)
        );
        alignedRoi = aligned(detectRoi_);
    } else {
        const cv::Mat roiMatrix = roiShift_ * matrix;
        cv::warpPerspective(
            sourceGray,
            alignedRoi,
            roiMatrix,
            detectRoi_.size(),
            cv::INTER_LINEAR,
            cv::BORDER_CONSTANT,
            cv::Scalar(0, 0, 0)
        );
    }
    cv::Mat gray;
    if (alignedRoi.channels() == 1) {
        gray = alignedRoi;
    } else {
        gray = toGray(alignedRoi);
    }

    const cv::Mat bg = localBackground(
        gray,
        outsideMaskRoi_,
        innerMaskRoi_,
        hasInnerMaskPixels_,
        config_.params
    );

    cv::Mat darkDiff;
    cv::Mat brightDiff;
    cv::subtract(bg, gray, darkDiff);
    cv::subtract(gray, bg, brightDiff);

    cv::Mat candidate = cv::Mat::zeros(gray.size(), CV_8UC1);
    const auto& params = config_.params;
    if (params.mode == DetectMode::Dark || params.mode == DetectMode::Both) {
        cv::Mat darkCandidate;
        cv::threshold(darkDiff, darkCandidate, params.darkDelta, 255, cv::THRESH_BINARY);
        cv::bitwise_and(darkCandidate, innerMaskRoi_, darkCandidate);
        cv::bitwise_or(candidate, darkCandidate, candidate);
    }
    if (params.mode == DetectMode::Bright || params.mode == DetectMode::Both) {
        cv::Mat brightCandidate;
        cv::threshold(brightDiff, brightCandidate, params.brightDelta, 255, cv::THRESH_BINARY);
        cv::bitwise_and(brightCandidate, innerMaskRoi_, brightCandidate);
        cv::bitwise_or(candidate, brightCandidate, candidate);
    }

    applyMorph(candidate, params);

    cv::Mat acceptedCandidate;
    std::vector<Defect> defects = extractDefects(
        candidate,
        darkDiff,
        brightDiff,
        params,
        detectRoi_.tl(),
        candidateOut != nullptr ? &acceptedCandidate : nullptr
    );
    mapDefectsToSource(defects, templateToSource, image.size());

    const auto finished = std::chrono::steady_clock::now();

    DetectionResult result;
    result.alignmentOk = sourceBoxOk && templateBoxOk_;
    result.elapsedMs = std::chrono::duration<double, std::milli>(finished - started).count();
    result.defects = std::move(defects);
    if (alignedOut != nullptr) {
        *alignedOut = aligned;
    }
    if (candidateOut != nullptr) {
        *candidateOut = cv::Mat::zeros(templateSize_, CV_8UC1);
        acceptedCandidate.copyTo((*candidateOut)(detectRoi_));
    }
    return result;
}

}  // namespace color_spot
