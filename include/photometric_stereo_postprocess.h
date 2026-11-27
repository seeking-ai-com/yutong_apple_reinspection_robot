#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

namespace ps {

std::vector<cv::Mat> apply_intensity_compensation(const std::vector<cv::Mat>& images,
                                                  const std::vector<double>& brightness,
                                                  const std::vector<double>& contrast,
                                                  bool enable = true);

cv::Mat max_fusion(const std::vector<cv::Mat>& images);
cv::Mat gray_fusion(const std::vector<cv::Mat>& images, const std::vector<double>& weights = {});
cv::Mat color_fusion(const std::vector<cv::Mat>& images, const std::vector<int>& order = {0,1,2});

cv::Mat visualize_height_field(const cv::Mat& height);
cv::Mat visualize_float_image(const cv::Mat& image, const std::string& method = "percentile", double p_low = 1.0, double p_high = 99.0);

cv::Mat make_curvature_contrast_map(const cv::Mat& mean_curvature,
                                    double highpass_sigma = 24.0,
                                    bool use_abs = true,
                                    bool enhance = true,
                                    double p_low = 1.0,
                                    double p_high = 99.0,
                                    double gamma = 0.8,
                                    bool sharpen = false,
                                    double sharpen_sigma = 1.2,
                                    double sharpen_amount = 0.8);

cv::Mat make_relative_height_map(const cv::Mat& height_field,
                                 double highpass_sigma = 96.0,
                                 bool enhance = true,
                                 double p_low = 1.0,
                                 double p_high = 99.0,
                                 double gamma = 0.8,
                                 bool sharpen = false,
                                 double sharpen_sigma = 1.5,
                                 double sharpen_amount = 0.9,
                                 bool clahe = false,
                                 double clahe_clip = 2.0,
                                 cv::Size clahe_grid = cv::Size(8, 8));

cv::Mat make_high_frequency_texture_map(const cv::Mat& height_field,
                                        double low_sigma = 1.5,
                                        double high_sigma = 6.0,
                                        bool use_abs = true,
                                        bool signed_center = false,
                                        double p_low = 1.0,
                                        double p_high = 99.0,
                                        double gamma = 0.8,
                                        bool clahe = true,
                                        double clahe_clip = 2.0,
                                        cv::Size clahe_grid = cv::Size(8, 8),
                                        double denoise_sigma = 0.0);

void save_default_contrast_maps(const cv::Mat& height_field,
                                const cv::Mat& mean_curvature,
                                const std::string& out_dir,
                                bool enable = true,
                                bool hard_detail = true);

} // namespace ps
