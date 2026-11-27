#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

namespace ps {

struct PhotometricStereoResult {
    cv::Mat height_field;   // CV_32F
    cv::Mat gradient;       // CV_32FC2 (row, col) = (q, p)
    cv::Mat albedo;         // CV_32F
    cv::Mat normals;        // CV_32FC3 (optional)
};

cv::Mat angles_to_light_dirs(const std::vector<double>& slants_deg,
                              const std::vector<double>& tilts_deg);

PhotometricStereoResult photometric_stereo(const std::vector<cv::Mat>& images,
                                           const std::vector<double>& slants,
                                           const std::vector<double>& tilts,
                                           const std::vector<std::string>& result_type,
                                           const std::string& reconstruction_method,
                                           const std::vector<std::string>& gen_param_name = {},
                                           const std::vector<double>& gen_param_value = {});

cv::Mat reconstruct_height_field_from_gradient(const cv::Mat& gradient,
                                               const std::string& method = "poisson");

cv::Mat derivate_vector_field(const cv::Mat& vector_field,
                              double sigma = 1.0,
                              const std::string& component = "mean_curvature");

cv::Mat derivate_gauss(const cv::Mat& image,
                       double sigma = 1.0,
                       const std::string& component = "none");

}  // namespace ps
