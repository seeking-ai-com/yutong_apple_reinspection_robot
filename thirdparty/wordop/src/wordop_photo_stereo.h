#pragma once

#include <opencv2/opencv.hpp>
#include <array>
#include <vector>
#include <vector_types.h>

namespace wordop {

struct RunnerConfig {
    int crop_alignment = 512;
    int light_modes[4] = {1, 2, 3, 4};
    int brightness = 242;
    int contrast_gain = 450;
    int filter_radius = 4;
    double filter_eps = 0.01;
};

struct PhotometricStereoOutputs {
    cv::Mat dst0;
    cv::Mat dst1;
    cv::Mat dst2_color;
    cv::Mat dst3;
    cv::Mat dst4_reflectance;
    cv::Mat dst5;
    cv::Mat contrast_output;
};

class PhotometricStereoRunner {
public:
    PhotometricStereoRunner() = default;
    ~PhotometricStereoRunner();

    PhotometricStereoOutputs run(const std::vector<cv::Mat>& input_images, const RunnerConfig& config);

private:
    struct BufferCacheKey {
        int rows = 0;
        int cols = 0;
        int crop_alignment = 0;
        std::array<int, 4> light_modes = {0, 0, 0, 0};
    };

    struct Buffers {
        int rows = 0;
        int cols = 0;
        int elem_size = 1;
        int size = 0;
        int bytes = 0;
        int m = 0;
        int n = 0;
        int count = 4;
        int l_rows = 3;
        int l_cols = 4;
        int row0 = 0;
        int col0 = 0;
        int lt2 = 0;
        bool usemask = false;
        int filter_params[2] = {5, 200};
        int mode[3] = {0, 5, 0};
        int env_flag = 0;
        double min_max[18] = {};
        double op[5] = {1, 1, 1, 1, 1};
        float* hgpu_uf = nullptr;
        float* sub_vf = nullptr;
        uchar3* stereo_8uc = nullptr;
        float* stereo_gaussf = nullptr;
        uchar* gpu_mat0_ptr = nullptr;
        float* gpu_mat_l_ptr = nullptr;
        unsigned char* datain = nullptr;
        uchar* datacudain = nullptr;
        unsigned char* out_img = nullptr;
        unsigned char* allocated_memory = nullptr;
        float* device_data = nullptr;
        float* device_data1 = nullptr;
        float* device_data2 = nullptr;
        float* device_data3 = nullptr;
        float* light_matrix = nullptr;
    };

    static std::vector<cv::Mat> splitImageByRowInterleaved(const cv::Mat& merge_image, int n);
    void prepare_inputs(const std::vector<cv::Mat>& input_images, const RunnerConfig& config);
    BufferCacheKey build_cache_key(const RunnerConfig& config) const;
    bool is_same_cache_key(const BufferCacheKey& lhs, const BufferCacheKey& rhs) const;
    void initialize_buffers(const RunnerConfig& config);
    void process(const RunnerConfig& config);
    void release();

    static std::vector<cv::Mat> wrap_output_images(int rows, int cols, unsigned char* out_img, unsigned char* color_output);
    static PhotometricStereoOutputs map_outputs(const std::vector<cv::Mat>& raw_outputs);
    static void fill_min_max(double (&min_max)[18]);

    Buffers buffers_{};
    BufferCacheKey active_cache_key_{};
    bool buffers_initialized_ = false;
    std::vector<cv::Mat> input_images_;
    std::vector<cv::Mat> output_images_;
};

}  // namespace wordop
