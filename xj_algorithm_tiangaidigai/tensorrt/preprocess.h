#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include "model.h"
struct AffineMatrix {
  float value[6];
};

class PreProcessGpu{
public:

 PreProcessGpu(int max_image_size);
 ~PreProcessGpu();
void cuda_preprocess(const uint8_t* src, int src_width, int src_height,
                     float* dst, int dst_width, int dst_height,
                     cudaStream_t stream);
void cuda_batch_preprocess(const std::vector<cv::Mat>& img_batch, float* dst, int dst_width, int dst_height, cudaStream_t stream);
// void cuda_preprocess_destroy();
// static void warpaffine_kernel(
//     uint8_t* src, int src_line_size, int src_width,
//     int src_height, float* dst, int dst_width,
//     int dst_height, uint8_t const_value_st,
//     AffineMatrix d2s, int edge);
private:
  uint8_t* img_buffer_host;
  uint8_t* img_buffer_device;
};