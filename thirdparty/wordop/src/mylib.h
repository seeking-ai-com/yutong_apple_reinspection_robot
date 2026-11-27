#pragma once

#include <cuda_runtime.h>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudalegacy.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/phase_unwrapping.hpp>
#include <opencv2/structured_light.hpp>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace std;

extern "C" void initializeDeviceAndStream(int mode1);
extern "C" void SayHello();
extern "C" void hello(int a, int b, int& c);
extern "C" void addd(int& a, int& b, int& c);
extern "C" void* Allocatememcpy(unsigned char* datain, const unsigned char* data1, size_t bytes);
extern "C" cudaError_t AllocatecudaMemcpy(unsigned char* datacudain, const unsigned char* datain, size_t size);
extern "C" unsigned char* AllocateMemory(size_t bytes);
extern "C" void* Allocatememcpy(unsigned char* datain, const unsigned char* data1, size_t bytes);
extern "C" float* AllocateMemoryfloat(int bytes);
extern "C" cudaError_t AllocateDeviceMemoryfloat(float** devicePtr, size_t size);
extern "C" cudaError_t AllocateDeviceMemoryuchar(uchar** gpuMat0_ptr, size_t size);
extern "C" cudaError_t AllocateDeviceMemoryuchar3(uchar3** gpuMat0_ptr, size_t size);

typedef void(*FREEMEMORY_FUNC)(void* ptr);
typedef cudaError_t(*CUDAFREEMEORY_FUNC)(void* devicePtr);

extern "C" cudaError_t AllocateDeviceMemoryfloat(float** devicePtr, size_t size);
extern "C" cudaError_t AllocateDeviceMemoryuchar(uchar** gpuMat0_ptr, size_t size);
extern "C" cudaError_t AllocateDeviceMemoryuchar3(uchar3** gpuMat0_ptr, size_t size);
extern "C" cudaError_t allocateHostMemory(unsigned char** inputImgs, size_t sizeOfData);
extern "C" cudaError_t freeHostMemory(unsigned char* inputImgs);

extern "C" void calculateLH(int L1_mod, int L2_mod, int L3_mod, int L4_mod, cv::Mat& L);
extern "C" void calculateGH(cv::cuda::GpuMat& Hgpu_v, cv::cuda::GpuMat& Hgpu_u, float* earth);

extern "C" void initializeImages(std::vector<uchar*>& gpuAddresses,
    const std::vector<uchar*>& imageDatas,
    int& rows, int& cols);

extern "C" void ImreadAndProcessImages(uchar* indata1, uchar* indata2, uchar* indata3, uchar* indata4,
    vector<uchar*>& imageDatas, int channel, uchar* data1, uchar* data2, uchar* data3, uchar* data4,
    size_t& bytes, const int& ROWS, const int& COLS, const int& elemSize);

extern "C" void CalculateLH(int L1_mod, int L2_mod, int L3_mod, int L4_mod, float* float_L);
extern "C" void AreaScan(int L1_mod, int L2_mod, int L3_mod, int L4_mod, float* float_L);
extern "C" void CalculateGH(int row0, int col0, float* Hgpuf, float* Hgpvf);
extern "C" void CalculateLH_ND(int L1_mod, int L2_mod, int L3_mod, int L4_mod, float* float_L);
extern "C" void initializing(const int ROWS, const int COLS, float** deviceData, float* Hgpu_uf, float* sub_vf, uchar3* stereo_8uc, float* stereo_gaussf, float* earth, uchar* gpuMat0_ptr);

extern "C" void LoadImagE(uchar* datain, uchar* datacudain,
    float* Hgpu_vf, float* Hgpu_uf, uchar3* stereo_8uc, float* stereo_gaussf,
    int srcWidth, int srcHeight, unsigned char* chardst, uchar* allocatedMemory,
    float* earth, float* earth1, float* earth2, float* earth3, unsigned char* chariamge0,
    float* L_ptr, int* filter_params, void* lt2,
    bool usemask, int* mode1, double* minMAX, double* OP, int flag_ceshi);

extern "C" void contrast(int brightness, int pos, int M, int N, uchar* usrdata, uchar* usrdata_dst, float* usrdata32);
extern "C" void genshinfilter(unsigned char* inputImagec, float* charimage0, int M, int N, int r, double eps, double* minMAX, int minmax_flag);
extern "C" void ProcessImages(uchar* datain, uchar* datacudain, uchar* data1, uchar* data2, uchar* data3, uchar* data4, const int& ROWS, const int& COLS, const int& elemSize);

extern "C" void ApplyHistogramMapping2(uchar* ptr, int M, int N, float CutLimit);
extern "C" void ACECUDA(unsigned char* src0uchar, int M, int N, unsigned char* chariamge0, int amount, int n, float MaxCG);
extern "C" void FreeMemory(void* ptr);
extern "C" cudaError_t CudaFreeMemory(void* devicePtr);
extern "C" void Set_NewSize(int width, int height, int& new_width, int& new_height);
extern "C" cv::Mat PadImageReflect(const cv::Mat& image, int new_width, int new_height, int& out_top, int& out_left);
extern "C" void CalculateLH_Define(const cv::Mat& L, float* float_L);
extern "C" void ND2(unsigned char* inputImagec, unsigned char* chariamge0, int M, int N,
    int ksize,
    int flag_x,
    int flag_y,
    int flag_dark,
    int flag_bright,
    int gain_dark,
    int gray_dark,
    int gain_bright,
    int gray_bright);
