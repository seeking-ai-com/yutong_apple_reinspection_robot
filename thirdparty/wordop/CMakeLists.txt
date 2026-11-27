cmake_minimum_required(VERSION 3.16)

project(guangdu_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   

get_filename_component(CPPDEMO_ROOT "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
get_filename_component(REPO_ROOT "${CPPDEMO_ROOT}/." ABSOLUTE)

set(THIRD_PARTY_DIR "/opt/lib/wordop" CACHE PATH "Third-party dependency root")
set(KERNEL_DIR "${THIRD_PARTY_DIR}/kernel")
set(KERNEL_LIBRARY "${KERNEL_DIR}/libkernel.so")
set(CUDA_INCLUDE_DIR "${THIRD_PARTY_DIR}/CUDA/include")
set(CUDA_LIB_DIR "${THIRD_PARTY_DIR}/CUDA/lib")
set(OPENCV_INCLUDE_DIR "${THIRD_PARTY_DIR}/opencv/include")
set(OPENCV_INCLUDE_DIR_4 "${THIRD_PARTY_DIR}/opencv/include/opencv4")
set(OPENCV_LIB_DIR "${THIRD_PARTY_DIR}/opencv/lib")

find_package(Threads REQUIRED)

set(OPENCV_LIBRARIES
    "${OPENCV_LIB_DIR}/libopencv_core.so"
    "${OPENCV_LIB_DIR}/libopencv_imgproc.so"
    "${OPENCV_LIB_DIR}/libopencv_imgcodecs.so"
    "${OPENCV_LIB_DIR}/libopencv_cudaarithm.so"
    "${OPENCV_LIB_DIR}/libopencv_cudafilters.so"
    "${OPENCV_LIB_DIR}/libopencv_cudaimgproc.so"
    "${OPENCV_LIB_DIR}/libopencv_cudawarping.so"
    "${OPENCV_LIB_DIR}/libopencv_cudalegacy.so"
)

set(CUDA_LIBRARIES
    "${CUDA_LIB_DIR}/libcudart.so"
    "${CUDA_LIB_DIR}/libcublas.so.11"
)

add_library(wordopPhotoStereo SHARED
    src/wordop_photo_stereo.cpp
)

add_executable(guangdu_demo
    src/main.cpp
)

add_executable(startup_probe
    src/startup_probe.cpp
)

add_executable(dlopen_probe
    src/dlopen_probe.cpp
)

target_include_directories(wordopPhotoStereo PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CUDA_INCLUDE_DIR}"
    "${OPENCV_INCLUDE_DIR}"
    "${OPENCV_INCLUDE_DIR_4}"
)

target_include_directories(guangdu_demo PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)

target_link_directories(wordopPhotoStereo PRIVATE
    "${KERNEL_DIR}"
    "${CUDA_LIB_DIR}"
    "${OPENCV_LIB_DIR}"
)

target_link_directories(guangdu_demo PRIVATE
    "${KERNEL_DIR}"
    "${CUDA_LIB_DIR}"
    "${OPENCV_LIB_DIR}"
)

target_link_directories(startup_probe PRIVATE
    "${KERNEL_DIR}"
    "${CUDA_LIB_DIR}"
    "${OPENCV_LIB_DIR}"
)

target_link_directories(dlopen_probe PRIVATE
    "${KERNEL_DIR}"
    "${CUDA_LIB_DIR}"
    "${OPENCV_LIB_DIR}"
)

target_link_options(guangdu_demo PRIVATE
    "-Wl,--disable-new-dtags"
    # 这里显式补充链接阶段的库搜索路径，原因是 BUILD_RPATH / INSTALL_RPATH 只影响程序运行时，
    # 并不能保证 ld 在“生成可执行文件”时找到第三方 so 的二级依赖。
    # 当前客户机报错 “找不到 -lcublas”，本质就是链接器在链接阶段没有进入 CUDA 库目录继续解析依赖。
    "-Wl,-rpath-link,${KERNEL_DIR}"
    "-Wl,-rpath-link,${CUDA_LIB_DIR}"
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}"
)

target_link_options(startup_probe PRIVATE
    "-Wl,--disable-new-dtags"
    # 这里保持与主程序一致的链接搜索路径，原因是诊断程序必须复现客户现场的动态库装载行为，
    # 否则即使探针程序能运行，也不能说明主程序所依赖的共享库初始化链路是安全的。
    "-Wl,-rpath-link,${KERNEL_DIR}"
    "-Wl,-rpath-link,${CUDA_LIB_DIR}"
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}"
)

target_link_options(dlopen_probe PRIVATE
    "-Wl,--disable-new-dtags"
    # 这里让诊断探针与主程序保持一致的运行时搜索路径，
    # 目的是把“程序启动即被杀”拆成“具体 dlopen 哪个 so 时被杀”，便于现场快速定位到某个依赖链。
    "-Wl,-rpath,${KERNEL_DIR}"
    "-Wl,-rpath,${CUDA_LIB_DIR}"
    "-Wl,-rpath,${OPENCV_LIB_DIR}"
)

target_link_options(wordopPhotoStereo PRIVATE
    "-Wl,--disable-new-dtags"
    # 这里显式补充链接阶段的库搜索路径，原因是 BUILD_RPATH / INSTALL_RPATH 只影响程序运行时，
    # 并不能保证 ld 在“生成可执行文件”时找到第三方 so 的二级依赖。
    # 当前客户机报错 “找不到 -lcublas”，本质就是链接器在链接阶段没有进入 CUDA 库目录继续解析依赖。
    "-Wl,-rpath-link,${KERNEL_DIR}"
    "-Wl,-rpath-link,${CUDA_LIB_DIR}"
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}"
)

target_link_libraries(wordopPhotoStereo PUBLIC
    ${KERNEL_LIBRARY}
    ${OPENCV_LIBRARIES}
    ${CUDA_LIBRARIES}
    Threads::Threads
)

set_target_properties(wordopPhotoStereo PROPERTIES
    OUTPUT_NAME "wordopPhotoStereo"
    BUILD_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
    INSTALL_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
)

target_link_libraries(guangdu_demo PRIVATE
    wordopPhotoStereo
)

target_link_libraries(startup_probe PRIVATE
    ${KERNEL_LIBRARY}
    Threads::Threads
)

target_link_libraries(dlopen_probe PRIVATE
    dl
    Threads::Threads
)

set_target_properties(guangdu_demo PROPERTIES
    BUILD_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
    INSTALL_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
)

set_target_properties(startup_probe PROPERTIES
    BUILD_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
    INSTALL_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
)

set_target_properties(dlopen_probe PROPERTIES
    BUILD_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
    INSTALL_RPATH "${KERNEL_DIR};${CUDA_LIB_DIR};${OPENCV_LIB_DIR}"
)
