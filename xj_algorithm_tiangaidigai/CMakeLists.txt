project(xj_algorithm)
cmake_minimum_required (VERSION 3.8)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package (OpenCV REQUIRED)
include_directories (${OpenCV_INCLUDE_DIRS})

include_directories("/opt/include")
link_directories("/opt/lib")

set(COLOR_SPOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/color_spot")
set(SRC_FILES
    xj_app_algorithm.cpp
    xj_algorithm.cpp
    utils.cpp
    "${COLOR_SPOT_DIR}/src/config.cpp"
    "${COLOR_SPOT_DIR}/src/detector.cpp"
)

#DL-libtorch
if(LIBTORCH)
    if(UNIX)
        link_directories("/usr/local/cuda/lib64")
        set(Torch_DIR /usr/local/libtorch/share/cmake/Torch)
        find_package(Torch REQUIRED)
        include_directories(${TORCH_INCLUDE_DIRS})
        link_directories(${TORCH_LIBRARIES})
    endif()
endif()

#DL-tensorrt
if(TENSORRT)
    if(UNIX)
        include_directories(/usr/local/cuda/include)
        link_directories(/usr/local/cuda/lib64)
        include_directories(/usr/local/TensorRT-8.2.2.1/include)
        link_directories(/usr/local/TensorRT-8.2.2.1/lib)
        include_directories ("./tensorrt/")
        enable_language(CUDA)
        option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
        file(GLOB_RECURSE SRCS ${CMAKE_CURRENT_SOURCE_DIR}/tensorrt/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tensorrt/*.cu)
        set(SRC_FILES ${SRC_FILES} ${SRCS})
    endif()
endif()

link_directories(xj_algorithm)
add_library(xj_algorithm SHARED ${SRC_FILES})
target_include_directories(xj_algorithm PRIVATE "${COLOR_SPOT_DIR}/include")
target_link_libraries(xj_algorithm ${OpenCV_LIBS}) 
target_link_libraries (xj_algorithm PhotometricStereo)

# wordop
if(WORDOP)
    if(UNIX)
        set(WORDOP_THIRD_PARTY_DIR "/opt/lib/wordop" CACHE PATH "Third-party dependency root")
        set(_rpath
            "${WORDOP_THIRD_PARTY_DIR}"
            "${WORDOP_THIRD_PARTY_DIR}/kernel"
            "${WORDOP_THIRD_PARTY_DIR}/CUDA/lib"
            "${WORDOP_THIRD_PARTY_DIR}/opencv/lib"
        )
        add_library(wordopPhotoStereo SHARED IMPORTED GLOBAL)
        set_target_properties(wordopPhotoStereo PROPERTIES
            IMPORTED_LOCATION "${WORDOP_THIRD_PARTY_DIR}/libwordopPhotoStereo.so"
            INTERFACE_INCLUDE_DIRECTORIES
                "${WORDOP_THIRD_PARTY_DIR};${WORDOP_THIRD_PARTY_DIR}/CUDA/include;${WORDOP_THIRD_PARTY_DIR}/opencv/include;${WORDOP_THIRD_PARTY_DIR}/opencv/include/opencv4"
            INTERFACE_LINK_LIBRARIES Threads::Threads
        )
        target_link_libraries(xj_algorithm wordopPhotoStereo)

        set_target_properties(xj_algorithm PROPERTIES
            BUILD_RPATH   "${_rpath}"
            INSTALL_RPATH "${_rpath}"
        )
    endif()
    add_compile_definitions(WORDOP)
endif()

find_package(Threads REQUIRED)


find_package(ZXing REQUIRED CONFIG)
target_link_libraries(xj_algorithm ZXing Threads::Threads)
