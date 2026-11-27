#include <dlfcn.h>
#include <unistd.h>

#include <cstring>

/**
 * @brief 使用最小依赖方式输出诊断信息
 * @param message 需要输出的消息
 *
 * 这里不用 iostream，目的是避免把 C++ 运行时初始化也混进诊断路径。
 * 探针程序的核心目标是确定“装载哪一个共享库时被系统杀掉”。
 */
void write_message(const char* message) {
    (void)write(STDOUT_FILENO, message, std::strlen(message));
}

/**
 * @brief 尝试在运行期加载指定共享库
 * @param path 共享库路径
 * @return 成功返回动态库句柄，失败返回 nullptr
 *
 * 这里用 `RTLD_NOW`，原因是希望在 `dlopen` 当下就把依赖解析和构造函数都跑完，
 * 这样一旦某个库在加载期就触发崩溃/被杀，可以立刻定位到具体库。
 */
void* try_dlopen(const char* path) {
    write_message("dlopen_probe: loading ");
    write_message(path);
    write_message("\n");

    void* handle = dlopen(path, RTLD_NOW);
    if (handle == nullptr) {
        write_message("dlopen_probe: dlopen failed: ");
        const char* error = dlerror();
        write_message(error ? error : "unknown error");
        write_message("\n");
        return nullptr;
    }

    write_message("dlopen_probe: loaded successfully\n");
    return handle;
}

int main() {
    write_message("dlopen_probe: entered main\n");

    void* opencv_core = try_dlopen("./3dparty/opencv/lib/libopencv_core.so");
    void* opencv_imgproc = try_dlopen("./3dparty/opencv/lib/libopencv_imgproc.so");
    void* opencv_imgcodecs = try_dlopen("./3dparty/opencv/lib/libopencv_imgcodecs.so");
    void* opencv_cudaarithm = try_dlopen("./3dparty/opencv/lib/libopencv_cudaarithm.so");
    void* opencv_cudafilters = try_dlopen("./3dparty/opencv/lib/libopencv_cudafilters.so");
    void* opencv_cudaimgproc = try_dlopen("./3dparty/opencv/lib/libopencv_cudaimgproc.so");
    void* opencv_cudawarping = try_dlopen("./3dparty/opencv/lib/libopencv_cudawarping.so");
    void* cudart = try_dlopen("./3dparty/CUDA/lib/libcudart.so");
    void* kernel = try_dlopen("./3dparty/kernel/libkernel.so");

    if (kernel != nullptr) {
        const char before_symbol_message[] = "dlopen_probe: resolving SayHello\n";
        (void)write(STDOUT_FILENO, before_symbol_message, sizeof(before_symbol_message) - 1);

        void* symbol = dlsym(kernel, "SayHello");
        if (symbol == nullptr) {
            write_message("dlopen_probe: dlsym failed: ");
            const char* error = dlerror();
            write_message(error ? error : "unknown error");
            write_message("\n");
        } else {
            write_message("dlopen_probe: SayHello resolved\n");
        }
    }

    if (kernel) dlclose(kernel);
    if (cudart) dlclose(cudart);
    if (opencv_cudawarping) dlclose(opencv_cudawarping);
    if (opencv_cudaimgproc) dlclose(opencv_cudaimgproc);
    if (opencv_cudafilters) dlclose(opencv_cudafilters);
    if (opencv_cudaarithm) dlclose(opencv_cudaarithm);
    if (opencv_imgcodecs) dlclose(opencv_imgcodecs);
    if (opencv_imgproc) dlclose(opencv_imgproc);
    if (opencv_core) dlclose(opencv_core);

    write_message("dlopen_probe: finished\n");
    return 0;
}
