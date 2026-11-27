#include <unistd.h>

/**
 * @brief 来自第三方内核库的导出函数声明
 *
 * 这里故意只声明一个最小符号，而不引入整套业务头文件。
 * 目的不是执行业务逻辑，而是确保诊断程序在运行时一定会加载 `libkernel.so`，
 * 从而验证“进程是否死在 main 之前的共享库初始化阶段”。
 */
extern "C" void SayHello();

/**
 * @brief 诊断程序入口
 * @return 成功返回 0
 *
 * 这里使用 `write` 而不是 `std::cout`，是为了最大限度降低运行时依赖，
 * 同时排除 iostream 初始化、缓冲刷新等额外干扰。
 * 如果这行文本仍然完全打印不出来，就能高度确认问题发生在进入 `main` 之前。
 */
int main() {
    const char before_main_message[] = "startup_probe: entered main\n";
    (void)write(STDOUT_FILENO, before_main_message, sizeof(before_main_message) - 1);

    const char before_kernel_call_message[] = "startup_probe: calling SayHello\n";
    (void)write(STDOUT_FILENO, before_kernel_call_message, sizeof(before_kernel_call_message) - 1);

    SayHello();

    const char finished_message[] = "startup_probe: finished\n";
    (void)write(STDOUT_FILENO, finished_message, sizeof(finished_message) - 1);
    return 0;
}
