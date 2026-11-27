# cppDemo

该工程已经包含运行所需的第三方库目录：

- `3dparty/kernel`
- `3dparty/CUDA`
- `3dparty/opencv`

## 目录结构

```text
cppDemo/
  CMakeLists.txt
  CMakePresets.json
  3dparty/
  include/
  input/
  output/
  src/
```

## 环境要求

- Linux x64
- CMake 3.16 及以上
- GCC / G++，支持 C++17

## 构建方法

在 `cppDemo` 目录下执行：

```bash
cmake --preset linux-x64-debug
cmake --build --preset linux-x64-debug
```

构建完成后，可执行文件位于：

```text
cppDemo/build/guangdu_demo
```

## 运行方法

### 1. 默认运行

默认情况下，程序会读取当前目录下的 `input` 文件夹，并把结果输出到当前目录下的 `output` 文件夹：

```bash
cd cppDemo
./build/guangdu_demo
```

等价于：

```bash
./build/guangdu_demo ./input ./output bmp
```

### 2. 自定义输入输出目录

程序支持命令行传参，无需重新编译：

```bash
./build/guangdu_demo <input_dir> <output_dir> <ext>
```

例如：

```bash
./build/guangdu_demo ./input ./output bmp
```

参数说明：

- `input_dir`：输入图像目录
- `output_dir`：输出图像目录
- `ext`：输入图像扩展名，例如 `bmp`

## 输入方式

程序支持两种输入模式，由代码中的开关控制：

文件位置：

- [include/photometric_stereo_runner.h](./include/photometric_stereo_runner.h)
- 变量：`m_bIsSplitImage`

### 1. 四图模式

当 `m_bIsSplitImage = true` 时，程序读取输入目录下的 4 张图：

- `1.bmp`
- `2.bmp`
- `3.bmp`
- `4.bmp`

### 2. 单图模式

当 `m_bIsSplitImage = false` 时，程序读取输入目录下的单张合并图：

- `merge.bmp`

## 输出文件

程序运行完成后，会在输出目录中生成：

- `dst0.bmp`
- `dst1.bmp`
- `dst2.bmp`
- `dst3.bmp`
- `dst4.bmp`
- `dst5.bmp`
- `contrastoutput.bmp`

## 常用示例

### 四图模式测试

1. 将 `m_bIsSplitImage` 设为 `true`
2. 将 `1.bmp`、`2.bmp`、`3.bmp`、`4.bmp` 放入 `input/`
3. 执行：

```bash
cd cppDemo
./build/guangdu_demo
```

### 单图模式测试

1. 将 `m_bIsSplitImage` 设为 `false`
2. 将 `merge.bmp` 放入 `input/`
3. 执行：

```bash
cd cppDemo
./build/guangdu_demo
```
