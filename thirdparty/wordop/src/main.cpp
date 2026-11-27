#include "wordop_photo_stereo.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct AppConfig {
    std::filesystem::path input_dir = "input";
    std::filesystem::path output_dir = "output";
    std::string image_extension = "bmp";
};

AppConfig parse_args(int argc, char* argv[]) {
    AppConfig config;

    if (argc <= 1) {
        return config;
    }

    config.input_dir = (argv[1]) ? argv[1] : std::filesystem::path("./input");
    config.output_dir = (argc > 2) ? argv[2] : std::filesystem::path("./output");
    config.image_extension = (argc > 3) ? argv[3] : "bmp";
    return config;
}

std::vector<cv::Mat> load_input_images(const AppConfig& config) {
    std::vector<cv::Mat> images;
    images.reserve(4);

    for (int i = 1; i <= 4; ++i) {
        const auto image_path = config.input_dir / (std::to_string(i) + "." + config.image_extension);
        cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_GRAYSCALE);
        if (image.empty()) {
            throw std::runtime_error("Failed to read image: " + image_path.string());
        }
        images.push_back(image);
    }

    return images;
}

void save_output_images(const AppConfig& config, const wordop::PhotometricStereoOutputs& outputs) {
    std::filesystem::create_directories(config.output_dir);
    const auto write_or_throw = [&](const std::string& file_name, const cv::Mat& image) {
        const auto output_path = config.output_dir / file_name;
        if (!cv::imwrite(output_path.string(), image)) {
            throw std::runtime_error("Failed to write output image: " + output_path.string());
        }
    };

    write_or_throw("dst0.bmp", outputs.dst0);
    write_or_throw("dst1.bmp", outputs.dst1);
    write_or_throw("dst2.bmp", outputs.dst2_color);
    write_or_throw("dst3.bmp", outputs.dst3);
    write_or_throw("dst4.bmp", outputs.dst4_reflectance);
    write_or_throw("dst5.bmp", outputs.dst5);
    write_or_throw("contrastoutput.bmp", outputs.contrast_output);
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        std::cout << "hello wordop!" << std::endl;
        const AppConfig app_config = parse_args(argc, argv);
        std::cout
            << "Input directory: " << std::filesystem::absolute(app_config.input_dir) << '\n'
            << "Output directory: " << std::filesystem::absolute(app_config.output_dir) << '\n'
            << "Image extension: " << app_config.image_extension << std::endl;

        const std::vector<cv::Mat> input_images = load_input_images(app_config);

        wordop::RunnerConfig runner_config;
        wordop::PhotometricStereoRunner runner;
        const wordop::PhotometricStereoOutputs outputs = runner.run(input_images, runner_config);

        save_output_images(app_config, outputs);
        std::cout << "Outputs written to " << app_config.output_dir << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
}
