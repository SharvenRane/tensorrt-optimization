#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace io {

struct GrayImage {
    std::string name;
    int width = 0;
    int height = 0;
    int label = -1;
    std::vector<uint8_t> pixels;  // row major, width x height
};

// Decode an 8 bit grayscale PNG. Throws if the file is not single channel.
GrayImage load_gray_png(const std::string& path);

// Montgomery file names end in _0 (normal) or _1 (tuberculosis).
int label_from_name(const std::string& name);

// Pull the string array under "key" out of a small JSON file such as bench/artifacts/split.json.
std::vector<std::string> json_string_array(const std::string& path, const std::string& key);

// Pull a numeric 2D array (for example "logits_cpu_fp32") out of reference.json.
std::vector<std::vector<double>> json_number_matrix(const std::string& path, const std::string& key);

}  // namespace io
