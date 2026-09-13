#include "image_io.h"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace io {

namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Position just after the '[' that opens the array for "key".
size_t array_start(const std::string& text, const std::string& key) {
    size_t k = text.find("\"" + key + "\"");
    if (k == std::string::npos) throw std::runtime_error("key not found: " + key);
    size_t b = text.find('[', k);
    if (b == std::string::npos) throw std::runtime_error("no array for key: " + key);
    return b + 1;
}

}  // namespace

GrayImage load_gray_png(const std::string& path) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* data = stbi_load(path.c_str(), &w, &h, &channels, 0);
    if (!data) throw std::runtime_error("decode failed: " + path + " (" + stbi_failure_reason() + ")");
    if (channels != 1) {
        stbi_image_free(data);
        throw std::runtime_error(path + " has " + std::to_string(channels) + " channels, expected 1");
    }
    GrayImage img;
    size_t slash = path.find_last_of("/\\");
    img.name = slash == std::string::npos ? path : path.substr(slash + 1);
    img.width = w;
    img.height = h;
    img.label = label_from_name(img.name);
    img.pixels.assign(data, data + static_cast<size_t>(w) * h);
    stbi_image_free(data);
    return img;
}

int label_from_name(const std::string& name) {
    size_t dot = name.find_last_of('.');
    std::string stem = dot == std::string::npos ? name : name.substr(0, dot);
    if (stem.empty()) return -1;
    char c = stem.back();
    return (c == '0' || c == '1') ? c - '0' : -1;
}

std::vector<std::string> json_string_array(const std::string& path, const std::string& key) {
    std::string t = slurp(path);
    std::vector<std::string> out;
    for (size_t i = array_start(t, key); i < t.size() && t[i] != ']'; ++i) {
        if (t[i] != '"') continue;
        size_t e = t.find('"', i + 1);
        out.push_back(t.substr(i + 1, e - i - 1));
        i = e;
    }
    return out;
}

std::vector<std::vector<double>> json_number_matrix(const std::string& path, const std::string& key) {
    std::string t = slurp(path);
    std::vector<std::vector<double>> rows;
    size_t i = array_start(t, key);
    while (i < t.size()) {
        while (i < t.size() && t[i] != '[' && t[i] != ']') ++i;
        if (i >= t.size() || t[i] == ']') break;  // end of the outer array
        std::vector<double> row;
        ++i;
        while (i < t.size() && t[i] != ']') {
            char* end = nullptr;
            double v = std::strtod(t.c_str() + i, &end);
            if (end == t.c_str() + i) {
                ++i;
                continue;
            }
            row.push_back(v);
            i = static_cast<size_t>(end - t.c_str());
        }
        rows.push_back(std::move(row));
        ++i;
    }
    return rows;
}

}  // namespace io
