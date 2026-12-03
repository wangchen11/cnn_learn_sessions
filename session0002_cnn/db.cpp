#include "db.h"

#include <cstring>
#include <ctime>
#include <fstream>
#include <random>
#include <sstream>

namespace db {

// ---------- Sample：char* + 析构释放，含完整的拷贝/移动语义 ----------

Sample::Sample()
    : pixel(new char[kPixelCount]), values(new float[kPixelCount]()) {
}

Sample::~Sample() {
    delete[] pixel;
    delete[] values;
}

Sample::Sample(const Sample &other)
    : pixel(new char[kPixelCount]), values(new float[kPixelCount]) {
    std::memcpy(pixel, other.pixel, kPixelCount);
    std::memcpy(values, other.values, kPixelCount * sizeof(float));
}

Sample &Sample::operator=(const Sample &other) {
    if (this != &other) {
        std::memcpy(pixel, other.pixel, kPixelCount);
        std::memcpy(values, other.values, kPixelCount * sizeof(float));
    }
    return *this;
}

Sample::Sample(Sample &&other) noexcept
    : pixel(other.pixel), values(other.values) {
    other.pixel = nullptr;
    other.values = nullptr;
}

Sample &Sample::operator=(Sample &&other) noexcept {
    if (this != &other) {
        delete[] pixel;
        delete[] values;
        pixel = other.pixel;
        values = other.values;
        other.pixel = nullptr;
        other.values = nullptr;
    }
    return *this;
}

char Sample::get(int row, int col) const {
    return pixel[row * kSize + col];
}

void Sample::set(int row, int col, char value) {
    int i = row * kSize + col;
    pixel[i] = value;
    values[i] = (value == '#') ? 1.0f : 0.0f;
}

char *Sample::data() {
    return pixel;
}

const char *Sample::data() const {
    return pixel;
}

float *Sample::floats() {
    return values;
}

const float *Sample::floats() const {
    return values;
}

// ---------- 其他库函数 ----------

char class_char(int idx) {
    if (idx >= 0 && idx <= 9) {
        return static_cast<char>('0' + idx);
    }
    if (idx >= 10 && idx <= 35) {
        return static_cast<char>('A' + (idx - 10));
    }
    return '?';
}

std::string build_path(const std::string &split, int idx, int variant) {
    if (split != "train" && split != "validation") {
        throw std::invalid_argument("split 只能是 train 或 validation");
    }
    if (idx < 0 || idx >= kClassCount) {
        throw std::invalid_argument("类别索引必须在 0~35 之间");
    }
    int max_variant = (split == "validation") ? 2 : 20;
    if (variant < 1 || variant > max_variant) {
        throw std::invalid_argument("变体编号超出范围");
    }

    std::ostringstream oss;
    oss << "../dataset_32x32/" << split << "_readable/"
        << (idx < 10 ? "0" : "") << idx << "_" << class_char(idx)
        << "_v" << variant << ".txt";
    return oss.str();
}

Sample load_file(const std::string &path) {
    std::ifstream fin(path.c_str());
    if (!fin) {
        throw std::runtime_error("无法打开文件: " + path);
    }

    Sample sample;
    std::string line;
    for (int r = 0; r < kSize; ++r) {
        if (!std::getline(fin, line)) {
            throw std::runtime_error("行数不足 32，实际读到 " +
                                     std::to_string(r) + " 行: " + path);
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.size() != static_cast<std::size_t>(kSize)) {
            throw std::runtime_error("第 " + std::to_string(r + 1) +
                                     " 行长度不是 32: " + path);
        }
        for (int c = 0; c < kSize; ++c) {
            char ch = line[static_cast<std::size_t>(c)];
            if (ch != '#' && ch != '.') {
                throw std::runtime_error("第 " + std::to_string(r + 1) +
                                         " 行第 " + std::to_string(c + 1) +
                                         " 个字符非法: " + path);
            }
            sample.set(r, c, ch);
        }
    }
    return sample;  // 移动或 NRVO 交给 Sample 的移动构造，fin 自动关闭
}

namespace {
std::mt19937 &engine() {
    static std::mt19937 eng(static_cast<unsigned int>(std::time(NULL)));
    return eng;
}
}  // namespace

void seed(unsigned int value) {
    engine().seed(value);
}

RandomSample random_sample(const std::string &split) {
    int max_variant = (split == "validation") ? 2 : 20;
    if (split != "train" && split != "validation") {
        throw std::invalid_argument("split 只能是 train 或 validation");
    }

    std::uniform_int_distribution<int> class_dist(0, kClassCount - 1);
    std::uniform_int_distribution<int> variant_dist(1, max_variant);
    RandomSample result;
    result.label = class_dist(engine());
    int variant = variant_dist(engine());
    result.sample = load_file(build_path(split, result.label, variant));
    return result;
}

}  // namespace db
