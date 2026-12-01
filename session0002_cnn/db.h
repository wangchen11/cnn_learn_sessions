#ifndef DB_H
#define DB_H

#include <cstddef>
#include <stdexcept>
#include <string>

namespace db {

constexpr int kSize = 32;
constexpr int kPixelCount = kSize * kSize;
constexpr int kClassCount = 36;

// 一个样本：内部用 char* 持有 kPixelCount 个字节（32x32 展平，行优先），
// 并同步维护一份 float[kPixelCount]（'#'->1.0f，'.'->0.0f），供训练直接取用。
// 构造时分配，析构时释放；拷贝/移动都做了正确处理，按值返回也安全。
class Sample {
public:
    Sample();                              // 分配 kPixelCount 字节
    ~Sample();                             // 析构时 delete[]
    Sample(const Sample &other);           // 拷贝构造：另分配一份再复制
    Sample &operator=(const Sample &other);// 拷贝赋值
    Sample(Sample &&other) noexcept;       // 移动构造：直接接管指针
    Sample &operator=(Sample &&other) noexcept;

    char get(int row, int col) const;      // 读取第 row 行第 col 列
    void set(int row, int col, char value);// 写入第 row 行第 col 列
    char *data();                          // 需要直接操作底层数组时用
    const char *data() const;
    float *floats();                       // 转成 float 数组：'#'=1.0f，'.'=0.0f
    const float *floats() const;           // 顺序与 get/data 一致，共 kPixelCount 个

private:
    char *pixel;
    float *values;
};

// 类别索引 -> 字符：0~9 为数字，10~35 为大写字母 A~Z
char class_char(int class_index);

// 拼出样本文件路径；参数不合法时抛 std::invalid_argument
std::string build_path(const std::string &split, int class_index, int variant);

// 读取并校验样本；失败时抛 std::runtime_error，消息里带出问题的行号
Sample load_file(const std::string &path);

// 设置随机种子。不调用时首次取样本按当前时间播种。
void seed(unsigned int value);

// 随机取样的结果：图片和答案成对返回
struct RandomSample {
    Sample sample;
    int label;
};
RandomSample random_sample(const std::string &split = "train");

}  // namespace db

#endif
