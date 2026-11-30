// 验证程序：调用 C++ 版 db 库读取样本，并打印出来人工核对。
#include "db.h"

#include <iostream>
#include <string>

namespace {

void print_border() {
    std::cout << '+';
    for (int i = 0; i < db::kSize; ++i) {
        std::cout << '-';
    }
    std::cout << "+\n";
}

void display_sample(const db::Sample &sample) {
    print_border();
    for (int r = 0; r < db::kSize; ++r) {
        std::cout << '|';
        for (int c = 0; c < db::kSize; ++c) {
            std::cout << sample.get(r, c);
        }
        std::cout << "|\n";
    }
    print_border();
}

}  // namespace

int main(int argc, char *argv[]) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "random") {
            std::string split = (argc >= 3) ? argv[2] : "train";
            db::RandomSample rs = db::random_sample(split);
            std::cout << "答案 t = " << rs.label
                      << " (" << db::class_char(rs.label) << ")\n";
            display_sample(rs.sample);
            return 0;
        }

        if (argc == 2) {
            display_sample(db::load_file(argv[1]));
            return 0;
        }

        if (argc == 3 || argc == 4) {
            std::string split = argv[1];
            int idx = std::stoi(argv[2]);
            int variant = (argc == 4) ? std::stoi(argv[3]) : 1;
            std::cout << "类别: " << idx << " (" << db::class_char(idx) << ")\n";
            display_sample(db::load_file(db::build_path(split, idx, variant)));
            return 0;
        }

        std::cout << "用法:\n";
        std::cout << "  ./run_db.sh random [train|validation]  随机取一个样本并显示答案\n";
        std::cout << "  ./run_db.sh train <类别索引> [变体编号]\n";
        std::cout << "  ./run_db.sh validation <类别索引> [变体编号]\n";
        std::cout << "  ./run_db.sh <样本文件路径>\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "错误: " << e.what() << "\n";
        return 1;
    }
}
