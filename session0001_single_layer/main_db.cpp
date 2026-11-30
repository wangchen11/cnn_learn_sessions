// 验证程序：只负责调用 db 库读取样本，并打印出来人工核对。
#include "db.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_border(void) {
    int i;
    putchar('+');
    for (i = 0; i < DB_SIZE; ++i) {
        putchar('-');
    }
    printf("+\n");
}

static void display_sample(const DbSample *sample) {
    int r, c;
    print_border();
    for (r = 0; r < DB_SIZE; ++r) {
        putchar('|');
        for (c = 0; c < DB_SIZE; ++c) {
            putchar(sample->pixel[r][c]);
        }
        printf("|\n");
    }
    print_border();
}

int main(int argc, char *argv[]) {
    char path[256];
    char error[256];
    DbSample sample;

    if (argc == 2) {
        snprintf(path, sizeof(path), "%s", argv[1]);
    } else if (argc == 3 || argc == 4) {
        const char *split = argv[1];
        int idx;
        int variant = 1;

        if (strcmp(split, "train") != 0 && strcmp(split, "validation") != 0) {
            fprintf(stderr, "第一个参数只能是 train 或 validation\n");
            return 1;
        }

        idx = atoi(argv[2]);
        if (argc == 4) {
            variant = atoi(argv[3]);
        }

        if (!db_build_path(split, idx, variant, path, sizeof(path))) {
            fprintf(stderr, "参数不合法：类别需 0~35，变体需 1~3（验证集仅 1~2）\n");
            return 1;
        }

        printf("类别: %d (%c)\n", idx, db_class_char(idx));
    } else {
        printf("用法:\n");
        printf("  ./run_db.sh train <类别索引> [变体编号]\n");
        printf("  ./run_db.sh validation <类别索引> [变体编号]\n");
        printf("  ./run_db.sh <样本文件路径>\n");
        return 0;
    }

    if (!db_load_file(path, &sample, error, sizeof(error))) {
        fprintf(stderr, "读取失败: %s\n", error);
        return 1;
    }

    printf("文件: %s\n", path);
    display_sample(&sample);
    return 0;
}
