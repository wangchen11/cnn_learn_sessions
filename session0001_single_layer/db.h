#ifndef DB_H
#define DB_H

#include <stddef.h>

#define DB_SIZE 32

#ifdef __cplusplus
extern "C" {
#endif

/* 一个样本：32x32 的字符点阵，取值只可能是 '#' 或 '.' */
typedef struct {
    char pixel[DB_SIZE][DB_SIZE];
} DbSample;

/* 类别索引 -> 字符：0~9 为数字，10~35 为大写字母 A~Z */
char db_class_char(int class_index);

/* 由数据集名称、类别索引、变体编号拼出样本文件路径。成功返回 1。 */
int db_build_path(const char *split, int class_index, int variant,
                  char *out, size_t out_size);

/* 读取并校验一个样本文件。成功返回 1；失败返回 0 并把说明写入 error。 */
int db_load_file(const char *path, DbSample *sample,
                 char *error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
