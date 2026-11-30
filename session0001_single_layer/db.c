#include "db.h"

#include <stdio.h>
#include <stdarg.h>
#include <string.h>

static void db_set_error(char *error, size_t size, const char *fmt, ...) {
    va_list ap;
    if (error == NULL || size == 0) {
        return;
    }
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

char db_class_char(int idx) {
    if (idx >= 0 && idx <= 9) {
        return (char)('0' + idx);
    }
    if (idx >= 10 && idx <= 35) {
        return (char)('A' + (idx - 10));
    }
    return '?';
}

int db_build_path(const char *split, int idx, int variant,
                  char *out, size_t out_size) {
    char id[3];

    if (split == NULL || out == NULL || out_size == 0) {
        return 0;
    }
    if (strcmp(split, "train") != 0 && strcmp(split, "validation") != 0) {
        return 0;
    }
    if (idx < 0 || idx > 35) {
        return 0;
    }
    if (variant < 1 || variant > 3) {
        return 0;
    }
    if (strcmp(split, "validation") == 0 && variant > 2) {
        return 0;
    }

    id[0] = (idx < 10) ? '0' : (char)('0' + idx / 10);
    id[1] = (idx < 10) ? (char)('0' + idx) : (char)('0' + idx % 10);
    id[2] = '\0';

    snprintf(out, out_size, "dataset/%s_readable/%s_%c_v%d.txt",
             split, id, db_class_char(idx), variant);
    return 1;
}

int db_load_file(const char *path, DbSample *sample,
                 char *error, size_t error_size) {
    FILE *fp;
    char line[256];
    int r;

    if (path == NULL || sample == NULL) {
        db_set_error(error, error_size, "参数为空");
        return 0;
    }

    fp = fopen(path, "r");
    if (fp == NULL) {
        db_set_error(error, error_size, "无法打开文件: %s", path);
        return 0;
    }

    for (r = 0; r < DB_SIZE; ++r) {
        size_t len;
        size_t c;

        if (fgets(line, (int)sizeof(line), fp) == NULL) {
            db_set_error(error, error_size, "行数不足 32，实际读到 %d 行", r);
            fclose(fp);
            return 0;
        }

        len = strlen(line);
        if (len > 0 && line[len - 1] == '\n') {
            line[--len] = '\0';
        }
        if (len > 0 && line[len - 1] == '\r') {
            line[--len] = '\0';
        }

        if (len != DB_SIZE) {
            db_set_error(error, error_size,
                         "第 %d 行长度不是 32，而是 %lu",
                         r + 1, (unsigned long)len);
            fclose(fp);
            return 0;
        }

        for (c = 0; c < len; ++c) {
            if (line[c] != '#' && line[c] != '.') {
                db_set_error(error, error_size,
                             "第 %d 行第 %lu 个字符非法: %c",
                             r + 1, (unsigned long)(c + 1), line[c]);
                fclose(fp);
                return 0;
            }
            sample->pixel[r][c] = line[c];
        }
    }

    if (fgets(line, (int)sizeof(line), fp) != NULL) {
        /* 多余行忽略，仅作提示用途 */
    }
    fclose(fp);
    return 1;
}
