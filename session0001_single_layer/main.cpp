#include <stdio.h>
#include "db.h"

class Cnn {
private:
    int inputW;
    int inputH;
    // 种类总数
    int classCount;
    // 输入层->下一层权重
    float* layersWeights;
    // 输出偏置
    float* bias;
    // 输出
    float* output;
public:
    Cnn(int inputW, int inputH, int classCount);
};

Cnn::Cnn(int inputW, int inputH, int classCount): inputW(inputW), inputH(inputH), classCount(classCount) {
    layersWeights = new float[inputW*inputH*classCount];
    bias = new float[classCount];
    output = new float[classCount];
}

int main() {
    printf("123321\n");
    return 0;
}
