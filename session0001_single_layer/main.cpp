#include <stdio.h>
#include <random>
#include "db.h"

using namespace db;

class Cnn {
private:
    std::mt19937 rng;
    std::uniform_real_distribution<float> wd;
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
    ~Cnn();
    float randomWeight();
    // 全部给默认值
    void reset();
    // 一次训练
    void train(float *inputs, int answer);
};

Cnn::Cnn(int inputW, int inputH, int classCount): rng(42), wd(-0.05f, 0.05f), inputW(inputW), inputH(inputH), classCount(classCount) {
    layersWeights = new float[inputW*inputH*classCount];
    bias = new float[classCount];
    output = new float[classCount];
}

void Cnn::reset() {
    int layersWeightsCount = inputW*inputH*classCount;
    for (int i = 0; i < layersWeightsCount; i++) {
        layersWeights[i] = randomWeight();
    }
    for (int i = 0; i < classCount; i++) {
        bias[i] = 0;
        output[i] = 0;
    }
}

Cnn::~Cnn() {
    delete[] layersWeights;
    delete[] bias;
    delete[] output;
}

float Cnn::randomWeight() {
    // 生成一个随机权重。
    return wd(rng);
}

void Cnn::train(float *inputs, int answer) {
    int inputsCount = inputW*inputH;
    int layersWeightsCount = inputW*inputH*classCount;
    // step 1 向前传播
    // stem 1.1 把out初始化为偏置
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        output[indexOfOut] = bias[indexOfOut];
    }
    // stem 1.2 累加每个像素的贡献
    // 每处理一个像素 i，就把它贡献的值加到 output[0..35] 这 36 个格子上；
    
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        // 所有像素对当前结果的贡献值
        float contribution = 0;
        for (int i = 0; i < inputsCount; i++) {
            contribution += inputs[i] * layersWeights[i * classCount + indexOfOut];
        }
        output[indexOfOut] += contribution;
    }
    
}

int main() {
    printf("123321\n");
    Cnn cnn = Cnn(32, 32, 36);
    cnn.reset();
    for(int i = 0; i < 100; i++) {
        RandomSample sample = random_sample("train");
        // printf("train round:%d lable:%d\n", i, sample.label);
        cnn.train(sample.sample.floats(), sample.label);
    }
    return 0;
}
