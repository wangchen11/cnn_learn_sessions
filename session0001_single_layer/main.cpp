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
    delete layersWeights;
    delete bias;
    delete output;
}

float Cnn::randomWeight() {
    // 生成一个随机权重。
    return wd(rng);
}

void Cnn::train(float *inputs, int answer) {
    int inputsCount = inputW*inputH;
    int layersWeightsCount = inputW*inputH*classCount;
    for (int i = 0; i < layersWeightsCount; i++) {
        layersWeights[i] = randomWeight();
    }
    
}

int main() {
    printf("123321\n");
    Cnn cnn = Cnn(32, 32, 36);
    for(int i = 0; i < 100; i++) {
        RandomSample sample = random_sample("train");
        // printf("train round:%d lable:%d\n", i, sample.label);
        cnn.train(sample.sample.floats(), sample.label);
    }
    return 0;
}
