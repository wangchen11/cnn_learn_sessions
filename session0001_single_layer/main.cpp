#include <stdio.h>
#include <random>
#include "db.h"

using namespace db;


class RecognitionResult {
public:
    int answer;
    inline RecognitionResult(int answer): answer(answer) {};
};

class TrainResult {
public:
    float loss;
    float answerProp;
    inline TrainResult(float loss, float answerProp): loss(loss), answerProp(answerProp) {};
};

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
    float* outputs;
    // 临时值。softmax概率
    float* props;
    // 临时值。误差
    float* errors;
    // 临时值。偏置梯度
    float* biasGradient;
    // 临时值。权重梯度
    float* weightsGradient;
public:
    Cnn(int inputW, int inputH, int classCount);
    ~Cnn();
    float randomWeight();
    // 全部给默认值
    void reset();
    // 一次训练
    TrainResult train(float *inputs, int answer);
    RecognitionResult recognition(float *inputs);
};

Cnn::Cnn(int inputW, int inputH, int classCount): rng(42), wd(-0.05f, 0.05f), inputW(inputW), inputH(inputH), classCount(classCount) {
    layersWeights = new float[inputW*inputH*classCount];
    bias = new float[classCount];
    outputs = new float[classCount];
    props = new float[classCount];
    errors = new float[classCount];
    weightsGradient = new float[inputW*inputH*classCount];
}

void Cnn::reset() {
    int layersWeightsCount = inputW*inputH*classCount;
    for (int i = 0; i < layersWeightsCount; i++) {
        layersWeights[i] = randomWeight();
    }
    for (int i = 0; i < classCount; i++) {
        bias[i] = 0;
    }
}

Cnn::~Cnn() {
    delete[] layersWeights;
    delete[] bias;
    delete[] outputs;
    delete[] props;
    delete[] errors;
    delete[] weightsGradient;
}

float Cnn::randomWeight() {
    // 生成一个随机权重。
    return wd(rng);
}

/**
 * 训练步骤
 * 1. 向前传递
 * 2. softmax
 * 3. 计算损失
 * 4. 反向传播
 * 5. 更新参数
 */
TrainResult Cnn::train(float *inputs, int answer) {
    int inputsCount = inputW*inputH;
    // step 1 向前传播
    // stem 1.1 把out初始化为偏置
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        outputs[indexOfOut] = bias[indexOfOut];
    }

    // stem 1.2 累加每个像素的贡献
    // 每处理一个像素 i，就把它贡献的值加到 outputs[0..35] 这 36 个格子上；
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        // 所有像素对当前结果的贡献值
        float contribution = 0;
        for (int i = 0; i < inputsCount; i++) {
            contribution += inputs[i] * layersWeights[i * classCount + indexOfOut];
        }
        outputs[indexOfOut] += contribution;
    }

    // step 1 softmax
    // step 1.1 找到最大值
    float maxOut = 0;
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        float out = outputs[indexOfOut];
        if (out > maxOut) {
            maxOut = out;
        }
    }
    // 算出每一个结果的概率
    // p[c] = exp(output[c] - max) / Σ exp(output[j] - max)
    // 减去最大值 max：纯数值技巧。exp(1000) 会溢出成 inf，但减去最大值后最大指数是 exp(0)=1，绝对安全。概率结果数学上完全不变（分子分母同时除以同一个数）。
    // 取 exp：把分数拉开差距。分数差 1，概率比就放大约 2.7 倍；差 2，放大约 7.4 倍。所以最大的分数会拿到明显更多的概率，而不是按比例平分。
    // 除以总和：归一化，让所有概率加起来等于 1。
    float sumExp = 0;
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        sumExp += exp(outputs[indexOfOut] - maxOut);
    }
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        props[indexOfOut] = exp(outputs[indexOfOut] - maxOut) / sumExp;
    }
    float answerProp = props[answer];
    float loss = -log(answerProp);
    // printf("loss:%0.3f answerProp:%0.3f\n", loss, answerProp);
    // 算误差
    // 所有 e[c] 加起来恰好等于 0（因为概率和为 1、onehot 和也为 1）。这个负一正的结构，正好就是"把概率从错误类搬到正确类"的方向。
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        if (indexOfOut == answer) {
            // 正确类：e[t] = p[t] − 1，通常是负数——表示"给正确答案的概率还不够，差这么多"
            errors[indexOfOut] = props[indexOfOut] - 1;
        } else {
            // 错误类：e[c] = p[c] − 0，是正数——表示"给错误答案的概率太多了，多这么多"
            errors[indexOfOut] = props[indexOfOut] - 0;
        }
    }
    // 算梯度
    // 误差还要分摊到每个参数上，靠的是前向传播时的连接关系：
    // 偏置梯度
    float* biasGradient = errors;
    for (int i = 0; i < inputsCount; i++) {
        for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
            weightsGradient[i * classCount + indexOfOut] = inputs[i] * biasGradient[indexOfOut];
        }
    }

    // 更新参数
    // 学习率
    float learnRate = 0.02f;

    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        bias[indexOfOut] -= learnRate * biasGradient[indexOfOut];
    }
    for (int i = 0; i < inputsCount; i++) {
        for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
            layersWeights[i * classCount + indexOfOut] -= learnRate * weightsGradient[i * classCount + indexOfOut];
        }
    }
    return TrainResult(loss, answerProp);
}

RecognitionResult Cnn::recognition(float *inputs) {
    int inputsCount = inputW*inputH;
    // step 1 向前传播
    // stem 1.1 把out初始化为偏置
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        outputs[indexOfOut] = bias[indexOfOut];
    }

    // stem 1.2 累加每个像素的贡献
    // 每处理一个像素 i，就把它贡献的值加到 outputs[0..35] 这 36 个格子上；
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        // 所有像素对当前结果的贡献值
        float contribution = 0;
        for (int i = 0; i < inputsCount; i++) {
            contribution += inputs[i] * layersWeights[i * classCount + indexOfOut];
        }
        outputs[indexOfOut] += contribution;
    }

    // step 1 softmax
    // step 1.1 找到最大值
    float maxOut = outputs[0];
    int maxIndex = 0;
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        float out = outputs[indexOfOut];
        if (out > maxOut) {
            maxOut = out;
            maxIndex = indexOfOut;
        }
    }
    return RecognitionResult(maxIndex);
}

int main() {
    int count = 0;
    int right = 0;
    Cnn cnn = Cnn(32, 32, 36);
    cnn.reset();
    for (int round = 0; round < 10000; round++) {
        TrainResult trainResult(0, 0);
        for(int i = 0; i < 5000; i++) {
            RandomSample sample = random_sample("train");
            // printf("train round:%d lable:%d\n", i, sample.label);
            trainResult = cnn.train(sample.sample.floats(), sample.label);
        }
        
        printf("train round:%d loss:%0.3f answerProp:%03f\n", round, trainResult.loss, trainResult.answerProp);
        
        count = 0;
        right = 0;
        for(int i = 0; i < 100; i++) {
            RandomSample sample = random_sample("train");
            // printf("train round:%d lable:%d\n", i, sample.label);
            RecognitionResult result = cnn.recognition(sample.sample.floats());
            // printf("validation lable:%d result:%d\n", sample.label, result.answer);
            count++;
            if (sample.label == result.answer) {
                right++;
            }
        }
        printf("train count:%d right:%d right rate:%0.3f\n", count, right, right/(float)count);

        count = 0;
        right = 0;
        for(int i = 0; i < 100; i++) {
            RandomSample sample = random_sample("validation");
            // printf("train round:%d lable:%d\n", i, sample.label);
            RecognitionResult result = cnn.recognition(sample.sample.floats());
            // printf("validation lable:%d result:%d\n", sample.label, result.answer);
            count++;
            if (sample.label == result.answer) {
                right++;
            }
        }
        printf("validation count:%d right:%d right rate:%0.3f\n", count, right, right/(float)count);
        printf("#######################################\n");
    }
    return 0;
}
