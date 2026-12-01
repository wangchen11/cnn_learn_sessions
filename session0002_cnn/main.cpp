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
    // 核大小，一般为奇数，因为基数有明确的中心点。 最常用的是3
    int K;
    // 中间层宽度，例如16，这个一般用户表述多少个特征能完整来描述一个类型。 和总类型数量没有关系
    int N;
    // 卷积核， N * K * K， 一般是 N * 3 * 3 。存权重
    float* convolutionKernels;
    // 全连接层，N * classCount
    float* fullyConnectedWeights;
    // 特征图，N * (inputW - K + 1) * (inputH - K + 1)
    float* featureMap;
    // 池化输出 N * ((inputW - K + 1)/2) * ((inputH - K + 1)/2)
    // 池化不做“滑动匹配”，它只做分块压缩：把 30×30 划成 15×15 个互不重叠的 2×2 方块，每块取最大值。
    float* poolOut;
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

Cnn::Cnn(int inputW, int inputH, int classCount) 
: rng(42), wd(-0.05f, 0.05f), inputW(inputW), inputH(inputH), classCount(classCount), K(3), N(16) {
    int convolutionKernelsCount = N * K * K;
    int fullyConnectedWeightsCount = N * K;
    
    int featureMapCount = N * (inputW - K + 1) * (inputH - K + 1);
    int poolOutCount = N * ((inputW - K + 1)/2) * ((inputH - K + 1)/2);
    convolutionKernels = new float[convolutionKernelsCount];
    fullyConnectedWeights = new float[fullyConnectedWeightsCount];
    featureMap = new float[featureMapCount];
    poolOut = new float[poolOutCount];

    bias = new float[classCount];
    outputs = new float[classCount];
    props = new float[classCount];
    errors = new float[classCount];
    weightsGradient = new float[inputW*inputH*classCount];
}

void Cnn::reset() {
    int convolutionKernelsCount = N * K * K;
    int fullyConnectedWeightsCount = N * K;
    for (int i = 0; i < convolutionKernelsCount; i++) {
        convolutionKernels[i] = randomWeight();
    }
    for (int i = 0; i < fullyConnectedWeightsCount; i++) {
        fullyConnectedWeights[i] = randomWeight();
    }
    for (int i = 0; i < classCount; i++) {
        bias[i] = 0;
    }
}

Cnn::~Cnn() {
    delete[] convolutionKernels;
    delete[] fullyConnectedWeights;
    delete[] featureMap;
    delete[] poolOut;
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

TrainResult Cnn::train(float *inputs, int answer) {
    int inputsCount = inputW*inputH;
    // step 1 卷积
    int eachW = inputW - K + 1;
    int eachH = inputH - K + 1;
    int featureMapCount = N * eachW * eachH;
    for (int x = 0; x < eachW; x ++) {
        for (int y = 0; y < eachH; y ++) {
            for(int index = 0; index < N; index++) {
                // 当前卷积核
                float* currentConvolutionKernel = convolutionKernels + (index * K * K);
                float sum = 0;
                for (int dx = 0; dx < K; dx ++) {
                    for (int dy = 0; dy < K; dy ++) {
                        sum += currentConvolutionKernel[dy * K + dx] * inputs[(y + dy) * inputW + (x + dx)];
                    }
                }
                // ReLU（Rectified Linear Unit，修正线性单元）。
                featureMap[index * eachW * eachH + y * eachW + x] = std::max(0.0f, sum);
            }
        }
    }
    
    // step2 池化
    // 注意这里 eachW 得是2的整数倍
    // 由因为inputW = eachW - 1 + K，而K是奇数，也就是inputW/inputH得为偶数
    int poolW = eachW / 2;
    int poolH = eachH / 2;
    for (int x = 0; x < poolW; x ++) {
        for (int y = 0; y < poolH; y ++) {
            for(int index = 0; index < N; index++) {
                // 当前feature图
                float* currentFeatureMap = featureMap + (index * eachW * eachH);
                float* currentPool = poolOut + (index * poolW * poolH);
                currentPool[y * poolW + x] = std::max(
                    std::max(currentFeatureMap[(y * 2 + 0) * eachW + (x * 2 + 0)], currentFeatureMap[(y * 2 + 0) * eachW + (x * 2 + 1)]),
                    std::max(currentFeatureMap[(y * 2 + 1) * eachW + (x * 2 + 0)], currentFeatureMap[(y * 2 + 1) * eachW + (x * 2 + 1)])
                );
            }
        }
    }

    return TrainResult(0, 0);
}

RecognitionResult Cnn::recognition(float *inputs) {
    return RecognitionResult(0);
}

int main() {
    int count = 0;
    int right = 0;
    Cnn cnn = Cnn(32, 32, 36);
    cnn.reset();
    for (int round = 0; round < 10; round++) {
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
