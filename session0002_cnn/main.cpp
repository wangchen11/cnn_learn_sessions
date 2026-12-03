#include <stdio.h>
#include <random>
#include "db.h"
#include <omp.h>
#include <chrono>


using namespace db;

long long uptime_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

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
    // 特征， N
    float* features;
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
    // 临时值。权重梯度. N * classCount
    float* fullyConnectedWeightsGradient;
    // 卷积层误差图。 N * (inputW - K + 1) * (inputH - K + 1)
    float* convErrors;
    // 核梯度。N * K * K 
    float* convolutionKernelsGradient;
    char* poolArgmax;
    // 特征梯度，featuresGradient [i] 就是 loss 对 features[i] 的偏导，标准叫法是"特征梯度" ，N
    float* featuresGradient ;
    // poolOut 的梯度。N *  ((inputW - K + 1)/2) * ((inputH - K + 1)/2)
    float* poolOutGradient;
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
: rng(42), wd(-0.05f, 0.05f), inputW(inputW), inputH(inputH), classCount(classCount), K(5), N(32) {
    int convolutionKernelsCount = N * K * K;
    int fullyConnectedWeightsCount = N * classCount;
    
    int featureMapCount = N * (inputW - K + 1) * (inputH - K + 1);
    int poolOutCount = N * ((inputW - K + 1)/2) * ((inputH - K + 1)/2);
    convolutionKernels = new float[convolutionKernelsCount];
    fullyConnectedWeights = new float[fullyConnectedWeightsCount];
    featureMap = new float[featureMapCount];
    poolOut = new float[poolOutCount];
    poolOutGradient = new float[poolOutCount];
    features = new float[N];
    featuresGradient  = new float[N];
    convErrors = new float[featureMapCount];
    convolutionKernelsGradient = new float[convolutionKernelsCount];

    bias = new float[classCount];
    outputs = new float[classCount];
    props = new float[classCount];
    errors = new float[classCount];
    fullyConnectedWeightsGradient = new float[fullyConnectedWeightsCount];
}

void Cnn::reset() {
    int convolutionKernelsCount = N * K * K;
    int fullyConnectedWeightsCount = N * classCount;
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
    delete[] poolOutGradient;
    delete[] features;
    delete[] featuresGradient ;
    delete[] convErrors;
    delete[] convolutionKernelsGradient;
    delete[] bias;
    delete[] outputs;
    delete[] props;
    delete[] errors;
    delete[] fullyConnectedWeightsGradient;
}

float Cnn::randomWeight() {
    // 生成一个随机权重。
    return wd(rng);
}

TrainResult Cnn::train(float *inputs, int answer) {
    // step 1 卷积
    int eachW = inputW - K + 1;
    int eachH = inputH - K + 1;

    #pragma omp parallel for collapse(2)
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
    #pragma omp parallel for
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

    // step3 全局平均池化
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float* currentPool = poolOut + (index * poolW * poolH);
        float sum = 0;
        for (int x = 0; x < poolW; x ++) {
            for (int y = 0; y < poolH; y ++) {
                sum += currentPool[y * poolW + x];
            }
        }
        features[index] = sum / (float)(poolW * poolH);
    }

    // 向前传播
    // stem 1.1 把out初始化为偏置
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        outputs[indexOfOut] = bias[indexOfOut];
    }
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        // 所有像素对当前结果的贡献值
        float contribution = 0;
        for (int i = 0; i < N; i++) {
            contribution += features[i] * fullyConnectedWeights[i * classCount + indexOfOut];
        }
        outputs[indexOfOut] += contribution;
    }

    // softmax
    // 找到最大值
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
    #pragma omp parallel for
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        props[indexOfOut] = exp(outputs[indexOfOut] - maxOut) / sumExp;
    }
    float answerProp = props[answer];
    float loss = -log(answerProp);
    // printf("loss:%0.3f answerProp:%0.3f\n", loss, answerProp);
    // 算误差
    // 所有 e[c] 加起来恰好等于 0（因为概率和为 1、onehot 和也为 1）。这个负一正的结构，正好就是"把概率从错误类搬到正确类"的方向。
    #pragma omp parallel for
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
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
            fullyConnectedWeightsGradient[index * classCount + indexOfOut] = features[index] * errors[indexOfOut];
        }
    }

    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float sum = 0;
        for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
            sum += fullyConnectedWeights[index * classCount + indexOfOut] * errors[indexOfOut];
        }
        featuresGradient[index] = sum;
    }

    // 把 featuresGradient[16] 摊回池化层，得到 poolOutGradient[16×225]。
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float*  currentPoolOutGradient = poolOutGradient + (index * poolW * poolH);
        for (int x = 0; x < poolW; x ++) {
            for (int y = 0; y < poolH; y ++) {
                currentPoolOutGradient[y * poolH + x] = featuresGradient[index] / (poolW * poolH);
            }
        }
    }

    // 最大池化反转
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float*  currentPoolOutGradient = poolOutGradient + (index * poolW * poolH);
        for (int x = 0; x < poolW; x ++) {
            for (int y = 0; y < poolH; y ++) {
                // 当前feature图
                float* currentFeatureMap = featureMap + (index * eachW * eachH);
                float*  currentConvErrors = convErrors + (index * eachW * eachH);
                int indexA = (y * 2 + 0) * eachW + (x * 2 + 0);
                int indexB = (y * 2 + 0) * eachW + (x * 2 + 1);
                int indexC = (y * 2 + 1) * eachW + (x * 2 + 0);
                int indexD = (y * 2 + 1) * eachW + (x * 2 + 1);
                int maxIndex = indexA;
                if (currentFeatureMap[indexB] > currentFeatureMap[maxIndex]) {
                    maxIndex = indexB;
                }
                if (currentFeatureMap[indexC] > currentFeatureMap[maxIndex]) {
                    maxIndex = indexC;
                }
                if (currentFeatureMap[indexD] > currentFeatureMap[maxIndex]) {
                    maxIndex = indexD;
                }
                currentConvErrors[indexA] = 0;
                currentConvErrors[indexB] = 0;
                currentConvErrors[indexC] = 0;
                currentConvErrors[indexD] = 0;
                currentConvErrors[maxIndex] = currentPoolOutGradient[y * poolH + x];
            }
        }
    }

    // ReLU掩膜
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float* currentConvErrors = convErrors + (index * eachW * eachH);
        float* currentFeatureMap = featureMap + (index * eachW * eachH);
        for (int x = 0; x < eachW; x ++) {
            for (int y = 0; y < eachH; y ++) {
                int positon = y * eachW + x;
                if (currentFeatureMap[positon] <= 0) {
                    currentConvErrors[positon] = 0;
                }
            }
        }
    }

    // 算核梯度
    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        float* currentConvErrors = convErrors + (index * eachW * eachH);
        for(int dx = 0; dx < K; dx++) {
            for(int dy = 0; dy < K; dy++) {
                float sum = 0;
                for (int x = 0; x < eachW; x ++) {
                    for (int y = 0; y < eachH; y ++) {
                        sum += inputs[(y+dy)*inputW + (x+dx)] * currentConvErrors[y * eachW + x];
                    }
                }
                convolutionKernelsGradient[index*K*K + dy*K + dx] = sum;
            }
        }
    }
    
    // 更新参数
    // 学习率
    float learnRate = 0.02f;

    #pragma omp parallel for
    for(int index = 0; index < N; index++) {
        for (int dx = 0; dx < K; dx ++) {
            for (int dy = 0; dy < K; dy ++) {
                int position = index*K*K + dy*K + dx;
                convolutionKernels[position] -= learnRate * convolutionKernelsGradient[position];
            }
        }
    }
    

    #pragma omp parallel for
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        bias[indexOfOut] -= learnRate * errors[indexOfOut];
    }
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
            fullyConnectedWeights[i * classCount + indexOfOut] -= learnRate * fullyConnectedWeightsGradient[i * classCount + indexOfOut];
        }
    }
    return TrainResult(loss, answerProp);
}

RecognitionResult Cnn::recognition(float *inputs) {
    // step 1 卷积
    int eachW = inputW - K + 1;
    int eachH = inputH - K + 1;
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

    // step3 全局平均池化
    for(int index = 0; index < N; index++) {
        float* currentPool = poolOut + (index * poolW * poolH);
        float sum = 0;
        for (int x = 0; x < poolW; x ++) {
            for (int y = 0; y < poolH; y ++) {
                sum += currentPool[y * poolW + x];
            }
        }
        features[index] = sum / (float)(poolW * poolH);
    }

    // 向前传播
    // stem 1.1 把out初始化为偏置
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        outputs[indexOfOut] = bias[indexOfOut];
    }
    for (int indexOfOut = 0; indexOfOut < classCount; indexOfOut++) {
        // 所有像素对当前结果的贡献值
        float contribution = 0;
        for (int i = 0; i < N; i++) {
            contribution += features[i] * fullyConnectedWeights[i * classCount + indexOfOut];
        }
        outputs[indexOfOut] += contribution;
    }

    // 找到最大值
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
    omp_set_num_threads(5); 
    int count = 0;
    int right = 0;
    long start;
    int used;
    Cnn cnn = Cnn(32, 32, 36);
    cnn.reset();
    for (int round = 0; round < 1000000; round++) {
        TrainResult trainResult(0, 0);
        start = uptime_ms();
        for(int i = 0; i < 5000; i++) {
            RandomSample sample = random_sample("train");
            // printf("train round:%d lable:%d\n", i, sample.label);
            trainResult = cnn.train(sample.sample.floats(), sample.label);
        }
        used = (int)(uptime_ms() - start);
        printf("train round:%d loss:%0.3f answerProp:%03f time:%dms\n", round, trainResult.loss, trainResult.answerProp, used);
        
        count = 0;
        right = 0;
        start = uptime_ms();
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
        used = (int)(uptime_ms() - start);
        printf("train count:%d right:%d right rate:%0.3f time:%dms\n", count, right, right/(float)count, used);

        count = 0;
        right = 0;
        start = uptime_ms();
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
        used = (int)(uptime_ms() - start);
        printf("validation count:%d right:%d right rate:%0.3f time:%dms\n", count, right, right/(float)count, used);
        printf("#######################################\n");
    }
    return 0;
}
