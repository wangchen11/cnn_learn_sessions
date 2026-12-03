# 第二课数据结构

## 参数

| 参数 | 值 |
| --- | --- |
| inputW / inputH | 32 |
| K | 3 |
| N | 16 |
| classCount | 36 |

## 张量形状

| 变量 | 含义 | 形状 / 大小 | 真实值 |
| --- | --- | --- | --- |
| inputs | 输入 | inputW × inputH = 32 × 32 | 1024 |
| convolutionKernels | 卷积核 | N × K × K = 16 × 3 × 3 | 144 |
| featureMap | 特征图 | N × (inputW − K + 1) × (inputH − K + 1) = 16 × 30 × 30 | 14400 |
| poolOut | 池化输出 | N × ((inputW − K + 1)/2) × ((inputH − K + 1)/2) = 16 × 15 × 15 | 3600 |
| features | 特征 | N = 16 | 16 |
| outputs | 输出 | classCount = 36 | 36 |
| props | softmax 概率 | classCount = 36 | 36 |
| errors | 误差 | classCount = 36 | 36 |
| fullyConnectedWeights | 全连接权重 | N × classCount = 16 × 36 | 576 |
| fullyConnectedWeightsGradient | 全连接权重梯度 | N × classCount = 16 × 36 | 576 |
| featuresGradient | 特征梯度 | N = 16 | 16 |
| poolOutGradient | 池化输出梯度 | N × ((inputW − K + 1)/2) × ((inputH − K + 1)/2) = 16 × 15 × 15 | 3600 |
| convErrors | 卷积层误差图 | N × (inputW − K + 1) × (inputH − K + 1) = 16 × 30 × 30 | 14400 |
| convolutionKernelsGradient | 核梯度 | N × K × K = 16 × 3 × 3 | 144 |
| bias | 输出偏置 | classCount = 36 | 36 |



训练过程

```c
step01 1*32*32 ==N个3x3卷积+ReLU==> N*30*30    : inputs[1*32*32] => featureMap[N*30*30] by convolutionKernels
step02 N*30*30 ==2x2最大池化======> N*15*15    : featureMap[N*30*30] => poolOut[N*15*15]
step03 N*15*15 ==全局平均池化======> N          : poolOut[N*15*15] => features[N]
step04 N       ==全连接===========> 36         : features[N] => outputs by (fullyConnectedWeights, bias)
step05 36      ==softmax=========> 36         : outputs => props
step06 36      ==算误差===========> 36         : props => errors[36] by answer
step07 N,36    ==算梯度===========> N * 36     : features[N],errors[36]=> fullyConnectedWeightsGradient[N*36]
step08 N*36,36 ==算梯度===========> N          : fullyConnectedWeights[N*36],errors[36] => featuresGradient[N]
step09 N       ==算梯度===========> N*15*15    : featuresGradient[N] => poolOutGradient[N*15*15]
step10 N*30*30 ==最大池化反转======> N*30*30    : poolOutGradient[N*15*15],featureMap[N*30*30] => convErrors[N*30*30]
step11 N*30*30,N*30*30 ==ReLU============> N*30*30 : featureMap[N*30*30],convErrors[N*30*30] => convErrors[N*30*30]
step12 1*32*32,N*30*30 ==算核梯度==> N*3*3      : inputs[1*32*32],convErrors[N*30*30] =>  convolutionKernelsGradient[N*3*3]
step13 N*3*3   ==学习=============> N*3*3      : convolutionKernelsGradient[N*3*3] =>  convolutionKernels[N*3*3] by learnRate
step14 36      ==学习=============> 36          : biasGradient[36] => bias[36] by learnRate
step15 N*36    ==学习=============> N*36       : fullyConnectedWeightsGradient[N*36] => fullyConnectedWeights[N*36] by learnRate

```

