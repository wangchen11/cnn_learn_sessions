session0004_transformer
========================

这是一个从零实现的小型 GPT 风格语言模型（decoder-only Transformer）。
纯 C++17，只用标准库，纯 CPU 运行，没有外部依赖。

目标不是跑得快，而是把每一步摆在明面上：
数据怎么进来、Embedding 怎么查、注意力怎么算、loss 怎么反传、参数怎么更新。

一、文件
--------
transformer.h   模型结构
                Parameter / Linear / Embedding / LayerNorm
                Attention / FeedForward / TransformerBlock / LanguageModel
main.cpp        字符分词、语料读取、交叉熵、AdamW、训练循环、采样生成
run.sh          编译并运行
dataset/        train.txt、validation.txt

二、数据流
---------
文本
  ↓ 字符级 tokenizer
token id 序列
  ↓ 查表
token embedding + position embedding
  ↓
Transformer Block × layerCount
  ↓
LayerNorm
  ↓
线性输出层（dimension → vocabularySize）
  ↓
softmax
  ↓
下一个字符的概率

每个 Transformer Block 内部：

x = x + Attention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))

Attention 是带因果掩码的多头自注意力：位置 t 只能看 0..t。
FeedForward 是 Linear → GELU → Linear。

三、训练
--------
目标：给定前文，预测下一个字符（next-token prediction）。
损失：交叉熵。
优化：AdamW + warmup + 固定学习率 + 梯度裁剪。
反向传播全部手写：从 loss 穿过输出层、LayerNorm、Attention、FFN、Embedding。
语料每行是一个句子，换行符也作为一个 token（EOS）。
模型学会在句末输出换行符；generate / chat 采样到它时停止。

四、默认规模
------------
contextLength   = 48
embeddingSize   = 96
headCount       = 4
layerCount      = 3
feedForwardSize = 256
batchSize       = 8
trainSteps      = 4000
vocabularySize  = 1999（1998 个字符 + 换行符 EOS，由当前语料自动统计）
learningRate    = 前 200 步 warmup，之后固定 3e-4

这是一个结构演示用的小模型，当前语料下参数量约 65 万。
真正的大语言模型是同一套结构，把维度、层数、数据量放大很多倍。

五、运行与模式
--------------
在 WSL 里先编译：

  cd session0004_transformer
  g++ -O2 -std=c++17 -fopenmp -Wall main.cpp -o main

线程数可以用 -j 指定，例如 4 线程：

  ./main -j 4 train

也可以用环境变量：

  OMP_NUM_THREADS=4 ./main train

或直接：

  ./run.sh -j 4 train

模式：

  ./main                       无参数默认 resume，加载 checkpoint.bin 再训练 4000 步
  ./main -j 4                  4 线程 resume
  ./main train                 从零训练 4000 步（新建必须显式写 train）
  ./main train 1000            从零训练 1000 步
  ./main resume                加载 checkpoint.bin，再训练 4000 步
  ./main resume 2000           加载 checkpoint.bin，再训练 2000 步
  ./main generate "今天"       加载 checkpoint，从输入续写 80 字
  ./main chat                  加载 checkpoint，循环输入并续写，exit 退出

首次训练没有 checkpoint 时，必须用 ./main train；直接 ./main 会尝试 resume 并失败。
训练日志里的 elapsed 是本次训练开始后的累计耗时（秒）。

-j 可以放在任意位置，例如：

  ./main -j 4 generate "今天"
  ./main train 1000 -j 2

每次训练隔 500 步保存一次 checkpoint.bin，训练结束时也会保存。
checkpoint 里包括：模型参数、AdamW 的 firstMoment / secondMoment、当前步数。
resume 会接着原来的步数继续，优化器状态也从 checkpoint 恢复。

注意：这是 base 语言模型，不是指令微调的问答模型。
输入后得到的是「续写」，不是严格意义上的问答。

六、检查点
----------
checkpoint.bin 是二进制文件，和当前模型的维度、词表绑定。
generate / chat 仍会读 dataset/train.txt 来构建字符表。
加入换行符 EOS 后词表从 173 变为 174，旧的 checkpoint.bin 需要删除后重新训练。
如果改了 main.cpp 顶部的模型规模或换了语料，旧的 checkpoint 会加载失败，
需要先删掉 checkpoint.bin 再从头训练。

七、改规模
----------
改 main.cpp 顶部的常量：

  contextLength
  embeddingSize
  headCount
  layerCount
  feedForwardSize
  batchSize
  trainSteps

注意 embeddingSize 必须能被 headCount 整除。

八、换语料
----------
替换 dataset/train.txt 和 dataset/validation.txt 即可。
字符表会从训练集自动生成，不需要手动建表。

九、当前语料
------------
dataset 是从瑞文网小学作文、日记栏目整理的范文，清洗成逐句文本，
并过滤到高频 2000 字：
train.txt 32083 行、766315 字符；validation.txt 3564 行、84805 字符；
共 1998 个不同字符，加换行符 EOS 后词表为 1999。
平均句长约 24 字，句子简短、口语化。
来源和处理方式见 dataset/SOURCE.txt。


