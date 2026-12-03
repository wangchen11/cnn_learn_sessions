共享数据集说明（dataset_32x32）
=====================================

一、任务
-------
用 32×32 像素的二值图做“数字 + 大写字母”识别，共 36 个类别。
类别索引：0~9 对应数字 0~9；10~35 对应大写字母 A~Z。
详细对应关系见 label_map.txt。

二、文件格式
-----------
所有样本都是人类可读可编辑的纯文本点阵文件：

  train_readable/            训练集，720 个 .txt 文件
  validation_readable/       验证集，72 个 .txt 文件（Arial Bold / Verdana Bold）

每个文件正好 32 行，每行正好 32 个字符：
  '#' = 有笔画的像素（对应数值 1）
  '.' = 空白背景（对应数值 0）

图像从上到下、从左到右排列。文件内容不附带任何表头，类别信息写在文件名里。

数据位置与共享方式
-----------------
本目录位于工作区根目录（cnn_learn/dataset_32x32/），所有课程共用这一份数据，
各 session 目录下不再保留 dataset 副本。

各课程的 db.cpp 用相对路径引用：

  oss << "../dataset_32x32/" << split << "_readable/"

因为 run.sh / run_db.sh 都在各自的 session 目录下执行，当前目录是
sessionXXXX/，所以用 ../ 回到根目录。新增课程时照抄这一行即可。

三、数据集划分
-------------
训练集：720 个样本 = 36 类 × 20 个变体（train_readable/）
  - v1~v3：原几何字形，基准 / 左移3 / 右移3
  - v4~v11：8 种系统字体各一版（Tahoma、Segoe UI、Calibri、
    Times New Roman、Georgia、Trebuchet MS、Franklin Gothic Medium、
    Candara），居中
  - v12~v19：上述 8 种字体各带一个位移（上2 / 下2 / 左2 / 右2 循环）
  - v20：第一种字体，左上 2

验证集：72 个样本 = 36 类 × 2 个变体（validation_readable/）
  - 字形：两种系统字体，变体 1 = Arial Bold，变体 2 = Verdana Bold
  - 位置：居中、无位移；墨迹归一化为高 21 像素、宽不超过 26 像素
  - 用途：字形与训练集完全不同，用来检验模型学的是“形状”，
    还是“训练字体 + 固定位置”

四、文件命名
-----------
train_readable/00_0_v1.txt      → 类别 0（数字 0），训练变体 1
validation_readable/10_A_v1.txt → 类别 10（字母 A），验证变体 1

文件名格式：类别索引_字符_变体编号.txt

五、给第一课的一点提示
---------------------
单层映射网络（没有卷积、没有隐藏层）通常对平移很敏感：同一个字符换个
位置，它很可能认不出来。这正是这节课值得观察的现象。如果你发现验证集
准确率明显低于训练集，那不是素材出错了，而是单层结构本身的局限。

六、代码结构（库 + 验证程序）
----------------------------
session0001_single_layer/ 下的文件分工：

  db.h / db.cpp    C++ 核心库（namespace db）。只有 Sample 类、路径生成、
                   读取与校验、随机取样本，不含显示逻辑，也不含 main 函数。
                   Sample 内部持有 char* pixel 和 float* values 两块数组
                   （各 1024 个元素，32x32 展平、行优先）：pixel 存 '#' 和 '.'，
                   values 存对应的 1.0f 和 0.0f，由 set() 写入时同步转换。
                   构造函数分配、析构函数 delete[] 释放两块；并实现了拷贝构造、
                   拷贝赋值、移动构造、移动赋值，按值传递不会二次释放。
                   访问用 get(row,col) / set(row,col,value) / data()（char*）
                   或 floats()（float*，训练时可直接当输入 x 用，无需自己展开
                   转换）。注意：若直接用 data() 改 pixel，values 不会自动同步，
                   应改用 set()。
                   文件用 ifstream 自动关闭，错误用异常抛出，随机状态由
                   std::mt19937 维护。
                   random_sample() 返回 RandomSample（图片 + 答案 label），
                   seed() 固定随机种子以便复现。
  main_db.cpp      验证程序。调用 db 库读取样本，再把点阵打印出来人工核对。
  run_db.sh        编译并运行 main_db。
  main.cpp / run.sh 保持原样，未改动。

在 session0001_single_layer 目录下执行：

  ./run_db.sh random           从训练集随机取一个样本，显示图片和答案 t
  ./run_db.sh random validation 从验证集随机取一个样本
  ./run_db.sh train 10         显示训练集中类别 10（字母 A）的第 1 个变体
  ./run_db.sh train 10 3       显示同一个类别的第 3 个变体
  ./run_db.sh validation 10 2  显示验证集中类别 10 的第 2 个变体
  ./run_db.sh ../dataset_32x32/train_readable/00_0_v1.txt   直接显示指定文件

不带参数运行 ./run_db.sh 会打印用法说明。库函数会检查样本是否严格为
32 行、每行 32 个字符，并只接受 '#' 和 '.' 两种字符。
