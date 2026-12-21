#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "transformer.h"

using namespace std;

const int contextLength = 48;
const int embeddingSize = 96;
const int headCount = 4;
const int layerCount = 3;
const int feedForwardSize = 256;
const int batchSize = 8;
const int trainSteps = 4000;
const int validationInterval = 500;
const int generationLength = 80;
const float maximumLearningRate = 3e-4f;
const float weightDecay = 0.01f;
const float gradientClipNorm = 1.0f;
const float samplingTemperature = 0.8f;
const int checkpointInterval = 500;
const string checkpointPath = "checkpoint.bin";

vector<string> splitUtf8(const string &text) {
    vector<string> characters;
    for (size_t position = 0; position < text.size();) {
        unsigned char firstByte = (unsigned char)text[position];
        int length = 1;
        if ((firstByte & 0x80) == 0) {
            length = 1;
        } else if ((firstByte & 0xE0) == 0xE0) {
            length = 3;
        } else if ((firstByte & 0xF0) == 0xF0) {
            length = 4;
        } else {
            length = 2;
        }
        if (position + length > text.size()) {
            length = 1;
        }
        characters.push_back(text.substr(position, length));
        position += length;
    }
    return characters;
}

struct CharacterTokenizer {
    vector<string> idToCharacter;
    unordered_map<string, int> characterToId;

    void build(const string &text) {
        for (const string &character : splitUtf8(text)) {
            if (character == "\r") {
                continue;
            }
            if (characterToId.count(character) == 0) {
                int id = (int)idToCharacter.size();
                characterToId[character] = id;
                idToCharacter.push_back(character);
            }
        }
    }

    vector<int> encode(const string &text) const {
        vector<int> tokens;
        for (const string &character : splitUtf8(text)) {
            if (character == "\r") {
                continue;
            }
            auto found = characterToId.find(character);
            if (found != characterToId.end()) {
                tokens.push_back(found->second);
            }
        }
        return tokens;
    }

    string decode(const vector<int> &tokens) const {
        string text;
        for (int token : tokens) {
            if (token >= 0 && token < (int)idToCharacter.size()) {
                text += idToCharacter[token];
            }
        }
        return text;
    }

    int endOfSequenceToken() const {
        auto found = characterToId.find("\n");
        return found == characterToId.end() ? -1 : found->second;
    }
};

string readFile(const string &path) {
    ifstream input(path, ios::binary);
    if (!input) {
        cerr << "无法打开文件: " << path << endl;
        exit(1);
    }
    string contents;
    contents.assign(istreambuf_iterator<char>(input),
                    istreambuf_iterator<char>());
    return contents;
}

float crossEntropyLossAndGradient(const vector<float> &logits,
                                  const vector<int> &targets,
                                  vector<float> &gradLogits,
                                  int sequenceLength, int vocabularySize) {
    gradLogits.assign(sequenceLength * vocabularySize, 0.0f);
    float totalLoss = 0.0f;

#pragma omp parallel for schedule(static) reduction(+:totalLoss)
    for (int position = 0; position < sequenceLength; ++position) {
        const float *row = logits.data() + (size_t)position * vocabularySize;
        float maximumLogit = row[0];
        for (int vocab = 1; vocab < vocabularySize; ++vocab) {
            if (row[vocab] > maximumLogit) {
                maximumLogit = row[vocab];
            }
        }

        float sumExponent = 0.0f;
        for (int vocab = 0; vocab < vocabularySize; ++vocab) {
            sumExponent += exp(row[vocab] - maximumLogit);
        }

        totalLoss += log(sumExponent) -
                     (row[targets[position]] - maximumLogit);

        for (int vocab = 0; vocab < vocabularySize; ++vocab) {
            float probability = exp(row[vocab] - maximumLogit) / sumExponent;
            float targetValue = (vocab == targets[position]) ? 1.0f : 0.0f;
            gradLogits[(size_t)position * vocabularySize + vocab] =
                (probability - targetValue) / sequenceLength;
        }
    }
    return totalLoss / sequenceLength;
}

float evaluateLoss(LanguageModel &model, const vector<int> &tokens) {
    if ((int)tokens.size() < contextLength + 1) {
        return 0.0f;
    }
    float totalLoss = 0.0f;
    int windowCount = 0;
    for (int start = 0;
         start + contextLength + 1 <= (int)tokens.size();
         start += contextLength) {
        vector<int> inputs(tokens.begin() + start,
                           tokens.begin() + start + contextLength);
        vector<int> targets(tokens.begin() + start + 1,
                            tokens.begin() + start + contextLength + 1);
        vector<float> logits = model.forward(inputs);
        vector<float> gradLogits;
        totalLoss += crossEntropyLossAndGradient(
            logits, targets, gradLogits, contextLength, model.vocabularySize);
        ++windowCount;
    }
    return totalLoss / max(1, windowCount);
}

void zeroGradients(const vector<Parameter *> &parameters) {
    for (Parameter *parameter : parameters) {
        fill(parameter->gradient.begin(), parameter->gradient.end(), 0.0f);
    }
}

void scaleGradients(const vector<Parameter *> &parameters, float scale) {
    for (Parameter *parameter : parameters) {
        for (float &gradient : parameter->gradient) {
            gradient *= scale;
        }
    }
}

float gradientNorm(const vector<Parameter *> &parameters) {
    float squaredNorm = 0.0f;
    for (Parameter *parameter : parameters) {
        for (float gradient : parameter->gradient) {
            squaredNorm += gradient * gradient;
        }
    }
    return sqrt(squaredNorm);
}

void clipGradients(const vector<Parameter *> &parameters, float maximumNorm) {
    float norm = gradientNorm(parameters);
    if (norm > maximumNorm) {
        scaleGradients(parameters, maximumNorm / (norm + 1e-6f));
    }
}

float learningRateAtStep(int step, int totalSteps, float maximumRate) {
    int warmupSteps = min(200, totalSteps / 10);
    if (warmupSteps == 0) {
        return maximumRate;
    }
    if (step < warmupSteps) {
        return maximumRate * (float)(step + 1) / warmupSteps;
    }
    return maximumRate;
}

void applyAdamW(const vector<Parameter *> &parameters, float learningRate,
                int step, float decay) {
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float epsilon = 1e-8f;
    float biasCorrection1 = 1.0f - pow(beta1, (float)step);
    float biasCorrection2 = 1.0f - pow(beta2, (float)step);

    for (Parameter *parameter : parameters) {
        for (int index = 0; index < (int)parameter->value.size(); ++index) {
            float gradient = parameter->gradient[index];
            parameter->firstMoment[index] =
                beta1 * parameter->firstMoment[index] +
                (1.0f - beta1) * gradient;
            parameter->secondMoment[index] =
                beta2 * parameter->secondMoment[index] +
                (1.0f - beta2) * gradient * gradient;

            float firstMomentHat =
                parameter->firstMoment[index] / biasCorrection1;
            float secondMomentHat =
                parameter->secondMoment[index] / biasCorrection2;
            parameter->value[index] -=
                learningRate *
                (firstMomentHat / (sqrt(secondMomentHat) + epsilon) +
                 decay * parameter->value[index]);
        }
    }
}

int sampleNextToken(const vector<float> &logits, int offset,
                    int vocabularySize, float temperature, mt19937 &rng) {
    float maximumLogit = logits[offset];
    for (int vocab = 1; vocab < vocabularySize; ++vocab) {
        if (logits[offset + vocab] > maximumLogit) {
            maximumLogit = logits[offset + vocab];
        }
    }

    vector<float> probabilities(vocabularySize, 0.0f);
    float sumProbability = 0.0f;
    for (int vocab = 0; vocab < vocabularySize; ++vocab) {
        probabilities[vocab] =
            exp((logits[offset + vocab] - maximumLogit) / temperature);
        sumProbability += probabilities[vocab];
    }

    uniform_real_distribution<float> distribution(0.0f, sumProbability);
    float randomValue = distribution(rng);
    float cumulative = 0.0f;
    for (int vocab = 0; vocab < vocabularySize; ++vocab) {
        cumulative += probabilities[vocab];
        if (randomValue <= cumulative) {
            return vocab;
        }
    }
    return vocabularySize - 1;
}

string generateText(LanguageModel &model, const CharacterTokenizer &tokenizer,
                    const string &seedText, int newTokenCount, mt19937 &rng) {
    vector<int> contextTokens = tokenizer.encode(seedText);
    while ((int)contextTokens.size() > model.contextLength) {
        contextTokens.erase(contextTokens.begin());
    }
    if (contextTokens.empty()) {
        contextTokens.push_back(0);
    }

    vector<int> generatedTokens = contextTokens;
    int endToken = tokenizer.endOfSequenceToken();
    for (int step = 0; step < newTokenCount; ++step) {
        vector<float> logits = model.forward(contextTokens);
        int lastPosition = (int)contextTokens.size() - 1;
        int nextToken = sampleNextToken(
            logits, lastPosition * model.vocabularySize, model.vocabularySize,
            samplingTemperature, rng);
        if (nextToken == endToken) {
            break;
        }
        contextTokens.push_back(nextToken);
        generatedTokens.push_back(nextToken);
        if ((int)contextTokens.size() > model.contextLength) {
            contextTokens.erase(contextTokens.begin());
        }
    }
    return tokenizer.decode(generatedTokens);
}

const string checkpointMagic = "TINYGPT1";

void saveCheckpoint(const string &path, LanguageModel &model,
                    const vector<Parameter *> &parameters, int step) {
    ofstream output(path, ios::binary | ios::trunc);
    if (!output) {
        cerr << "无法写入检查点: " << path << endl;
        return;
    }
    output.write(checkpointMagic.data(), 8);
    int header[7] = {model.vocabularySize, model.contextLength,
                     model.embeddingSize, model.headCount,
                     model.layerCount,    model.feedForwardSize,
                     step};
    output.write((const char *)header, sizeof(header));
    for (Parameter *parameter : parameters) {
        int size = (int)parameter->value.size();
        output.write((const char *)&size, sizeof(int));
        output.write((const char *)parameter->value.data(), size * sizeof(float));
        output.write((const char *)parameter->firstMoment.data(), size * sizeof(float));
        output.write((const char *)parameter->secondMoment.data(), size * sizeof(float));
    }
}

bool loadCheckpoint(const string &path, LanguageModel &model,
                    const vector<Parameter *> &parameters, int &step) {
    ifstream input(path, ios::binary);
    if (!input) {
        cerr << "无法读取检查点: " << path << endl;
        return false;
    }
    char magic[8];
    input.read(magic, 8);
    if (string(magic, 8) != checkpointMagic) {
        cerr << "检查点格式不匹配" << endl;
        return false;
    }
    int header[7];
    input.read((char *)header, sizeof(header));
    if (header[0] != model.vocabularySize || header[1] != model.contextLength ||
        header[2] != model.embeddingSize || header[3] != model.headCount ||
        header[4] != model.layerCount || header[5] != model.feedForwardSize) {
        cerr << "检查点与当前模型规模不一致" << endl;
        return false;
    }
    step = header[6];
    for (Parameter *parameter : parameters) {
        int size = 0;
        input.read((char *)&size, sizeof(int));
        if (size != (int)parameter->value.size()) {
            cerr << "检查点参数数量不一致" << endl;
            return false;
        }
        input.read((char *)parameter->value.data(), size * sizeof(float));
        input.read((char *)parameter->firstMoment.data(), size * sizeof(float));
        input.read((char *)parameter->secondMoment.data(), size * sizeof(float));
    }
    if (!input) {
        cerr << "检查点读取不完整" << endl;
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    int threadCount = 0;
    vector<string> positionalArguments;
    for (int index = 1; index < argc; ++index) {
        string argument = argv[index];
        if (argument == "-j") {
            if (index + 1 >= argc) {
                cerr << "-j 需要一个线程数" << endl;
                return 1;
            }
            threadCount = atoi(argv[++index]);
            if (threadCount <= 0) {
                cerr << "-j 必须是正整数" << endl;
                return 1;
            }
        } else {
            positionalArguments.push_back(argument);
        }
    }

    string mode = positionalArguments.empty() ? "resume" : positionalArguments[0];
    string prompt = "今天";
    int trainingSteps = trainSteps;
    if (mode == "generate" && positionalArguments.size() > 1) {
        prompt = positionalArguments[1];
    } else if ((mode == "train" || mode == "resume") &&
               positionalArguments.size() > 1) {
        trainingSteps = atoi(positionalArguments[1].c_str());
    }
    if (mode != "train" && mode != "resume" && mode != "generate" &&
        mode != "chat") {
        cerr << "用法: ./main [-j 线程数] [resume [步数] | train [步数] | generate <输入> | chat]" << endl;
        cerr << "无参数默认 resume；首次训练请用 ./main train" << endl;
        return 1;
    }

#ifdef _OPENMP
    if (threadCount > 0) {
        omp_set_num_threads(threadCount);
    }
    cout << "threads: " << omp_get_max_threads() << endl;
#else
    if (threadCount > 0) {
        cerr << "编译时未启用 OpenMP，-j 被忽略" << endl;
    }
#endif

    string trainText = readFile("dataset/train.txt");
    string validationText = readFile("dataset/validation.txt");

    CharacterTokenizer tokenizer;
    tokenizer.build(trainText);
    vector<int> trainTokens = tokenizer.encode(trainText);
    vector<int> validationTokens = tokenizer.encode(validationText);

    int vocabularySize = (int)tokenizer.idToCharacter.size();
    cout << "vocabulary: " << vocabularySize
         << " train tokens: " << trainTokens.size()
         << " validation tokens: " << validationTokens.size() << endl;

    mt19937 initializationRng(42);
    LanguageModel model(vocabularySize, contextLength, embeddingSize, headCount,
                        layerCount, feedForwardSize, initializationRng);

    vector<Parameter *> parameters;
    model.collectParameters(parameters);

    size_t parameterCount = 0;
    for (Parameter *parameter : parameters) {
        parameterCount += parameter->value.size();
    }
    cout << "parameters: " << parameterCount << endl;

    int loadedStep = 0;
    if (mode == "resume" || mode == "generate" || mode == "chat") {
        if (!loadCheckpoint(checkpointPath, model, parameters, loadedStep)) {
            if (mode == "resume") {
                cerr << "首次训练请用: ./main train" << endl;
            }
            return 1;
        }
        cout << "loaded checkpoint at step " << loadedStep << endl;
    }

    if (mode == "generate") {
        mt19937 samplingRng(123);
        cout << generateText(model, tokenizer, prompt, generationLength,
                             samplingRng)
             << endl;
        return 0;
    }

    if (mode == "chat") {
        mt19937 samplingRng(123);
        string line;
        while (true) {
            cout << "输入: " << flush;
            if (!getline(cin, line)) {
                break;
            }
            if (line == "exit" || line == "quit") {
                break;
            }
            cout << generateText(model, tokenizer, line, generationLength,
                                 samplingRng)
                 << endl;
        }
        return 0;
    }

    int startStep = (mode == "resume") ? loadedStep : 0;
    int totalSteps = startStep + trainingSteps;
    mt19937 samplingRng(123);
    uniform_int_distribution<int> startDistribution(
        0, (int)trainTokens.size() - contextLength - 1);
    auto trainingStartTime = chrono::steady_clock::now();

    for (int step = startStep + 1; step <= totalSteps; ++step) {
        zeroGradients(parameters);
        float stepLoss = 0.0f;

        for (int batch = 0; batch < batchSize; ++batch) {
            int start = startDistribution(samplingRng);
            vector<int> inputs(trainTokens.begin() + start,
                               trainTokens.begin() + start + contextLength);
            vector<int> targets(trainTokens.begin() + start + 1,
                                trainTokens.begin() + start + contextLength + 1);

            vector<float> logits = model.forward(inputs);
            vector<float> gradLogits;
            stepLoss += crossEntropyLossAndGradient(
                logits, targets, gradLogits, contextLength, vocabularySize);
            model.backward(gradLogits);
        }

        stepLoss /= batchSize;
        scaleGradients(parameters, 1.0f / batchSize);
        clipGradients(parameters, gradientClipNorm);
        int localStep = step - startStep;
        float learningRate =
            learningRateAtStep(localStep, trainingSteps, maximumLearningRate);
        applyAdamW(parameters, learningRate, step, weightDecay);

        if (step == startStep + 1 || step % validationInterval == 0 ||
            step == totalSteps) {
            float validationLoss = evaluateLoss(model, validationTokens);
            double elapsedSeconds = chrono::duration<double>(
                chrono::steady_clock::now() - trainingStartTime).count();
            cout << "step " << step << " train_loss " << stepLoss
                 << " validation_loss " << validationLoss << " lr "
                 << learningRate << " elapsed " << elapsedSeconds << "s"
                 << endl;
        }

        if (step % checkpointInterval == 0 || step == totalSteps) {
            saveCheckpoint(checkpointPath, model, parameters, step);
            cout << "checkpoint saved at step " << step << endl;
        }
    }

    cout << generateText(model, tokenizer, "今天", generationLength,
                         samplingRng)
         << endl;
    return 0;
}
