#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace std;

struct Parameter {
    vector<float> value;
    vector<float> gradient;
    vector<float> firstMoment;
    vector<float> secondMoment;

    Parameter() = default;

    explicit Parameter(int size)
        : value(size, 0.0f),
          gradient(size, 0.0f),
          firstMoment(size, 0.0f),
          secondMoment(size, 0.0f) {}
};

inline float randomNormal(mt19937 &rng, float stddev) {
    normal_distribution<float> distribution(0.0f, stddev);
    return distribution(rng);
}

struct Linear {
    int inputSize;
    int outputSize;
    Parameter weight;
    Parameter bias;
    int rowCount = 0;
    vector<float> inputCache;

    Linear(int inputSize, int outputSize, mt19937 &rng, float initStddev = 0.02f)
        : inputSize(inputSize),
          outputSize(outputSize),
          weight(inputSize * outputSize),
          bias(outputSize) {
        for (float &value : weight.value) {
            value = randomNormal(rng, initStddev);
        }
    }

    vector<float> forward(const vector<float> &input, int rows) {
        rowCount = rows;
        inputCache = input;
        vector<float> output(rows * outputSize, 0.0f);
#pragma omp parallel for schedule(static)
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < outputSize; ++column) {
                float sum = bias.value[column];
                for (int inner = 0; inner < inputSize; ++inner) {
                    sum += input[row * inputSize + inner] *
                           weight.value[inner * outputSize + column];
                }
                output[row * outputSize + column] = sum;
            }
        }
        return output;
    }

    vector<float> backward(const vector<float> &gradOutput) {
        vector<float> gradInput(rowCount * inputSize, 0.0f);
#pragma omp parallel for schedule(static)
        for (int row = 0; row < rowCount; ++row) {
            for (int column = 0; column < outputSize; ++column) {
                float grad = gradOutput[row * outputSize + column];
                for (int inner = 0; inner < inputSize; ++inner) {
                    gradInput[row * inputSize + inner] +=
                        grad * weight.value[inner * outputSize + column];
                }
            }
        }

#pragma omp parallel for schedule(static)
        for (int column = 0; column < outputSize; ++column) {
            float biasGradient = 0.0f;
            for (int row = 0; row < rowCount; ++row) {
                biasGradient += gradOutput[row * outputSize + column];
            }
            bias.gradient[column] += biasGradient;

            for (int inner = 0; inner < inputSize; ++inner) {
                float weightGradient = 0.0f;
                for (int row = 0; row < rowCount; ++row) {
                    weightGradient +=
                        gradOutput[row * outputSize + column] *
                        inputCache[row * inputSize + inner];
                }
                weight.gradient[inner * outputSize + column] += weightGradient;
            }
        }
        return gradInput;
    }

    void collectParameters(vector<Parameter *> &parameters) {
        parameters.push_back(&weight);
        parameters.push_back(&bias);
    }
};

struct Embedding {
    int vocabularySize;
    int dimension;
    Parameter weight;
    vector<int> tokenCache;

    Embedding(int vocabularySize, int dimension, mt19937 &rng, float initStddev = 0.02f)
        : vocabularySize(vocabularySize),
          dimension(dimension),
          weight(vocabularySize * dimension) {
        for (float &value : weight.value) {
            value = randomNormal(rng, initStddev);
        }
    }

    vector<float> forward(const vector<int> &tokens) {
        tokenCache = tokens;
        vector<float> output(tokens.size() * dimension, 0.0f);
        for (int row = 0; row < (int)tokens.size(); ++row) {
            for (int column = 0; column < dimension; ++column) {
                output[row * dimension + column] =
                    weight.value[tokens[row] * dimension + column];
            }
        }
        return output;
    }

    void backward(const vector<float> &gradOutput) {
        for (int row = 0; row < (int)tokenCache.size(); ++row) {
            int token = tokenCache[row];
            for (int column = 0; column < dimension; ++column) {
                weight.gradient[token * dimension + column] +=
                    gradOutput[row * dimension + column];
            }
        }
    }

    void collectParameters(vector<Parameter *> &parameters) {
        parameters.push_back(&weight);
    }
};

struct LayerNorm {
    int size;
    Parameter gamma;
    Parameter beta;
    int rowCount = 0;
    vector<float> normalizedCache;
    vector<float> inverseStandardDeviationCache;

    explicit LayerNorm(int size)
        : size(size), gamma(size), beta(size) {
        for (float &value : gamma.value) {
            value = 1.0f;
        }
    }

    vector<float> forward(const vector<float> &input, int rows) {
        rowCount = rows;
        normalizedCache.assign(rows * size, 0.0f);
        inverseStandardDeviationCache.assign(rows, 0.0f);
        vector<float> output(rows * size, 0.0f);
        const float epsilon = 1e-5f;

        for (int row = 0; row < rows; ++row) {
            float mean = 0.0f;
            for (int column = 0; column < size; ++column) {
                mean += input[row * size + column];
            }
            mean /= size;

            float variance = 0.0f;
            for (int column = 0; column < size; ++column) {
                float difference = input[row * size + column] - mean;
                variance += difference * difference;
            }
            variance /= size;

            float inverseStandardDeviation = 1.0f / sqrt(variance + epsilon);
            inverseStandardDeviationCache[row] = inverseStandardDeviation;
            for (int column = 0; column < size; ++column) {
                float normalized =
                    (input[row * size + column] - mean) * inverseStandardDeviation;
                normalizedCache[row * size + column] = normalized;
                output[row * size + column] =
                    normalized * gamma.value[column] + beta.value[column];
            }
        }
        return output;
    }

    vector<float> backward(const vector<float> &gradOutput) {
        vector<float> gradInput(rowCount * size, 0.0f);

        for (int row = 0; row < rowCount; ++row) {
            float meanGradNormalized = 0.0f;
            float meanGradNormalizedTimesNormalized = 0.0f;
            for (int column = 0; column < size; ++column) {
                float gradNormalized =
                    gradOutput[row * size + column] * gamma.value[column];
                float normalized = normalizedCache[row * size + column];
                meanGradNormalized += gradNormalized;
                meanGradNormalizedTimesNormalized += gradNormalized * normalized;
                gamma.gradient[column] +=
                    gradOutput[row * size + column] * normalized;
                beta.gradient[column] += gradOutput[row * size + column];
            }
            meanGradNormalized /= size;
            meanGradNormalizedTimesNormalized /= size;

            float inverseStandardDeviation = inverseStandardDeviationCache[row];
            for (int column = 0; column < size; ++column) {
                float gradNormalized =
                    gradOutput[row * size + column] * gamma.value[column];
                float normalized = normalizedCache[row * size + column];
                gradInput[row * size + column] =
                    inverseStandardDeviation *
                    (gradNormalized - meanGradNormalized -
                     normalized * meanGradNormalizedTimesNormalized);
            }
        }
        return gradInput;
    }

    void collectParameters(vector<Parameter *> &parameters) {
        parameters.push_back(&gamma);
        parameters.push_back(&beta);
    }
};

const float geluScale = 0.7978845608f;

inline float geluForward(float value) {
    float inner = geluScale * (value + 0.044715f * value * value * value);
    return 0.5f * value * (1.0f + tanh(inner));
}

inline float geluBackward(float value) {
    float inner = geluScale * (value + 0.044715f * value * value * value);
    float tanhInner = tanh(inner);
    float sechSquare = 1.0f - tanhInner * tanhInner;
    return 0.5f * (1.0f + tanhInner) +
           0.5f * value * sechSquare * geluScale *
               (1.0f + 3.0f * 0.044715f * value * value);
}

struct Attention {
    int embeddingSize;
    int headCount;
    int headSize;
    Linear queryProjection;
    Linear keyProjection;
    Linear valueProjection;
    Linear outputProjection;

    int sequenceLength = 0;
    vector<float> queryCache;
    vector<float> keyCache;
    vector<float> valueCache;
    vector<float> attentionWeightCache;

    Attention(int embeddingSize, int headCount, mt19937 &rng)
        : embeddingSize(embeddingSize),
          headCount(headCount),
          headSize(embeddingSize / headCount),
          queryProjection(embeddingSize, embeddingSize, rng),
          keyProjection(embeddingSize, embeddingSize, rng),
          valueProjection(embeddingSize, embeddingSize, rng),
          outputProjection(embeddingSize, embeddingSize, rng) {}

    vector<float> forward(const vector<float> &input, int sequenceLength) {
        this->sequenceLength = sequenceLength;
        queryCache = queryProjection.forward(input, sequenceLength);
        keyCache = keyProjection.forward(input, sequenceLength);
        valueCache = valueProjection.forward(input, sequenceLength);

        attentionWeightCache.assign(
            headCount * sequenceLength * sequenceLength, 0.0f);
        vector<float> concatenated(sequenceLength * embeddingSize, 0.0f);
        float scale = 1.0f / sqrt((float)headSize);

        for (int head = 0; head < headCount; ++head) {
            for (int queryPosition = 0; queryPosition < sequenceLength;
                 ++queryPosition) {
                vector<float> scores(sequenceLength, 0.0f);
                float maxScore = -1e30f;
                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    float score = 0.0f;
                    for (int dimension = 0; dimension < headSize; ++dimension) {
                        score += queryCache[queryPosition * embeddingSize +
                                            head * headSize + dimension] *
                                 keyCache[keyPosition * embeddingSize +
                                          head * headSize + dimension];
                    }
                    score *= scale;
                    scores[keyPosition] = score;
                    if (score > maxScore) {
                        maxScore = score;
                    }
                }

                float sumExponent = 0.0f;
                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    scores[keyPosition] = exp(scores[keyPosition] - maxScore);
                    sumExponent += scores[keyPosition];
                }

                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    float attentionWeight = scores[keyPosition] / sumExponent;
                    attentionWeightCache[
                        (head * sequenceLength + queryPosition) *
                            sequenceLength +
                        keyPosition] = attentionWeight;
                    for (int dimension = 0; dimension < headSize; ++dimension) {
                        concatenated[queryPosition * embeddingSize +
                                     head * headSize + dimension] +=
                            attentionWeight *
                            valueCache[keyPosition * embeddingSize +
                                       head * headSize + dimension];
                    }
                }
            }
        }

        return outputProjection.forward(concatenated, sequenceLength);
    }

    vector<float> backward(const vector<float> &gradOutput) {
        vector<float> gradConcatenated =
            outputProjection.backward(gradOutput);
        vector<float> gradQuery(sequenceLength * embeddingSize, 0.0f);
        vector<float> gradKey(sequenceLength * embeddingSize, 0.0f);
        vector<float> gradValue(sequenceLength * embeddingSize, 0.0f);
        float scale = 1.0f / sqrt((float)headSize);

        for (int head = 0; head < headCount; ++head) {
            for (int queryPosition = 0; queryPosition < sequenceLength;
                 ++queryPosition) {
                vector<float> gradAttention(sequenceLength, 0.0f);
                float weightedGradSum = 0.0f;

                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    float grad = 0.0f;
                    for (int dimension = 0; dimension < headSize; ++dimension) {
                        grad += gradConcatenated[
                                    queryPosition * embeddingSize +
                                    head * headSize + dimension] *
                                valueCache[keyPosition * embeddingSize +
                                           head * headSize + dimension];
                    }
                    gradAttention[keyPosition] = grad;
                    float attentionWeight =
                        attentionWeightCache[
                            (head * sequenceLength + queryPosition) *
                                sequenceLength +
                            keyPosition];
                    weightedGradSum += attentionWeight * grad;
                }

                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    float attentionWeight =
                        attentionWeightCache[
                            (head * sequenceLength + queryPosition) *
                                sequenceLength +
                            keyPosition];
                    float gradScore =
                        attentionWeight *
                        (gradAttention[keyPosition] - weightedGradSum);
                    for (int dimension = 0; dimension < headSize; ++dimension) {
                        gradQuery[queryPosition * embeddingSize +
                                  head * headSize + dimension] +=
                            gradScore *
                            keyCache[keyPosition * embeddingSize +
                                     head * headSize + dimension] *
                            scale;
                        gradKey[keyPosition * embeddingSize +
                                head * headSize + dimension] +=
                            gradScore *
                            queryCache[queryPosition * embeddingSize +
                                       head * headSize + dimension] *
                            scale;
                    }
                }

                for (int keyPosition = 0; keyPosition <= queryPosition;
                     ++keyPosition) {
                    float attentionWeight =
                        attentionWeightCache[
                            (head * sequenceLength + queryPosition) *
                                sequenceLength +
                            keyPosition];
                    for (int dimension = 0; dimension < headSize; ++dimension) {
                        gradValue[keyPosition * embeddingSize +
                                  head * headSize + dimension] +=
                            attentionWeight *
                            gradConcatenated[queryPosition * embeddingSize +
                                             head * headSize + dimension];
                    }
                }
            }
        }

        vector<float> gradQueryInput = queryProjection.backward(gradQuery);
        vector<float> gradKeyInput = keyProjection.backward(gradKey);
        vector<float> gradValueInput = valueProjection.backward(gradValue);
        vector<float> gradInput = gradQueryInput;
        for (int index = 0; index < (int)gradInput.size(); ++index) {
            gradInput[index] += gradKeyInput[index] + gradValueInput[index];
        }
        return gradInput;
    }

    void collectParameters(vector<Parameter *> &parameters) {
        queryProjection.collectParameters(parameters);
        keyProjection.collectParameters(parameters);
        valueProjection.collectParameters(parameters);
        outputProjection.collectParameters(parameters);
    }
};

struct FeedForward {
    Linear firstProjection;
    Linear secondProjection;
    vector<float> hiddenCache;

    FeedForward(int embeddingSize, int feedForwardSize, mt19937 &rng)
        : firstProjection(embeddingSize, feedForwardSize, rng),
          secondProjection(feedForwardSize, embeddingSize, rng) {}

    vector<float> forward(const vector<float> &input, int rows) {
        vector<float> hidden = firstProjection.forward(input, rows);
        for (float &value : hidden) {
            value = geluForward(value);
        }
        hiddenCache = hidden;
        return secondProjection.forward(hidden, rows);
    }

    vector<float> backward(const vector<float> &gradOutput) {
        vector<float> gradHidden = secondProjection.backward(gradOutput);
        for (int index = 0; index < (int)gradHidden.size(); ++index) {
            gradHidden[index] *= geluBackward(hiddenCache[index]);
        }
        return firstProjection.backward(gradHidden);
    }

    void collectParameters(vector<Parameter *> &parameters) {
        firstProjection.collectParameters(parameters);
        secondProjection.collectParameters(parameters);
    }
};

struct TransformerBlock {
    LayerNorm firstNorm;
    Attention attention;
    LayerNorm secondNorm;
    FeedForward feedForward;
    vector<float> residualAfterAttention;

    TransformerBlock(int embeddingSize, int headCount, int feedForwardSize,
                     mt19937 &rng)
        : firstNorm(embeddingSize),
          attention(embeddingSize, headCount, rng),
          secondNorm(embeddingSize),
          feedForward(embeddingSize, feedForwardSize, rng) {}

    vector<float> forward(const vector<float> &input, int sequenceLength) {
        vector<float> firstNormOutput =
            firstNorm.forward(input, sequenceLength);
        vector<float> attentionOutput =
            attention.forward(firstNormOutput, sequenceLength);

        residualAfterAttention = input;
        for (int index = 0; index < (int)residualAfterAttention.size();
             ++index) {
            residualAfterAttention[index] += attentionOutput[index];
        }

        vector<float> secondNormOutput =
            secondNorm.forward(residualAfterAttention, sequenceLength);
        vector<float> feedForwardOutput =
            feedForward.forward(secondNormOutput, sequenceLength);

        vector<float> output = residualAfterAttention;
        for (int index = 0; index < (int)output.size(); ++index) {
            output[index] += feedForwardOutput[index];
        }
        return output;
    }

    vector<float> backward(const vector<float> &gradOutput) {
        vector<float> gradResidualAfterAttention = gradOutput;

        vector<float> gradSecondNormOutput =
            feedForward.backward(gradOutput);
        vector<float> gradSecondNormInput =
            secondNorm.backward(gradSecondNormOutput);
        for (int index = 0;
             index < (int)gradResidualAfterAttention.size(); ++index) {
            gradResidualAfterAttention[index] += gradSecondNormInput[index];
        }

        vector<float> gradAttentionInput =
            attention.backward(gradResidualAfterAttention);
        vector<float> gradFirstNormInput =
            firstNorm.backward(gradAttentionInput);

        vector<float> gradInput = gradResidualAfterAttention;
        for (int index = 0; index < (int)gradInput.size(); ++index) {
            gradInput[index] += gradFirstNormInput[index];
        }
        return gradInput;
    }

    void collectParameters(vector<Parameter *> &parameters) {
        firstNorm.collectParameters(parameters);
        attention.collectParameters(parameters);
        secondNorm.collectParameters(parameters);
        feedForward.collectParameters(parameters);
    }
};

struct LanguageModel {
    int vocabularySize;
    int contextLength;
    int embeddingSize;
    int headCount;
    int layerCount;
    int feedForwardSize;

    Embedding tokenEmbedding;
    Embedding positionEmbedding;
    vector<TransformerBlock> blocks;
    LayerNorm finalNorm;
    Linear languageModelHead;

    LanguageModel(int vocabularySize, int contextLength, int embeddingSize,
                  int headCount, int layerCount, int feedForwardSize,
                  mt19937 &rng)
        : vocabularySize(vocabularySize),
          contextLength(contextLength),
          embeddingSize(embeddingSize),
          headCount(headCount),
          layerCount(layerCount),
          feedForwardSize(feedForwardSize),
          tokenEmbedding(vocabularySize, embeddingSize, rng),
          positionEmbedding(contextLength, embeddingSize, rng),
          finalNorm(embeddingSize),
          languageModelHead(embeddingSize, vocabularySize, rng) {
        for (int layer = 0; layer < layerCount; ++layer) {
            blocks.emplace_back(embeddingSize, headCount, feedForwardSize, rng);
        }
    }

    vector<float> forward(const vector<int> &tokens) {
        int sequenceLength = (int)tokens.size();
        vector<float> tokenVectors = tokenEmbedding.forward(tokens);

        vector<int> positions(sequenceLength);
        for (int position = 0; position < sequenceLength; ++position) {
            positions[position] = position;
        }
        vector<float> positionVectors = positionEmbedding.forward(positions);

        vector<float> hidden(sequenceLength * embeddingSize, 0.0f);
        for (int index = 0; index < (int)hidden.size(); ++index) {
            hidden[index] = tokenVectors[index] + positionVectors[index];
        }

        for (int layer = 0; layer < layerCount; ++layer) {
            hidden = blocks[layer].forward(hidden, sequenceLength);
        }

        hidden = finalNorm.forward(hidden, sequenceLength);
        return languageModelHead.forward(hidden, sequenceLength);
    }

    void backward(const vector<float> &gradLogits) {
        vector<float> gradHidden = languageModelHead.backward(gradLogits);
        gradHidden = finalNorm.backward(gradHidden);
        for (int layer = layerCount - 1; layer >= 0; --layer) {
            gradHidden = blocks[layer].backward(gradHidden);
        }
        positionEmbedding.backward(gradHidden);
        tokenEmbedding.backward(gradHidden);
    }

    void collectParameters(vector<Parameter *> &parameters) {
        tokenEmbedding.collectParameters(parameters);
        positionEmbedding.collectParameters(parameters);
        for (TransformerBlock &block : blocks) {
            block.collectParameters(parameters);
        }
        finalNorm.collectParameters(parameters);
        languageModelHead.collectParameters(parameters);
    }
};
