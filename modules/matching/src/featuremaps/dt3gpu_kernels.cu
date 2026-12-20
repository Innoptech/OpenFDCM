/*
MIT License

Copyright (c) 2024 Innoptech

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include "dt3gpu_kernels.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace openfdcm::matching::detail
{
    namespace
    {
        constexpr int blockSize = 256;
        constexpr int lowerEnvelopeBlockSize = 128;
        constexpr int lineIntegralBlockSize = 1024;
        constexpr int tileSize = 32;

        void checkCuda(cudaError_t error, const char* operation)
        {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string{"CUDA DT3: "} + operation + ": " + cudaGetErrorString(error));
        }

        unsigned int gridSize(std::size_t workItems, int threads = blockSize)
        {
            return static_cast<unsigned int>((workItems + threads - 1) / threads);
        }

        __global__ void fillKernel(float* data, std::size_t count)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count)
                data[index] = FLT_MAX;
        }

        __global__ void scatterSeedsKernel(
                float* data,
                const std::int64_t* seeds,
                std::size_t count,
                std::size_t imageSize,
                int width,
                int height,
                int* columnFlags)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= count)
                return;

            const std::int64_t seed = seeds[index];
            data[seed] = 0.f;
            const std::size_t withinImage = static_cast<std::size_t>(seed) % imageSize;
            const std::size_t orientation = static_cast<std::size_t>(seed) / imageSize;
            const std::size_t x = withinImage / height;
            atomicExch(columnFlags + orientation * width + x, 1);
        }

        __global__ void binaryColumnPassKernel(
                float* data, int width, int height, int depth, const int* columnFlags)
        {
            const std::size_t column = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (column >= static_cast<std::size_t>(width) * depth || columnFlags[column] == 0)
                return;

            float* imageColumn = data + column * height;
            int distance = height;
            for (int q = 0; q < height; ++q)
            {
                if (imageColumn[q] == 0.f)
                    distance = 0;
                else
                    ++distance;
                imageColumn[q] = static_cast<float>(distance * distance);
            }

            distance = height;
            for (int q = height - 1; q >= 0; --q)
            {
                if (imageColumn[q] == 0.f)
                    distance = 0;
                else
                    ++distance;
                const float candidate = static_cast<float>(distance * distance);
                if (candidate < imageColumn[q])
                    imageColumn[q] = candidate;
            }
        }

        __device__ bool usesTransposedLineIntegral(const GpuLineIntegralParams& raster)
        {
            return fabsf(raster.rasterX) != 1.f && fabsf(raster.rasterY) == 1.f;
        }

        // The EDT and propagation stay in the original column-major layout.
        // Materialize transposes only for orientations whose integral needs them.
        __global__ void transposeLineInputKernel(
                const float* input, float* output, int width, int height,
                const GpuLineIntegralParams* params)
        {
            if (!usesTransposedLineIntegral(params[blockIdx.z]))
                return;

            __shared__ float tile[tileSize][tileSize + 1];
            const std::size_t imageOffset = static_cast<std::size_t>(blockIdx.z) * width * height;
            const int inputX = blockIdx.x * tileSize + threadIdx.x; // original y
            const int inputY = blockIdx.y * tileSize + threadIdx.y; // original x
            if (inputX < height && inputY < width)
                tile[threadIdx.y][threadIdx.x] = input[imageOffset + static_cast<std::size_t>(inputY) * height + inputX];
            __syncthreads();

            const int outputX = blockIdx.y * tileSize + threadIdx.x; // original x
            const int outputY = blockIdx.x * tileSize + threadIdx.y; // original y
            if (outputX < width && outputY < height)
                output[imageOffset + static_cast<std::size_t>(outputY) * width + outputX] =
                        tile[threadIdx.x][threadIdx.y];
        }

        // Return orientations integrated in transposed storage to the original layout.
        __global__ void transposeLineResultsKernel(
                const float* input, float* output, int width, int height,
                const GpuLineIntegralParams* params)
        {
            if (!usesTransposedLineIntegral(params[blockIdx.z]))
                return;

            __shared__ float tile[tileSize][tileSize + 1];
            const std::size_t imageOffset = static_cast<std::size_t>(blockIdx.z) * width * height;
            const int inputX = blockIdx.x * tileSize + threadIdx.x;
            const int inputY = blockIdx.y * tileSize + threadIdx.y;
            if (inputX < width && inputY < height)
                tile[threadIdx.y][threadIdx.x] = input[imageOffset + static_cast<std::size_t>(inputY) * width + inputX];
            __syncthreads();

            const int outputX = blockIdx.y * tileSize + threadIdx.x;
            const int outputY = blockIdx.x * tileSize + threadIdx.y;
            if (outputX < height && outputY < width)
                output[imageOffset + static_cast<std::size_t>(outputY) * height + outputX] =
                        tile[threadIdx.x][threadIdx.y];
        }

        __global__ void lowerEnvelopePassKernel(
                float* data,
                int width,
                int height,
                int firstOrientation,
                int batchSize,
                int* envelopeIndices,
                float* envelopeBoundaries,
                const int* columnFlags)
        {
            const std::size_t localColumn = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (localColumn >= static_cast<std::size_t>(batchSize) * height)
                return;

            const int orientation = firstOrientation + static_cast<int>(localColumn / height);
            const int row = static_cast<int>(localColumn % height);
            // Keep the original (x, y) layout: adjacent threads handle adjacent
            // rows, so every q iteration reads/writes a coalesced segment.
            float* rowData = data + static_cast<std::size_t>(orientation) * width * height + row;
            const std::size_t columnCount = static_cast<std::size_t>(batchSize) * height;
            int* v = envelopeIndices + localColumn;
            float* z = envelopeBoundaries + localColumn;

            // Columns without seeds still contain only the maximum-value sentinel
            // after the vertical pass. They cannot improve a finite parabola, so
            // skip them during construction but retain every q during evaluation.
            const int* flags = columnFlags + static_cast<std::size_t>(orientation) * width;
            int first = 0;
            while (first < width && flags[first] == 0)
                ++first;
            if (first == width)
                return;

            int k = 0;
            v[0] = first;
            z[0] = -CUDART_INF_F;
            z[columnCount] = CUDART_INF_F;
            for (int q = first + 1; q < width; ++q)
            {
                if (flags[q] == 0)
                    continue;
                while (true)
                {
                    const int vk = v[static_cast<std::size_t>(k) * columnCount];
                    const float numerator = __fsub_rn(
                            __fsub_rn(
                                    __fadd_rn(rowData[static_cast<std::size_t>(q) * height], static_cast<float>(q * q)),
                                    rowData[static_cast<std::size_t>(vk) * height]),
                            static_cast<float>(vk * vk));
                    const float s = __fdiv_rn(numerator, static_cast<float>(2 * q - 2 * vk));
                    if (s > z[static_cast<std::size_t>(k) * columnCount])
                    {
                        ++k;
                        v[static_cast<std::size_t>(k) * columnCount] = q;
                        z[static_cast<std::size_t>(k) * columnCount] = s;
                        z[static_cast<std::size_t>(k + 1) * columnCount] = CUDART_INF_F;
                        break;
                    }
                    --k;
                }
            }

            k = 0;
            for (int q = 0; q < width; ++q)
            {
                while (z[static_cast<std::size_t>(k + 1) * columnCount] < static_cast<float>(q))
                    ++k;
                const int vk = v[static_cast<std::size_t>(k) * columnCount];
                const int delta = q - vk;
                rowData[static_cast<std::size_t>(q) * height] = __fadd_rn(rowData[static_cast<std::size_t>(vk) * height], static_cast<float>(delta * delta));
            }
        }

        __global__ void sqrtKernel(float* data, std::size_t count)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count)
                data[index] = __fsqrt_rn(data[index]);
        }

        __global__ void orientationPropagateKernel(
                float* data,
                std::size_t imageSize,
                const GpuPropagationStep* steps,
                std::size_t stepCount)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= imageSize)
                return;

            int previousDestination = -1;
            float sourceValue = 0.f;
            for (std::size_t i = 0; i < stepCount; ++i)
            {
                const GpuPropagationStep step = steps[i];
                if (step.source != previousDestination)
                    sourceValue = data[static_cast<std::size_t>(step.source) * imageSize + index];
                float* destination = data + static_cast<std::size_t>(step.destination) * imageSize + index;
                const float destinationValue = *destination;
                const float candidate = __fadd_rn(sourceValue, step.scaledAngle);
                if (candidate < destinationValue)
                {
                    *destination = candidate;
                    sourceValue = candidate;
                }
                else
                {
                    sourceValue = destinationValue;
                }
                previousDestination = step.destination;
            }
        }

        __global__ void lineIntegralKernel(
                float* data,
                float* transpose,
                int width,
                int height,
                const GpuLineIntegralParams* params)
        {
            const int orientation = blockIdx.x;
            const GpuLineIntegralParams originalRaster = params[orientation];
            const bool direct = fabsf(originalRaster.rasterX) == 1.f;
            if (!direct && !usesTransposedLineIntegral(originalRaster))
                return;

            const GpuLineIntegralParams raster = direct
                    ? originalRaster
                    : GpuLineIntegralParams{originalRaster.rasterY, originalRaster.rasterX};
            const int imageWidth = direct ? width : height;
            const int imageHeight = direct ? height : width;
            float* image = (direct ? data : transpose) +
                    static_cast<std::size_t>(orientation) * width * height;

            const int startX = raster.rasterX < 0.f ? imageWidth - 1 : 0;
            const int stepX = static_cast<int>(raster.rasterX);
            int previousX = startX;
            for (int i = 1; i < imageWidth; ++i)
            {
                const int currentX = startX + i * stepX;
                const int deltaY = static_cast<int>(roundf(i * raster.rasterY)) -
                        static_cast<int>(roundf((i - 1) * raster.rasterY));
                const int y1 = deltaY > 0 ? deltaY : 0;
                const int y2 = deltaY < 0 ? -deltaY : 0;
                const int length = imageHeight - (deltaY < 0 ? -deltaY : deltaY);
                for (int y = threadIdx.x; y < length; y += blockDim.x)
                {
                    const int destination = currentX * imageHeight + y1 + y;
                    const int source = previousX * imageHeight + y2 + y;
                    image[destination] = __fadd_rn(image[destination], image[source]);
                }
                previousX = currentX;
                __syncthreads();
            }
        }

        __global__ void evaluateKernel(
                const float* featuremap,
                std::size_t imageSize,
                int height,
                const GpuEvaluationLine* lines,
                const GpuEvaluationCandidate* candidates,
                std::size_t candidateCount,
                float* scores)
        {
            const std::size_t candidateIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (candidateIndex >= candidateCount)
                return;

            const GpuEvaluationCandidate candidate = candidates[candidateIndex];
            float score = 0.f;
            for (int i = 0; i < candidate.lineCount; ++i)
            {
                const GpuEvaluationLine line = lines[candidate.firstLine + i];
                const int x1 = __float2int_rz(__fadd_rn(line.x1, candidate.translationX));
                const int y1 = __float2int_rz(__fadd_rn(line.y1, candidate.translationY));
                const int x2 = __float2int_rz(__fadd_rn(line.x2, candidate.translationX));
                const int y2 = __float2int_rz(__fadd_rn(line.y2, candidate.translationY));
                // The integer kernel only receives the (square) image height.
                if (x1 < 0 || y1 < 0 || x2 < 0 || y2 < 0
                    || x1 >= height || y1 >= height || x2 >= height || y2 >= height) {
                    scores[candidateIndex] = FLT_MAX;
                    return;
                }
                const std::size_t orientationOffset = static_cast<std::size_t>(line.orientation) * imageSize;
                const float lookup1 = featuremap[orientationOffset +
                        static_cast<std::size_t>(x1) * height + y1];
                const float lookup2 = featuremap[orientationOffset +
                        static_cast<std::size_t>(x2) * height + y2];
                score = __fadd_rn(score, fabsf(__fsub_rn(lookup1, lookup2)));
            }
            scores[candidateIndex] = score;
        }

        __device__ float sampleBilinear(
                const float* feature,
                const int width,
                const int height,
                const float x,
                const float y)
        {
            const int x0 = __float2int_rd(x);
            const int y0 = __float2int_rd(y);
            const float xWeight = __fsub_rn(x, static_cast<float>(x0));
            const float yWeight = __fsub_rn(y, static_cast<float>(y0));
            if (xWeight == 0.f && yWeight == 0.f)
                return feature[static_cast<std::size_t>(x0) * height + y0];

            const int x1 = min(x0 + 1, width - 1);
            const int y1 = min(y0 + 1, height - 1);
            const float top = __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, xWeight), feature[static_cast<std::size_t>(x0) * height + y0]),
                    __fmul_rn(xWeight, feature[static_cast<std::size_t>(x1) * height + y0]));
            const float bottom = __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, xWeight), feature[static_cast<std::size_t>(x0) * height + y1]),
                    __fmul_rn(xWeight, feature[static_cast<std::size_t>(x1) * height + y1]));
            return __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, yWeight), top),
                    __fmul_rn(yWeight, bottom));
        }

        __global__ void evaluateBilinearKernel(
                const float* featuremap,
                std::size_t imageSize,
                int width,
                int height,
                const GpuEvaluationLine* lines,
                const GpuEvaluationCandidate* candidates,
                std::size_t candidateCount,
                float* scores)
        {
            const std::size_t candidateIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (candidateIndex >= candidateCount)
                return;

            const GpuEvaluationCandidate candidate = candidates[candidateIndex];
            float score = 0.f;
            for (int i = 0; i < candidate.lineCount; ++i)
            {
                const GpuEvaluationLine line = lines[candidate.firstLine + i];
                const float x1 = __fadd_rn(line.x1, candidate.translationX);
                const float y1 = __fadd_rn(line.y1, candidate.translationY);
                const float x2 = __fadd_rn(line.x2, candidate.translationX);
                const float y2 = __fadd_rn(line.y2, candidate.translationY);
                if (x1 < 0.f || y1 < 0.f || x2 < 0.f || y2 < 0.f
                    || x1 >= static_cast<float>(width) || y1 >= static_cast<float>(height)
                    || x2 >= static_cast<float>(width) || y2 >= static_cast<float>(height)) {
                    scores[candidateIndex] = FLT_MAX;
                    return;
                }
                const float* feature = featuremap + static_cast<std::size_t>(line.orientation) * imageSize;
                const float lookup1 = sampleBilinear(feature, width, height, x1, y1);
                const float lookup2 = sampleBilinear(feature, width, height, x2, y2);
                score = __fadd_rn(score, fabsf(__fsub_rn(lookup1, lookup2)));
            }
            scores[candidateIndex] = score;
        }
    }

    void gpuDistanceTransform(
            float* data,
            const std::int64_t* seeds,
            std::size_t seedCount,
            int width,
            int height,
            int depth,
            int orientationBatch,
            int* envelopeIndices,
            float* envelopeBoundaries,
            int* columnFlags)
    {
        const std::size_t imageSize = static_cast<std::size_t>(width) * height;
        const std::size_t valueCount = imageSize * depth;
        fillKernel<<<gridSize(valueCount), blockSize>>>(data, valueCount);
        checkCuda(cudaMemsetAsync(columnFlags, 0, static_cast<std::size_t>(width) * depth * sizeof(int)),
                  "column-flag initialization");
        if (seedCount != 0)
            scatterSeedsKernel<<<gridSize(seedCount), blockSize>>>(
                    data, seeds, seedCount, imageSize, width, height, columnFlags);
        binaryColumnPassKernel<<<gridSize(static_cast<std::size_t>(width) * depth), blockSize>>>(
                data, width, height, depth, columnFlags);

        for (int first = 0; first < depth; first += orientationBatch)
        {
            const int batch = first + orientationBatch <= depth ? orientationBatch : depth - first;
            const std::size_t workItems = static_cast<std::size_t>(batch) * height;
            lowerEnvelopePassKernel<<<gridSize(workItems, lowerEnvelopeBlockSize), lowerEnvelopeBlockSize>>>(
                    data, width, height, first, batch, envelopeIndices, envelopeBoundaries, columnFlags);
        }
        // Keep the square-root EDT in the original layout for orientation propagation.
        sqrtKernel<<<gridSize(valueCount), blockSize>>>(data, valueCount);
        checkCuda(cudaGetLastError(), "distance-transform kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "distance-transform synchronization");
    }

    void gpuPropagateOrientation(
            float* data,
            std::size_t imageSize,
            const GpuPropagationStep* steps,
            std::size_t stepCount)
    {
        if (stepCount == 0)
            return;
        orientationPropagateKernel<<<gridSize(imageSize), blockSize>>>(data, imageSize, steps, stepCount);
        checkCuda(cudaGetLastError(), "orientation-propagation kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "orientation-propagation synchronization");
    }

    void gpuLineIntegral(
            float* data,
            float* transpose,
            int width,
            int height,
            int depth,
            const GpuLineIntegralParams* params)
    {
        const dim3 block(tileSize, tileSize);
        const dim3 transposeInputGrid(
                (height + tileSize - 1) / tileSize,
                (width + tileSize - 1) / tileSize,
                depth);
        const dim3 transposeResultGrid(
                (width + tileSize - 1) / tileSize,
                (height + tileSize - 1) / tileSize,
                depth);
        transposeLineInputKernel<<<transposeInputGrid, block>>>(data, transpose, width, height, params);
        lineIntegralKernel<<<depth, lineIntegralBlockSize>>>(data, transpose, width, height, params);
        transposeLineResultsKernel<<<transposeResultGrid, block>>>(transpose, data, width, height, params);
        checkCuda(cudaGetLastError(), "line-integral kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "line-integral synchronization");
    }

    void gpuEvaluate(
            const float* featuremap,
            std::size_t imageSize,
            int height,
            const GpuEvaluationLine* lines,
            const GpuEvaluationCandidate* candidates,
            std::size_t candidateCount,
            float* scores)
    {
        if (candidateCount == 0)
            return;
        evaluateKernel<<<gridSize(candidateCount), blockSize>>>(
                featuremap, imageSize, height, lines, candidates, candidateCount, scores);
        checkCuda(cudaGetLastError(), "evaluation kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "evaluation synchronization");
    }

    void gpuEvaluateBilinear(
            const float* featuremap,
            std::size_t imageSize,
            int width,
            int height,
            const GpuEvaluationLine* lines,
            const GpuEvaluationCandidate* candidates,
            std::size_t candidateCount,
            float* scores)
    {
        if (candidateCount == 0)
            return;
        evaluateBilinearKernel<<<gridSize(candidateCount), blockSize>>>(
                featuremap, imageSize, width, height, lines, candidates, candidateCount, scores);
        checkCuda(cudaGetLastError(), "bilinear evaluation kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "bilinear evaluation synchronization");
    }
}
