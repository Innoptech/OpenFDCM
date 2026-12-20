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

#include "edgemaskgpu_kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace openfdcm::matching::detail
{
    namespace
    {
        constexpr int blockSize = 256;

        void checkCuda(cudaError_t error, const char* operation)
        {
            if (error != cudaSuccess)
                throw std::runtime_error(
                        std::string{"CUDA edge mask: "} + operation + ": " + cudaGetErrorString(error));
        }

        unsigned int gridSize(std::size_t workItems)
        {
            return static_cast<unsigned int>((workItems + blockSize - 1) / blockSize);
        }

        __global__ void clampDistanceKernel(float* data, std::size_t count, float maxDistance)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count && data[index] > maxDistance)
                data[index] = maxDistance;
        }

        __device__ float sampleBilinear(
                const float* distanceMap, int width, int height,
                float x, float y, float maxDistance)
        {
            if (!isfinite(x) || !isfinite(y) || x < 0.f || y < 0.f ||
                x > static_cast<float>(width - 1) || y > static_cast<float>(height - 1))
                return maxDistance;

            const int x0 = __float2int_rd(x);
            const int y0 = __float2int_rd(y);
            const float xWeight = __fsub_rn(x, static_cast<float>(x0));
            const float yWeight = __fsub_rn(y, static_cast<float>(y0));
            if (xWeight == 0.f && yWeight == 0.f)
                return distanceMap[static_cast<std::size_t>(x0) * height + y0];

            const int x1 = min(x0 + 1, width - 1);
            const int y1 = min(y0 + 1, height - 1);
            const float top = __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, xWeight),
                              distanceMap[static_cast<std::size_t>(x0) * height + y0]),
                    __fmul_rn(xWeight, distanceMap[static_cast<std::size_t>(x1) * height + y0]));
            const float bottom = __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, xWeight),
                              distanceMap[static_cast<std::size_t>(x0) * height + y1]),
                    __fmul_rn(xWeight, distanceMap[static_cast<std::size_t>(x1) * height + y1]));
            return __fadd_rn(
                    __fmul_rn(__fsub_rn(1.f, yWeight), top),
                    __fmul_rn(yWeight, bottom));
        }

        __global__ void evaluateEdgeMaskKernel(
                const float* distanceMap, int width, int height, float maxDistance,
                const GpuEdgeMaskPoint* points, const GpuEdgeMaskCandidate* candidates,
                std::size_t candidateCount, float* scores)
        {
            const std::size_t candidateIndex =
                    static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (candidateIndex >= candidateCount)
                return;

            const GpuEdgeMaskCandidate candidate = candidates[candidateIndex];
            if (candidate.pointCount == 0)
            {
                scores[candidateIndex] = maxDistance;
                return;
            }

            float score = 0.f;
            const float inversePointCount = __fdiv_rn(1.f, static_cast<float>(candidate.pointCount));
            for (int index = 0; index < candidate.pointCount; ++index)
            {
                const GpuEdgeMaskPoint point = points[candidate.firstPoint + index];
                const float x = __fadd_rn(point.x, candidate.translationX);
                const float y = __fadd_rn(point.y, candidate.translationY);
                const float distance = sampleBilinear(distanceMap, width, height, x, y, maxDistance);
                score = __fadd_rn(score, __fmul_rn(distance, inversePointCount));
            }
            scores[candidateIndex] = score;
        }
    }

    void gpuClampEdgeMaskDistance(float* data, std::size_t count, float maxDistance)
    {
        if (count == 0)
            return;
        clampDistanceKernel<<<gridSize(count), blockSize>>>(data, count, maxDistance);
        checkCuda(cudaGetLastError(), "distance-clamp kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "distance-clamp synchronization");
    }

    void gpuEvaluateEdgeMask(
            const float* distanceMap, int width, int height, float maxDistance,
            const GpuEdgeMaskPoint* points, const GpuEdgeMaskCandidate* candidates,
            std::size_t candidateCount, float* scores)
    {
        if (candidateCount == 0)
            return;
        evaluateEdgeMaskKernel<<<gridSize(candidateCount), blockSize>>>(
                distanceMap, width, height, maxDistance, points, candidates, candidateCount, scores);
        checkCuda(cudaGetLastError(), "evaluation kernel launch");
        checkCuda(cudaStreamSynchronize(nullptr), "evaluation synchronization");
    }
}
