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

#ifndef OPENFDCM_DT3GPU_KERNELS_H
#define OPENFDCM_DT3GPU_KERNELS_H

#include <cstddef>
#include <cstdint>

namespace openfdcm::matching::detail
{
    struct GpuPropagationStep
    {
        int source;
        int destination;
        float scaledAngle;
    };

    struct GpuLineIntegralParams
    {
        float rasterX;
        float rasterY;
    };

    struct GpuEvaluationLine
    {
        float x1;
        float y1;
        float x2;
        float y2;
        int orientation;
    };

    struct GpuEvaluationCandidate
    {
        int firstLine;
        int lineCount;
        float translationX;
        float translationY;
    };

    // The completed square-root EDT is returned in `data` in original image layout.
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
            int* columnFlags);

    // `steps` must point to device memory.
    void gpuPropagateOrientation(
            float* data,
            std::size_t imageSize,
            const GpuPropagationStep* steps,
            std::size_t stepCount);

    void gpuLineIntegral(
            float* data,
            float* transpose,
            int width,
            int height,
            int depth,
            const GpuLineIntegralParams* params);

    void gpuEvaluate(
            const float* featuremap,
            std::size_t imageSize,
            int height,
            const GpuEvaluationLine* lines,
            const GpuEvaluationCandidate* candidates,
            std::size_t candidateCount,
            float* scores);

    void gpuEvaluateBilinear(
            const float* featuremap,
            std::size_t imageSize,
            int width,
            int height,
            const GpuEvaluationLine* lines,
            const GpuEvaluationCandidate* candidates,
            std::size_t candidateCount,
            float* scores);
}

#endif // OPENFDCM_DT3GPU_KERNELS_H
