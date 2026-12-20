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

#ifndef OPENFDCM_FEATUREMAPS_DT3GPU_H
#define OPENFDCM_FEATUREMAPS_DT3GPU_H

#include "openfdcm/matching/featuremaps/dt3cpu.h"

namespace openfdcm::matching
{
    /** Wall-clock timings for the CUDA feature-map stages, in milliseconds. */
    struct Dt3GpuProfile
    {
        double distanceTransform{};
        double orientationPropagation{};
        double lineIntegral{};
        double download{};
        double total{};
    };

    /**
     * @brief Build an L2 DT3 feature map using CUDA for its numerical stages.
     *
     * Line classification and rasterization use the same CPU implementation as
     * buildCpuFeaturemap. Distance transforms, orientation propagation, and line
     * integrals run on the GPU. The result is downloaded into the existing CPU
     * feature-map type, so evaluation and matching require no API changes.
     *
     * @param scene The scene lines.
     * @param params The DT3 feature-map parameters.
     * @param pool_ptr A thread pool used to pre-touch output pages before download.
     * @param profile Optional stage timings. Pass nullptr to disable profiling.
     * @return The completed DT3 feature map.
     * @throws std::runtime_error on a CUDA failure or unsupported image size.
     */
    Dt3Cpu buildGpuFeaturemap(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            const std::shared_ptr<BS::thread_pool>& pool_ptr = std::make_shared<BS::thread_pool>(),
            Dt3GpuProfile* profile = nullptr);
}

#endif // OPENFDCM_FEATUREMAPS_DT3GPU_H
