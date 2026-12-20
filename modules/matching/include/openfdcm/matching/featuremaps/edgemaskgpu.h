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

#ifndef OPENFDCM_FEATUREMAPS_EDGEMASKGPU_H
#define OPENFDCM_FEATUREMAPS_EDGEMASKGPU_H

#include <memory>

#include "openfdcm/matching/featuremaps/edgemaskcpu.h"

namespace openfdcm::matching
{
    /** Wall-clock timings for CUDA edge-mask construction, in milliseconds. */
    struct EdgeMaskGpuProfile
    {
        double hostPreprocess{};
        double hostToDevice{};
        double deviceAllocation{};
        double distanceTransformDevice{};
        double distanceTransform{};
        double download{};
        double total{};
    };

    /** A binary-edge distance map whose image remains in CUDA device memory. */
    class EdgeMaskGpu : public FeatureMapInstance
    {
        struct Impl;
        std::shared_ptr<const Impl> impl_;

        explicit EdgeMaskGpu(std::shared_ptr<const Impl> impl) noexcept : impl_{std::move(impl)} {}

        friend EdgeMaskGpu buildGpuEdgeMaskFeaturemapResident(
                const core::RawImage<std::uint8_t>& edgeMask,
                const EdgeMaskParameters& parameters,
                EdgeMaskGpuProfile* profile);

    public:
        EdgeMaskGpu() noexcept = default;

        [[nodiscard]] core::Size getFeatureSize() const noexcept;
        [[nodiscard]] core::Point2 getSceneTranslation() const noexcept;
        [[nodiscard]] EdgeMaskParameters getParameters() const noexcept;
        [[nodiscard]] std::size_t getDeviceMapSize() const noexcept;
        [[nodiscard]] bool prefersBatchedEvaluation() const noexcept { return true; }

        [[nodiscard]] std::vector<std::vector<float>> evaluate(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations) const;

        /** Edge-mask evaluation always uses sub-pixel sampling, including here. */
        [[nodiscard]] std::vector<std::vector<float>> evaluateInteger(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations) const;

        /** Explicitly download the distance image for inspection or serialization. */
        [[nodiscard]] EdgeMaskCpu download() const;
    };

    template<>
    inline core::Size getFeatureSize(const EdgeMaskGpu& featuremap) noexcept
    {
        return featuremap.getFeatureSize();
    }

    template<>
    [[nodiscard]] inline bool prefersBatchedEvaluation<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap) noexcept
    {
        return featuremap.prefersBatchedEvaluation();
    }

    template<>
    std::array<float, 2> minmaxTranslation<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const core::LineArray& tmpl,
            core::Point2 const& align_vec);

    template<>
    std::vector<std::vector<float>> evaluate<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    template<>
    std::vector<std::vector<float>> evaluateInteger<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    /** Build an exact L2 edge-mask distance transform and retain it on the GPU. */
    EdgeMaskGpu buildGpuEdgeMaskFeaturemapResident(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters = EdgeMaskParameters{},
            EdgeMaskGpuProfile* profile = nullptr);

    /** Build with CUDA and download the completed map into the CPU representation. */
    EdgeMaskCpu buildGpuEdgeMaskFeaturemap(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters = EdgeMaskParameters{},
            EdgeMaskGpuProfile* profile = nullptr);
}

#endif // OPENFDCM_FEATUREMAPS_EDGEMASKGPU_H
