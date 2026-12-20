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

#ifndef OPENFDCM_FEATUREMAPS_EDGEMASKCPU_H
#define OPENFDCM_FEATUREMAPS_EDGEMASKCPU_H

#include <cstddef>
#include <cstdint>
#include <utility>

#include "openfdcm/core/imgproc.h"
#include "openfdcm/matching/featuremap.h"

namespace openfdcm::matching
{
    /** Parameters shared by the CPU and CUDA edge-mask feature maps. */
    struct EdgeMaskParameters
    {
        // Distances are truncated to this value. It is also the score of an
        // empty template, an empty mask, and a sample outside the image.
        float maxDistance;
        // Maximum spacing, in pixels, between adjacent rendered template points.
        float sampleSpacing;
        // Position of mask pixel (0, 0) in the template/scene coordinate frame.
        core::Point2 imageOrigin;

        explicit EdgeMaskParameters(
                float _maxDistance = 50.f,
                float _sampleSpacing = 0.5f,
                core::Point2 _imageOrigin = core::Point2{0.f, 0.f})
                : maxDistance{_maxDistance}, sampleSpacing{_sampleSpacing},
                  imageOrigin{std::move(_imageOrigin)}
        {}
    };

    /**
     * @brief Euclidean distance transform of a binary depth-edge mask.
     *
     * The map has no orientation depth and no line-integral stage. Evaluation
     * densely renders each template LineArray and computes its mean truncated
     * chamfer distance. Curves should therefore be supplied as polylines.
     */
    class EdgeMaskCpu : public FeatureMapInstance
    {
        core::RawImage<float> distanceMap_{};
        EdgeMaskParameters parameters_{};

    public:
        EdgeMaskCpu() = default;
        explicit EdgeMaskCpu(
                core::RawImage<float> distanceMap,
                EdgeMaskParameters parameters = EdgeMaskParameters{})
                : distanceMap_{std::move(distanceMap)}, parameters_{std::move(parameters)}
        {}

        [[nodiscard]] const core::RawImage<float>& getDistanceMap() const noexcept { return distanceMap_; }
        [[nodiscard]] const EdgeMaskParameters& getParameters() const noexcept { return parameters_; }
        [[nodiscard]] core::Point2 getSceneTranslation() const noexcept { return -parameters_.imageOrigin; }
        [[nodiscard]] core::Size getFeatureSize() const noexcept;
        [[nodiscard]] bool prefersBatchedEvaluation() const noexcept { return false; }
    };

    inline core::Size EdgeMaskCpu::getFeatureSize() const noexcept
    {
        if (distanceMap_.rows() == 0 || distanceMap_.cols() == 0)
            return core::Size{0, 0};
        return core::Size{
                static_cast<std::size_t>(distanceMap_.cols()),
                static_cast<std::size_t>(distanceMap_.rows())};
    }

    template<>
    inline core::Size getFeatureSize(const EdgeMaskCpu& featuremap) noexcept
    {
        return featuremap.getFeatureSize();
    }

    template<>
    [[nodiscard]] inline bool prefersBatchedEvaluation<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap) noexcept
    {
        return featuremap.prefersBatchedEvaluation();
    }

    template<>
    std::array<float, 2> minmaxTranslation<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const core::LineArray& tmpl,
            core::Point2 const& align_vec);

    template<>
    std::vector<std::vector<float>> evaluate<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    /** Edge-mask evaluation always uses sub-pixel sampling, including here. */
    template<>
    std::vector<std::vector<float>> evaluateInteger<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    /**
     * @brief Build an exact L2 distance transform from a binary edge mask.
     *
     * Nonzero mask pixels are edge seeds. Rows correspond to y and columns to
     * x; pixel centers have integer coordinates. The input resolution is kept
     * exactly, without DT3's centering or padding.
     *
     * @throws std::invalid_argument if the parameters are not finite and positive.
     */
    EdgeMaskCpu buildCpuEdgeMaskFeaturemap(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters = EdgeMaskParameters{});
}

#endif // OPENFDCM_FEATUREMAPS_EDGEMASKCPU_H
