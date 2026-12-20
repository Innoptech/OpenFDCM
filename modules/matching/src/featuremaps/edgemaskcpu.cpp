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

#include "openfdcm/matching/featuremaps/edgemaskcpu.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "edgemask_common.h"
#include "openfdcm/matching/featuremaps/dt3cpu.h"

namespace openfdcm::matching
{
    namespace
    {
        [[nodiscard]] bool hasEdgeSeed(const core::RawImage<std::uint8_t>& edgeMask) noexcept
        {
            return std::any_of(
                    edgeMask.data(), edgeMask.data() + edgeMask.size(),
                    [](std::uint8_t value) { return value != 0; });
        }

        [[nodiscard]] core::RawImage<float> distanceTransformMask(
                const core::RawImage<std::uint8_t>& edgeMask, float maxDistance)
        {
            if (edgeMask.rows() == 0 || edgeMask.cols() == 0)
                return {};
            if (!hasEdgeSeed(edgeMask))
                return core::RawImage<float>::Constant(
                        edgeMask.rows(), edgeMask.cols(), maxDistance);

            core::RawImage<float> image = core::RawImage<float>::Constant(
                    edgeMask.rows(), edgeMask.cols(), std::numeric_limits<float>::max());
            for (Eigen::Index x = 0; x < edgeMask.cols(); ++x)
                for (Eigen::Index y = 0; y < edgeMask.rows(); ++y)
                    if (edgeMask(y, x) != 0)
                        image(y, x) = 0.f;

            core::_distanceTransformColumnPassL2Binary(image);
            const bool square = image.rows() == image.cols();
            if (square)
                image.transposeInPlace();
            else
                image = image.transpose().eval();
            core::_distanceTransformColumnPassL2(image);

            core::RawImage<float> distanceMap;
            if (square)
            {
                image.transposeInPlace();
                for (Eigen::Index index = 0; index < image.size(); ++index)
                    image.data()[index] = std::sqrt(image.data()[index]);
                distanceMap = std::move(image);
            }
            else
            {
                distanceMap = image.transpose().sqrt();
            }
            for (Eigen::Index index = 0; index < distanceMap.size(); ++index)
                distanceMap.data()[index] = std::min(distanceMap.data()[index], maxDistance);
            return distanceMap;
        }

        [[nodiscard]] float sampleBilinear(
                const core::RawImage<float>& distanceMap,
                float x, float y, float maxDistance) noexcept
        {
            const auto width = distanceMap.cols();
            const auto height = distanceMap.rows();
            if (width == 0 || height == 0 || !std::isfinite(x) || !std::isfinite(y) ||
                x < 0.f || y < 0.f || x > static_cast<float>(width - 1) ||
                y > static_cast<float>(height - 1))
                return maxDistance;

            const auto x0 = static_cast<Eigen::Index>(std::floor(x));
            const auto y0 = static_cast<Eigen::Index>(std::floor(y));
            const float xWeight = x - static_cast<float>(x0);
            const float yWeight = y - static_cast<float>(y0);
            if (xWeight == 0.f && yWeight == 0.f)
                return distanceMap(y0, x0);

            const Eigen::Index x1 = std::min(x0 + 1, width - 1);
            const Eigen::Index y1 = std::min(y0 + 1, height - 1);
            const float top = (1.f - xWeight) * distanceMap(y0, x0) +
                              xWeight * distanceMap(y0, x1);
            const float bottom = (1.f - xWeight) * distanceMap(y1, x0) +
                                 xWeight * distanceMap(y1, x1);
            return (1.f - yWeight) * top + yWeight * bottom;
        }

        [[nodiscard]] float evaluateCandidate(
                const core::RawImage<float>& distanceMap,
                const detail::GpuEdgeMaskCandidate& candidate,
                const std::vector<detail::GpuEdgeMaskPoint>& points,
                float maxDistance) noexcept
        {
            if (candidate.pointCount == 0)
                return maxDistance;

            float score = 0.f;
            const float inversePointCount = 1.f / static_cast<float>(candidate.pointCount);
            for (int index = 0; index < candidate.pointCount; ++index)
            {
                const auto& point = points[static_cast<std::size_t>(candidate.firstPoint + index)];
                const float distance = sampleBilinear(
                        distanceMap, point.x + candidate.translationX,
                        point.y + candidate.translationY, maxDistance);
                score += distance * inversePointCount;
            }
            return score;
        }
    }

    EdgeMaskCpu buildCpuEdgeMaskFeaturemap(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters)
    {
        detail::validateEdgeMaskParameters(parameters);
        return EdgeMaskCpu{distanceTransformMask(edgeMask, parameters.maxDistance), parameters};
    }

    template<>
    std::array<float, 2> minmaxTranslation<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const core::LineArray& tmpl,
            core::Point2 const& align_vec)
    {
        return detail::minmaxTranslation(
                tmpl, align_vec, featuremap.getFeatureSize(), featuremap.getSceneTranslation());
    }

    template<>
    std::vector<std::vector<float>> evaluate<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        const auto input = detail::makeEdgeMaskEvaluationInput(
                templates, translations, featuremap.getParameters());
        std::vector<std::vector<float>> scores(templates.size());
        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
        {
            const std::size_t begin = input.candidateOffsets[templateIndex];
            const std::size_t end = input.candidateOffsets[templateIndex + 1];
            scores[templateIndex].reserve(end - begin);
            for (std::size_t candidate = begin; candidate < end; ++candidate)
                scores[templateIndex].push_back(evaluateCandidate(
                        featuremap.getDistanceMap(), input.candidates[candidate], input.points,
                        featuremap.getParameters().maxDistance));
        }
        return scores;
    }

    template<>
    std::vector<std::vector<float>> evaluateInteger<EdgeMaskCpu>(
            const EdgeMaskCpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return evaluate(featuremap, templates, translations);
    }
}
