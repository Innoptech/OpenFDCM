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

#ifndef OPENFDCM_EDGEMASK_COMMON_H
#define OPENFDCM_EDGEMASK_COMMON_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "edgemaskgpu_kernels.h"
#include "openfdcm/matching/featuremaps/edgemaskcpu.h"

namespace openfdcm::matching::detail
{
    struct EdgeMaskEvaluationInput
    {
        std::vector<GpuEdgeMaskPoint> points;
        std::vector<GpuEdgeMaskCandidate> candidates;
        std::vector<std::size_t> candidateOffsets;
    };

    inline void validateEdgeMaskParameters(const EdgeMaskParameters& parameters)
    {
        if (!std::isfinite(parameters.maxDistance) || parameters.maxDistance <= 0.f)
            throw std::invalid_argument("Edge mask: maxDistance must be finite and greater than zero");
        if (!std::isfinite(parameters.sampleSpacing) || parameters.sampleSpacing <= 0.f)
            throw std::invalid_argument("Edge mask: sampleSpacing must be finite and greater than zero");
        if (!parameters.imageOrigin.allFinite())
            throw std::invalid_argument("Edge mask: imageOrigin must be finite");
    }

    inline void appendTemplatePoint(
            std::vector<GpuEdgeMaskPoint>& points, const core::Point2& point)
    {
        if (!points.empty() && points.back().x == point.x() && points.back().y == point.y())
            return;
        if (points.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Edge mask: too many rendered template points");
        points.push_back({point.x(), point.y()});
    }

    inline void appendTemplateSegment(
            std::vector<GpuEdgeMaskPoint>& points, const core::Line& line, float sampleSpacing)
    {
        const core::Point2 first = core::p1(line);
        const core::Point2 last = core::p2(line);
        if (!first.allFinite() || !last.allFinite())
            throw std::invalid_argument("Edge mask: template coordinates must be finite");

        const core::Point2 delta = last - first;
        const double length = static_cast<double>(delta.norm());
        const double requiredIntervals = length == 0.0
                ? 0.0
                : std::max(1.0, std::ceil(length / static_cast<double>(sampleSpacing)));
        if (requiredIntervals > static_cast<double>(std::numeric_limits<int>::max() - 1))
            throw std::runtime_error("Edge mask: template segment requires too many samples");
        const int intervals = static_cast<int>(requiredIntervals);

        for (int step = 0; step <= intervals; ++step)
        {
            if (step == intervals)
            {
                appendTemplatePoint(points, last);
                continue;
            }
            const float weight = static_cast<float>(step) / static_cast<float>(intervals);
            appendTemplatePoint(points, first + weight * delta);
        }
    }

    inline EdgeMaskEvaluationInput makeEdgeMaskEvaluationInput(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations,
            const EdgeMaskParameters& parameters)
    {
        validateEdgeMaskParameters(parameters);
        if (templates.size() != translations.size())
            throw std::invalid_argument("Edge mask: templates and translations must have the same size");

        EdgeMaskEvaluationInput input;
        input.candidateOffsets.reserve(templates.size() + 1);
        input.candidateOffsets.push_back(0);
        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
        {
            const auto& templateTranslations = translations[templateIndex];
            if (templateTranslations.empty())
            {
                input.candidateOffsets.push_back(input.candidates.size());
                continue;
            }

            const int firstPoint = static_cast<int>(input.points.size());
            for (const core::Line& line : templates[templateIndex].colwise())
                appendTemplateSegment(input.points, line, parameters.sampleSpacing);
            const int pointCount = static_cast<int>(input.points.size()) - firstPoint;

            for (const core::Point2& translation : templateTranslations)
            {
                if (!translation.allFinite())
                    throw std::invalid_argument("Edge mask: translations must be finite");
                const core::Point2 combined = translation - parameters.imageOrigin;
                input.candidates.push_back({
                        firstPoint, pointCount, combined.x(), combined.y()});
            }
            input.candidateOffsets.push_back(input.candidates.size());
        }
        return input;
    }
}

#endif // OPENFDCM_EDGEMASK_COMMON_H
