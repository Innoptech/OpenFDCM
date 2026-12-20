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

#ifndef OPENFDCM_OPTIMIZESTRATEGIES_LINESEARCH_H
#define OPENFDCM_OPTIMIZESTRATEGIES_LINESEARCH_H

#include "openfdcm/matching/optimizestrategy.h"
#include "BS_thread_pool.hpp"

namespace openfdcm::matching::detail
{
    enum class LineSearchKind
    {
        Default,
        Batch,
        Indulgent
    };

    struct LineSearchOptions
    {
        LineSearchKind kind{LineSearchKind::Default};
        std::size_t batchSize{1};
        std::uint32_t allowedPassthroughs{};
    };

    struct LineSearchState
    {
        core::Point2 scaledAlignment{0.f, 0.f};
        long minMultiplier{};
        long maxMultiplier{};
        long nextMultiplier{};
        std::uint32_t passthroughs{};
        float initialScore{};
        bool valid{};
        std::vector<core::Point2> translations;
        std::vector<float> scores;
        std::vector<core::Point2> candidateTranslations;
    };

    /// Reusable host storage owned by an optimize strategy. All members have
    /// value semantics, so copying a strategy gives it an independent workspace.
    struct LineSearchWorkspace
    {
        std::vector<LineSearchState> states;
        std::vector<std::size_t> validIndices;
        std::vector<std::size_t> activeIndices;
        std::vector<std::size_t> nextActiveIndices;
        std::vector<core::LineArray> batchTemplates;
        std::vector<std::vector<core::Point2>> batchTranslations;
    };

    struct LineSearchAccess
    {
        template<typename Strategy>
        [[nodiscard]] static LineSearchWorkspace& workspace(const Strategy& strategy) noexcept
        {
            return strategy.workspace_;
        }
    };

    std::vector<std::optional<OptimalTranslation>> optimizeLineSearch(
            const LineSearchOptions& options,
            const std::weak_ptr<BS::thread_pool>& threadPool,
            const std::vector<core::LineArray>& templates,
            const std::vector<core::Point2>& alignments,
            const FeatureMap& featuremap,
            LineSearchWorkspace& workspace);
}

#endif // OPENFDCM_OPTIMIZESTRATEGIES_LINESEARCH_H
