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

#ifndef OPENFDCM_DEFAULTMATCH_H
#define OPENFDCM_DEFAULTMATCH_H
#include "openfdcm/matching/matchstrategy.h"

namespace openfdcm::matching
{
    namespace detail
    {
        struct ProvisionalHypothesis
        {
            std::size_t seedIndex;
            float scale{1.f};
            core::Point2 scaleCenter{0.f, 0.f};
        };

        struct ConsensusCandidate
        {
            core::Mat23 transform{};
            core::Point2 optimizationTranslation{};
            std::size_t provisionalIndex{};
            std::size_t seedIndex{};
            float score{};
        };

        struct PoseRefinementWorkspace
        {
            std::vector<core::LineArray> candidateTemplates;
            std::vector<std::vector<core::Point2>> candidateTranslations;
            std::vector<core::Mat23> candidateTransforms;
            std::vector<std::size_t> candidateOwners;
            std::vector<std::size_t> selectedIndices;
            std::vector<core::LineArray> currentTemplates;
            std::vector<core::Mat23> currentTransforms;
            std::vector<float> currentScores;
            std::vector<float> currentScales;
            std::vector<core::Point2> currentScaleCenters;
        };

        /// Rescore all matches bilinearly, then refine the best four poses.
        void refineMatchPoses(
                const FeatureMap& featuremap,
                const std::vector<core::LineArray>& templates,
                std::vector<Match>& matches,
                PoseRefinementWorkspace& workspace);

        /// Reusable host storage owned by a match strategy. Copying the strategy
        /// copies this storage, preserving value semantics and thread independence.
        struct ConsensusWorkspace
        {
            std::vector<SearchCombination> seedCombinations;
            std::vector<core::LineArray> alignedTemplates;
            std::vector<core::Point2> alignments;
            std::vector<core::Mat23> transforms;
            std::vector<ProvisionalHypothesis> provisional;
            std::vector<std::vector<core::Point2>> zeroTranslations;
            std::vector<std::size_t> templateOffsets;
            std::vector<std::size_t> rankedIndices;
            std::vector<std::size_t> selectedIndices;
            std::vector<std::size_t> selectedOffsets;
            std::vector<core::LineArray> selectedTemplates;
            std::vector<core::Point2> selectedAlignments;
            std::vector<ConsensusCandidate> candidates;
            std::vector<ConsensusCandidate> finalists;
            std::vector<std::size_t> finalistOffsets;
            std::vector<core::LineArray> consensusLines;
            std::vector<std::vector<core::Point2>> consensusTranslations;
            std::vector<std::size_t> consensusLineOffsets;
            std::vector<ConsensusCandidate> distinctCandidates;
            PoseRefinementWorkspace refinement;
        };

        struct DefaultMatchAccess;
    }

    /// DT3-guided consensus matching. Provisional line-pair seeds are shortlisted
    /// by their batched score, optimized, and returned only when at least two
    /// template lines support the same optimized pose. Single-view concentric
    /// searches add a line-length-derived scale pass after the rigid pass.
    class DefaultMatch : public MatchStrategyInstance
    {
    public:
        DefaultMatch() = default;

    private:
        mutable detail::ConsensusWorkspace workspace_{};

        friend struct detail::DefaultMatchAccess;
    };


} // namespace openfdcm::matching
#endif //OPENFDCM_DEFAULTMATCH_H
