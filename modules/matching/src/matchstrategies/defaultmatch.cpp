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

#include "openfdcm/matching/matchstrategies/defaultmatch.h"
#include "openfdcm/core/drawing.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>

using namespace openfdcm::core;

namespace openfdcm::matching
{
    namespace detail
    {
        struct DefaultMatchAccess
        {
            [[nodiscard]] static ConsensusWorkspace& workspace(DefaultMatch const& matcher) noexcept
            {
                return matcher.workspace_;
            }
        };
    }

    namespace
    {
        constexpr std::size_t provisionalShortlistSize = 16;
        constexpr std::size_t consensusFinalistCount = 4;
        constexpr std::size_t maximumHypothesesPerTemplate = 4;
        // A line supports a pose when its endpoint DT3 residuals differ by less
        // than this value. Two template lines must support the same pose.
        constexpr float consensusLineScoreThreshold = 20.f;
        constexpr float maximumConsensusAngle = 7.5f * static_cast<float>(M_PI) / 180.f;

        [[nodiscard]] float templateScale(LineArray const& tmpl) noexcept
        {
            const Eigen::Matrix<float, 2, -1> centers = getCenter(tmpl);
            return centers.cols() > 0
                    ? (centers.rowwise().maxCoeff() - centers.rowwise().minCoeff()).norm()
                    : 0.f;
        }

        [[nodiscard]] Point2 templateCenter(LineArray const& tmpl) noexcept
        {
            if (tmpl.cols() == 0)
                return {0.f, 0.f};
            const auto points = tmpl.reshaped(2, tmpl.cols() * 2);
            return (points.rowwise().minCoeff() + points.rowwise().maxCoeff()) / 2.f;
        }

        [[nodiscard]] Mat23 scaleAlignment(
                Line const& templateLine, Line const& sceneLine,
                Mat23 const& rigidTransform, float scale) noexcept
        {
            Mat23 result{};
            result.block<2, 2>(0, 0) = scale * rigidTransform.block<2, 2>(0, 0);
            result.block<2, 1>(0, 2) = getCenter(sceneLine)
                    - result.block<2, 2>(0, 0) * getCenter(templateLine);
            return result;
        }

        // Line pairs are only provisional seeds. A seed becomes a match only
        // after optimization and independent support from multiple DT3 lines.
        void generateProvisionalHypotheses(
                SearchStrategy const& searcher,
                FeatureMap const& featuremap,
                std::vector<LineArray> const& templates,
                LineArray const& scene,
                const bool useScaleHypotheses,
                detail::ConsensusWorkspace& workspace)
        {
            workspace.alignedTemplates.clear();
            workspace.alignments.clear();
            workspace.transforms.clear();
            workspace.provisional.clear();
            workspace.zeroTranslations.clear();
            workspace.templateOffsets.clear();
            workspace.templateOffsets.push_back(0);

            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            {
                const auto& tmpl = templates[templateIndex];
                const Point2 scaleCenter = useScaleHypotheses ? templateCenter(tmpl) : Point2{0.f, 0.f};
                workspace.seedCombinations = establishSearchStrategy(searcher, tmpl, scene);
                std::size_t seedIndex = 0;
                for (SearchCombination const& combination : workspace.seedCombinations)
                {
                    const Line templateLine = getLine(
                            tmpl, static_cast<long>(combination.getTmplLineIdx()));
                    const Line sceneLine = getLine(
                            scene, static_cast<long>(combination.getSceneLineIdx()));
                    if (getLength(templateLine)(0) == 0.f || getLength(sceneLine)(0) == 0.f)
                        continue;
                    const float scale = useScaleHypotheses ? combination.getScale() : 1.f;
                    if (useScaleHypotheses && scale == 1.f)
                        continue;

                    for (Mat23 const& rigidTransform : align(templateLine, sceneLine))
                    {
                        const Mat23 imageTransform = scale == 1.f ? rigidTransform : scaleAlignment(
                                templateLine, sceneLine, rigidTransform, scale);
                        const Point2 alignment = normalize(sceneLine);
                        const LineArray alignedTemplate = core::transform(tmpl, imageTransform);
                        const auto [minimumTranslation, maximumTranslation] = minmaxTranslation(
                                featuremap, alignedTemplate, rasterizeVector(alignment));
                        if (!std::isfinite(minimumTranslation) || !std::isfinite(maximumTranslation))
                            continue;

                        workspace.transforms.push_back(imageTransform);
                        workspace.alignedTemplates.push_back(alignedTemplate);
                        workspace.alignments.push_back(alignment);
                        workspace.zeroTranslations.push_back({Point2{0.f, 0.f}});
                        workspace.provisional.push_back({seedIndex++, scale, scaleCenter});
                    }
                }
                workspace.templateOffsets.push_back(workspace.provisional.size());
            }
        }

        void shortlistProvisionalHypotheses(
                std::vector<std::vector<float>> const& initialScores,
                std::vector<LineArray> const& templates,
                detail::ConsensusWorkspace& workspace)
        {
            workspace.selectedIndices.clear();
            workspace.selectedTemplates.clear();
            workspace.selectedAlignments.clear();
            workspace.selectedOffsets.clear();
            workspace.selectedOffsets.push_back(0);

            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            {
                const std::size_t begin = workspace.templateOffsets[templateIndex];
                const std::size_t end = workspace.templateOffsets[templateIndex + 1];
                workspace.rankedIndices.resize(end - begin);
                std::iota(workspace.rankedIndices.begin(), workspace.rankedIndices.end(), begin);
                std::stable_sort(
                        workspace.rankedIndices.begin(), workspace.rankedIndices.end(),
                        [&](std::size_t lhs, std::size_t rhs) {
                            const float leftScore = initialScores[lhs][0];
                            const float rightScore = initialScores[rhs][0];
                            if (leftScore != rightScore)
                                return leftScore < rightScore;
                            return workspace.provisional[lhs].seedIndex <
                                   workspace.provisional[rhs].seedIndex;
                        });

                const std::size_t count = std::min(
                        provisionalShortlistSize, workspace.rankedIndices.size());
                for (std::size_t rank = 0; rank < count; ++rank)
                {
                    const std::size_t index = workspace.rankedIndices[rank];
                    workspace.selectedIndices.push_back(index);
                    workspace.selectedTemplates.push_back(workspace.alignedTemplates[index]);
                    workspace.selectedAlignments.push_back(workspace.alignments[index]);
                }
                workspace.selectedOffsets.push_back(workspace.selectedIndices.size());
            }
        }

        [[nodiscard]] bool similarPose(
                Mat23 const& lhs,
                Mat23 const& rhs,
                float translationTolerance) noexcept
        {
            const float lhsAngle = std::atan2(lhs(1, 0), lhs(0, 0));
            const float rhsAngle = std::atan2(rhs(1, 0), rhs(0, 0));
            const float angleDifference = std::abs(constrainAngle(lhsAngle - rhsAngle));
            const Point2 translationDifference =
                    lhs.block<2, 1>(0, 2) - rhs.block<2, 1>(0, 2);
            return angleDifference <= maximumConsensusAngle &&
                   translationDifference.norm() <= translationTolerance;
        }

        void buildFinalists(
                std::vector<std::optional<OptimalTranslation>> const& optimized,
                std::vector<LineArray> const& templates,
                detail::ConsensusWorkspace& workspace)
        {
            workspace.finalists.clear();
            workspace.finalistOffsets.clear();
            workspace.finalistOffsets.push_back(0);
            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            {
                workspace.candidates.clear();
                const std::size_t begin = workspace.selectedOffsets[templateIndex];
                const std::size_t end = workspace.selectedOffsets[templateIndex + 1];
                for (std::size_t selected = begin; selected < end; ++selected)
                {
                    if (!optimized[selected])
                        continue;

                    const std::size_t index = workspace.selectedIndices[selected];
                    workspace.candidates.push_back({
                            combine(optimized[selected]->translation, workspace.transforms[index]),
                            optimized[selected]->translation,
                            index,
                            workspace.provisional[index].seedIndex,
                            optimized[selected]->score});
                }

                std::stable_sort(
                        workspace.candidates.begin(), workspace.candidates.end(),
                        [](detail::ConsensusCandidate const& lhs,
                           detail::ConsensusCandidate const& rhs) {
                            if (lhs.score != rhs.score)
                                return lhs.score < rhs.score;
                            return lhs.seedIndex < rhs.seedIndex;
                        });
                const std::size_t count = std::min(consensusFinalistCount, workspace.candidates.size());
                workspace.finalists.insert(
                        workspace.finalists.end(), workspace.candidates.begin(),
                        workspace.candidates.begin() + count);
                workspace.finalistOffsets.push_back(workspace.finalists.size());
            }
        }

        // Evaluate each finalist's lines independently at its optimized pose.
        // This measures consensus without assuming that segment midpoints agree.
        void buildConsensusLines(detail::ConsensusWorkspace& workspace)
        {
            workspace.consensusLines.clear();
            workspace.consensusTranslations.clear();
            workspace.consensusLineOffsets.clear();
            workspace.consensusLineOffsets.push_back(0);
            for (const auto& finalist : workspace.finalists)
            {
                const LineArray finalTemplate = translate(
                        workspace.alignedTemplates[finalist.provisionalIndex],
                        finalist.optimizationTranslation);
                for (long lineIndex = 0; lineIndex < finalTemplate.cols(); ++lineIndex)
                {
                    workspace.consensusLines.push_back(LineArray{getLine(finalTemplate, lineIndex)});
                    workspace.consensusTranslations.push_back({Point2{0.f, 0.f}});
                }
                workspace.consensusLineOffsets.push_back(workspace.consensusLines.size());
            }
        }

        void appendConsensusMatches(
                std::size_t templateIndex,
                std::vector<std::vector<float>> const& lineScores,
                std::vector<LineArray> const& templates,
                detail::ConsensusWorkspace& workspace,
                std::vector<Match>& matches)
        {
            workspace.distinctCandidates.clear();
            const float translationTolerance = std::max(
                    3.f, 0.05f * templateScale(templates[templateIndex]));
            const std::size_t begin = workspace.finalistOffsets[templateIndex];
            const std::size_t end = workspace.finalistOffsets[templateIndex + 1];
            for (std::size_t finalistIndex = begin; finalistIndex < end; ++finalistIndex)
            {
                const std::size_t lineBegin = workspace.consensusLineOffsets[finalistIndex];
                const std::size_t lineEnd = workspace.consensusLineOffsets[finalistIndex + 1];
                const std::size_t support = static_cast<std::size_t>(std::count_if(
                        lineScores.begin() + lineBegin, lineScores.begin() + lineEnd,
                        [](std::vector<float> const& score) {
                            return score[0] < consensusLineScoreThreshold;
                        }));
                if (support < 2)
                    continue;

                const auto& candidate = workspace.finalists[finalistIndex];
                const bool duplicate = std::any_of(
                        workspace.distinctCandidates.begin(), workspace.distinctCandidates.end(),
                        [&](detail::ConsensusCandidate const& kept) {
                            const float scaleDifference = std::abs(
                                    workspace.provisional[candidate.provisionalIndex].scale
                                    - workspace.provisional[kept.provisionalIndex].scale);
                            return scaleDifference <= 0.02f &&
                                   similarPose(candidate.transform, kept.transform, translationTolerance);
                        });
                if (!duplicate)
                    workspace.distinctCandidates.push_back(candidate);
            }

            const std::size_t count = std::min(
                    maximumHypothesesPerTemplate, workspace.distinctCandidates.size());
            for (std::size_t index = 0; index < count; ++index)
            {
                const auto& candidate = workspace.distinctCandidates[index];
                const auto& provisional = workspace.provisional[candidate.provisionalIndex];
                Match match{static_cast<int>(templateIndex), candidate.score, candidate.transform};
                match.setImageTransform(candidate.transform, provisional.scale, provisional.scaleCenter);
                matches.push_back(std::move(match));
            }
        }
    }

    namespace
    {
        std::vector<Match> searchOnce(
                const DefaultMatch& matcher,
                const SearchStrategy& searcher,
                const OptimizeStrategy& optimizer,
                const FeatureMap& featuremap,
                std::vector<LineArray> const& templates,
                LineArray const& originalScene,
                const bool useScaleHypotheses)
        {
            if (templates.empty() or originalScene.cols() == 0 or featuremap.getFeatureSize() == core::Size{0,0})
                return {};

            auto& workspace = detail::DefaultMatchAccess::workspace(matcher);
            generateProvisionalHypotheses(
                    searcher, featuremap, templates, originalScene, useScaleHypotheses, workspace);
            if (workspace.provisional.empty())
                return {};

            const auto initialScores = evaluateInteger(
                    featuremap, workspace.alignedTemplates, workspace.zeroTranslations);
            shortlistProvisionalHypotheses(initialScores, templates, workspace);

            const auto optimized = optimize(
                    optimizer, workspace.selectedTemplates, workspace.selectedAlignments, featuremap);

            buildFinalists(optimized, templates, workspace);
            buildConsensusLines(workspace);
            const auto lineScores = evaluateInteger(
                    featuremap, workspace.consensusLines, workspace.consensusTranslations);

            std::vector<Match> matches;
            matches.reserve(templates.size() * maximumHypothesesPerTemplate);
            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
                appendConsensusMatches(templateIndex, lineScores, templates, workspace, matches);

            detail::refineMatchPoses(featuremap, templates, matches, workspace.refinement);
            return matches;
        }
    }

    template<>
    std::vector<Match> search(const DefaultMatch& matcher,
                              const SearchStrategy& searcher,
                              const OptimizeStrategy& optimizer,
                              const FeatureMap& featuremap,
                              std::vector<LineArray> const& templates,
                              LineArray const& originalScene)
    {
        auto matches = searchOnce(
                matcher, searcher, optimizer, featuremap, templates, originalScene, false);
        // Symmetry-pruned, single-view models have no orientation diversity to
        // disambiguate depth. Add a second, bounded scale pass for those models
        // only; multi-view searches retain the legacy cost and results.
        if (templates.size() != 1 || searcher.getScaleRange().isUnit())
            return matches;

        auto scaledMatches = searchOnce(
                matcher, searcher, optimizer, featuremap, templates, originalScene, true);
        matches.insert(matches.end(),
                       std::make_move_iterator(scaledMatches.begin()),
                       std::make_move_iterator(scaledMatches.end()));
        return matches;
    }
}
