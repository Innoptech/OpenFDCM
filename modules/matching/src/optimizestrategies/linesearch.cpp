#include "openfdcm/matching/optimizestrategies/linesearch.h"
#include "openfdcm/core/drawing.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <future>
#include <stdexcept>

namespace openfdcm::matching::detail
{
    namespace
    {
        void clearState(LineSearchState& state)
        {
            state.scaledAlignment = core::Point2{0.f, 0.f};
            state.minMultiplier = 0;
            state.maxMultiplier = 0;
            state.nextMultiplier = 0;
            state.passthroughs = 0;
            state.initialScore = 0.f;
            state.valid = false;
            state.translations.clear();
            state.scores.clear();
            state.candidateTranslations.clear();
        }

        void initializeState(
                LineSearchState& state,
                std::size_t templateIndex,
                const std::vector<core::LineArray>& templates,
                const std::vector<core::Point2>& alignments,
                const FeatureMap& featuremap)
        {
            clearState(state);
            const auto& alignment = alignments[templateIndex];
            if (core::relativelyEqual(alignment.array().abs().sum(), 0.f))
                return;

            state.scaledAlignment = core::rasterizeVector(alignment);
            const auto [minMultiplier, maxMultiplier] = minmaxTranslation(
                    featuremap, templates[templateIndex], state.scaledAlignment);
            if (!std::isfinite(minMultiplier) || !std::isfinite(maxMultiplier))
                return;

            state.minMultiplier = static_cast<long>(minMultiplier);
            state.maxMultiplier = static_cast<long>(maxMultiplier);
            const auto expectedTranslations = static_cast<std::size_t>(
                    std::abs(maxMultiplier - minMultiplier) + 1);
            state.translations.reserve(expectedTranslations);
            state.scores.reserve(expectedTranslations);
            state.valid = true;
        }

        void recordInitialScore(LineSearchState& state, float score)
        {
            state.initialScore = score;
            state.translations.emplace_back(0.f, 0.f);
            state.scores.push_back(score);
        }

        void beginDirection(
                LineSearchState& state, long direction, const LineSearchOptions& options)
        {
            state.nextMultiplier = direction;
            state.passthroughs = 0;
            if (options.kind == LineSearchKind::Indulgent && direction < 0)
                recordInitialScore(state, state.initialScore);
        }

        bool hasNextTranslation(const LineSearchState& state, long direction)
        {
            return direction > 0
                   ? state.nextMultiplier <= state.maxMultiplier
                   : state.nextMultiplier >= state.minMultiplier;
        }

        void prepareTranslations(
                const LineSearchState& state,
                long direction,
                const LineSearchOptions& options,
                std::vector<core::Point2>& translations)
        {
            translations.clear();
            if (options.kind != LineSearchKind::Batch)
            {
                translations.push_back(state.nextMultiplier * state.scaledAlignment);
                return;
            }

            const auto batchSize = static_cast<long>(options.batchSize);
            translations.reserve(options.batchSize);
            for (long offset = 0; offset < batchSize; ++offset)
            {
                const long multiplier = state.nextMultiplier + direction * offset;
                if ((direction > 0 && multiplier > state.maxMultiplier) ||
                    (direction < 0 && multiplier < state.minMultiplier))
                    break;
                translations.push_back(multiplier * state.scaledAlignment);
            }
        }

        bool consumeScores(
                LineSearchState& state,
                long direction,
                const LineSearchOptions& options,
                const std::vector<core::Point2>& candidateTranslations,
                const std::vector<float>& candidateScores)
        {
            if (options.kind == LineSearchKind::Batch)
            {
                const auto best = std::min_element(candidateScores.begin(), candidateScores.end());
                const auto bestIndex = static_cast<std::size_t>(
                        std::distance(candidateScores.begin(), best));
                if (*best > state.scores.back())
                    return false;

                state.translations.push_back(candidateTranslations[bestIndex]);
                state.scores.push_back(*best);
                if (*best < candidateScores.back())
                    return false;

                state.nextMultiplier += direction * static_cast<long>(options.batchSize);
                return hasNextTranslation(state, direction);
            }

            const float score = candidateScores.front();
            if (score > state.scores.back())
            {
                if (options.kind != LineSearchKind::Indulgent ||
                    state.passthroughs >= options.allowedPassthroughs)
                    return false;
                ++state.passthroughs;
            }
            else
            {
                state.translations.push_back(candidateTranslations.front());
                state.scores.push_back(score);
            }

            state.nextMultiplier += direction;
            return hasNextTranslation(state, direction);
        }

        OptimalTranslation bestTranslation(const LineSearchState& state)
        {
            const auto best = std::min_element(state.scores.begin(), state.scores.end());
            const auto bestIndex = static_cast<std::size_t>(
                    std::distance(state.scores.begin(), best));
            return {state.scores[bestIndex], state.translations[bestIndex]};
        }

        void optimizeTemplateIncrementally(
                std::size_t templateIndex,
                const LineSearchOptions& options,
                const std::vector<core::LineArray>& templates,
                const std::vector<core::Point2>& alignments,
                const FeatureMap& featuremap,
                LineSearchWorkspace& workspace,
                std::vector<std::optional<OptimalTranslation>>& result)
        {
            auto& state = workspace.states[templateIndex];
            initializeState(state, templateIndex, templates, alignments, featuremap);
            if (!state.valid)
                return;

            const float initialScore = evaluateInteger(
                    featuremap, {templates[templateIndex]}, {{core::Point2{0.f, 0.f}}})[0][0];
            recordInitialScore(state, initialScore);

            for (const long direction : {1L, -1L})
            {
                beginDirection(state, direction, options);
                while (hasNextTranslation(state, direction))
                {
                    prepareTranslations(
                            state, direction, options, state.candidateTranslations);
                    const auto candidateScores = evaluateInteger(
                            featuremap, {templates[templateIndex]}, {state.candidateTranslations})[0];
                    if (!consumeScores(
                                state, direction, options,
                                state.candidateTranslations, candidateScores))
                        break;
                }
            }
            result[templateIndex] = bestTranslation(state);
        }

        std::vector<std::optional<OptimalTranslation>> optimizeIncremental(
                const LineSearchOptions& options,
                const std::weak_ptr<BS::thread_pool>& threadPool,
                const std::vector<core::LineArray>& templates,
                const std::vector<core::Point2>& alignments,
                const FeatureMap& featuremap,
                LineSearchWorkspace& workspace)
        {
            std::vector<std::optional<OptimalTranslation>> result(templates.size());
            auto optimizeTemplate = [&](std::size_t templateIndex) {
                optimizeTemplateIncrementally(
                        templateIndex, options, templates, alignments,
                        featuremap, workspace, result);
            };

            const auto pool = threadPool.lock();
            if (!pool)
            {
                for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
                    optimizeTemplate(templateIndex);
                return result;
            }

            std::vector<std::future<void>> futures;
            futures.reserve(templates.size());
            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            {
                futures.push_back(pool->submit_task(
                        [&, templateIndex] { optimizeTemplate(templateIndex); }));
            }
            for (auto& future : futures)
                future.get();
            return result;
        }

        void prepareInitialBatch(
                const std::vector<std::size_t>& indices,
                const std::vector<core::LineArray>& templates,
                LineSearchWorkspace& workspace)
        {
            workspace.batchTemplates.resize(indices.size());
            workspace.batchTranslations.resize(indices.size());
            for (std::size_t batchIndex = 0; batchIndex < indices.size(); ++batchIndex)
            {
                workspace.batchTemplates[batchIndex] = templates[indices[batchIndex]];
                auto& translations = workspace.batchTranslations[batchIndex];
                translations.clear();
                translations.emplace_back(0.f, 0.f);
            }
        }

        void prepareDirectionBatch(
                const std::vector<std::size_t>& indices,
                long direction,
                const LineSearchOptions& options,
                const std::vector<core::LineArray>& templates,
                LineSearchWorkspace& workspace)
        {
            workspace.batchTemplates.resize(indices.size());
            workspace.batchTranslations.resize(indices.size());
            for (std::size_t batchIndex = 0; batchIndex < indices.size(); ++batchIndex)
            {
                const auto& state = workspace.states[indices[batchIndex]];
                workspace.batchTemplates[batchIndex] = templates[indices[batchIndex]];
                prepareTranslations(
                        state, direction, options, workspace.batchTranslations[batchIndex]);
            }
        }

        std::vector<std::optional<OptimalTranslation>> optimizeLockstep(
                const LineSearchOptions& options,
                const std::vector<core::LineArray>& templates,
                const std::vector<core::Point2>& alignments,
                const FeatureMap& featuremap,
                LineSearchWorkspace& workspace)
        {
            std::vector<std::optional<OptimalTranslation>> result(templates.size());
            workspace.validIndices.clear();
            for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            {
                auto& state = workspace.states[templateIndex];
                initializeState(state, templateIndex, templates, alignments, featuremap);
                if (state.valid)
                    workspace.validIndices.push_back(templateIndex);
            }

            if (workspace.validIndices.empty())
                return result;

            prepareInitialBatch(workspace.validIndices, templates, workspace);
            const auto initialScores = evaluateInteger(
                    featuremap, workspace.batchTemplates, workspace.batchTranslations);
            for (std::size_t batchIndex = 0; batchIndex < workspace.validIndices.size(); ++batchIndex)
            {
                recordInitialScore(
                        workspace.states[workspace.validIndices[batchIndex]],
                        initialScores[batchIndex][0]);
            }

            for (const long direction : {1L, -1L})
            {
                workspace.activeIndices.clear();
                for (const std::size_t templateIndex : workspace.validIndices)
                {
                    auto& state = workspace.states[templateIndex];
                    beginDirection(state, direction, options);
                    if (hasNextTranslation(state, direction))
                        workspace.activeIndices.push_back(templateIndex);
                }

                while (!workspace.activeIndices.empty())
                {
                    prepareDirectionBatch(
                            workspace.activeIndices, direction, options, templates, workspace);
                    const auto batchScores = evaluateInteger(
                            featuremap, workspace.batchTemplates, workspace.batchTranslations);

                    workspace.nextActiveIndices.clear();
                    for (std::size_t batchIndex = 0;
                         batchIndex < workspace.activeIndices.size(); ++batchIndex)
                    {
                        const std::size_t templateIndex = workspace.activeIndices[batchIndex];
                        auto& state = workspace.states[templateIndex];
                        if (consumeScores(
                                    state, direction, options,
                                    workspace.batchTranslations[batchIndex], batchScores[batchIndex]))
                            workspace.nextActiveIndices.push_back(templateIndex);
                    }
                    workspace.activeIndices.swap(workspace.nextActiveIndices);
                }
            }

            for (const std::size_t templateIndex : workspace.validIndices)
                result[templateIndex] = bestTranslation(workspace.states[templateIndex]);
            return result;
        }
    }

    std::vector<std::optional<OptimalTranslation>> optimizeLineSearch(
            const LineSearchOptions& options,
            const std::weak_ptr<BS::thread_pool>& threadPool,
            const std::vector<core::LineArray>& templates,
            const std::vector<core::Point2>& alignments,
            const FeatureMap& featuremap,
            LineSearchWorkspace& workspace)
    {
        assert(templates.size() == alignments.size());
        if (options.kind == LineSearchKind::Batch && options.batchSize == 0)
            throw std::invalid_argument("BatchOptimize batch size must be greater than zero");

        workspace.states.resize(templates.size());
        workspace.validIndices.reserve(templates.size());
        workspace.activeIndices.reserve(templates.size());
        workspace.nextActiveIndices.reserve(templates.size());
        workspace.batchTemplates.reserve(templates.size());
        workspace.batchTranslations.reserve(templates.size());

        if (featuremap.prefersBatchedEvaluation())
            return optimizeLockstep(options, templates, alignments, featuremap, workspace);
        return optimizeIncremental(
                options, threadPool, templates, alignments, featuremap, workspace);
    }
}
