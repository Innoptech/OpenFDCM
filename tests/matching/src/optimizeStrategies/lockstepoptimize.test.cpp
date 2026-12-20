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

#include <catch2/catch_test_macros.hpp>

#include "openfdcm/matching/featuremaps/dt3cpu.h"
#include "openfdcm/matching/optimizestrategies/batchoptimize.h"
#include "openfdcm/matching/optimizestrategies/defaultoptimize.h"
#include "openfdcm/matching/optimizestrategies/indulgentoptimize.h"

namespace openfdcm::matching
{
    struct EvaluationStats
    {
        std::size_t calls{};
        std::size_t candidates{};
    };

    class SchedulingFeatureMap : public FeatureMapInstance
    {
        Dt3Cpu featuremap_;
        std::shared_ptr<EvaluationStats> stats_;
        bool prefersBatching_{};

    public:
        SchedulingFeatureMap(
                Dt3Cpu featuremap, std::shared_ptr<EvaluationStats> stats,
                bool prefersBatching) noexcept
            : featuremap_{std::move(featuremap)}, stats_{std::move(stats)},
              prefersBatching_{prefersBatching}
        {}

        [[nodiscard]] const Dt3Cpu& featuremap() const noexcept { return featuremap_; }
        [[nodiscard]] const std::shared_ptr<EvaluationStats>& stats() const noexcept { return stats_; }
        [[nodiscard]] bool prefersBatching() const noexcept { return prefersBatching_; }
    };

    template<>
    inline core::Size getFeatureSize<SchedulingFeatureMap>(
            const SchedulingFeatureMap& featuremap) noexcept
    {
        return featuremap.featuremap().getFeatureSize();
    }

    template<>
    inline std::array<float, 2> minmaxTranslation<SchedulingFeatureMap>(
            const SchedulingFeatureMap& featuremap, const core::LineArray& tmpl,
            const core::Point2& alignment)
    {
        return detail::minmaxTranslation(
                tmpl, alignment, featuremap.featuremap().getFeatureSize(),
                featuremap.featuremap().getSceneTranslation());
    }

    template<>
    inline std::vector<std::vector<float>> evaluate<SchedulingFeatureMap>(
            const SchedulingFeatureMap& featuremap,
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        ++featuremap.stats()->calls;
        for (const auto& templateTranslations : translations)
            featuremap.stats()->candidates += templateTranslations.size();
        return evaluate(featuremap.featuremap(), templates, translations);
    }

    template<>
    inline bool prefersBatchedEvaluation<SchedulingFeatureMap>(
            const SchedulingFeatureMap& featuremap) noexcept
    {
        return featuremap.prefersBatching();
    }
}

namespace
{
    using namespace openfdcm::core;
    using namespace openfdcm::matching;

    void requireSameResults(
            const std::vector<std::optional<OptimalTranslation>>& expected,
            const std::vector<std::optional<OptimalTranslation>>& actual)
    {
        REQUIRE(actual.size() == expected.size());
        for (std::size_t index = 0; index < expected.size(); ++index)
        {
            REQUIRE(actual[index].has_value() == expected[index].has_value());
            if (!expected[index])
                continue;
            REQUIRE(actual[index]->score == expected[index]->score);
            REQUIRE((actual[index]->translation.array() ==
                     expected[index]->translation.array()).all());
        }
    }

    void compareSchedules(
            const OptimizeStrategy& optimizer,
            const Dt3Cpu& cpu,
            const std::vector<LineArray>& templates,
            const std::vector<Point2>& alignments)
    {
        const auto incrementalStats = std::make_shared<EvaluationStats>();
        const auto lockstepStats = std::make_shared<EvaluationStats>();
        const FeatureMap incrementalMap = SchedulingFeatureMap{cpu, incrementalStats, false};
        const FeatureMap lockstepMap = SchedulingFeatureMap{cpu, lockstepStats, true};

        REQUIRE_FALSE(incrementalMap.prefersBatchedEvaluation());
        REQUIRE(lockstepMap.prefersBatchedEvaluation());
        const auto expected = optimize(optimizer, templates, alignments, incrementalMap);
        const auto actual = optimize(optimizer, templates, alignments, lockstepMap);

        requireSameResults(expected, actual);
        REQUIRE(lockstepStats->candidates == incrementalStats->candidates);
        REQUIRE(lockstepStats->calls < incrementalStats->calls);

        // A second call reuses the strategy-owned workspace without changing results.
        requireSameResults(actual, optimize(optimizer, templates, alignments, lockstepMap));
    }
}

TEST_CASE("Incremental and lockstep line searches return identical translations")
{
    const LineArray scene{
            {0, 8, 1, 7, 2, 6, 3, 5},
            {0, 0, 6, 1, 1, 5, 2, 4},
            {8, 0, 7, 2, 6, 3, 5, 4},
            {6, 8, 1, 7, 5, 2, 4, 3}};
    const std::vector<LineArray> templates{
            LineArray{{0, 8, 1, 7}, {0, 0, 6, 1}, {8, 0, 7, 2}, {6, 8, 1, 7}},
            LineArray{{1, 2, 3}, {1, 2, 1}, {4, 5, 4}, {1, 1, 4}}};
    const std::vector<Point2> alignments{{1.f, 0.f}, {0.f, 1.f}};
    const Dt3Cpu cpu = buildCpuFeaturemap(scene, Dt3CpuParameters{6, 5.f, 1.25f}, nullptr);

    REQUIRE_FALSE(cpu.prefersBatchedEvaluation());
    REQUIRE_FALSE(FeatureMap{cpu}.prefersBatchedEvaluation());

    SECTION("DefaultOptimize") { compareSchedules(DefaultOptimize{1}, cpu, templates, alignments); }
    SECTION("BatchOptimize") { compareSchedules(BatchOptimize{3, 1}, cpu, templates, alignments); }
    SECTION("IndulgentOptimize")
    {
        compareSchedules(IndulgentOptimize{2, 1}, cpu, templates, alignments);
    }
}
