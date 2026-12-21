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

#ifdef OPENFDCM_HAS_CUDA
#include <catch2/catch_approx.hpp>

#include "openfdcm/matching/featuremaps/dt3gpu.h"
#include "openfdcm/matching/matchstrategies/defaultmatch.h"
#include "openfdcm/matching/optimizestrategies/batchoptimize.h"
#include "openfdcm/matching/searchstrategies/defaultsearch.h"
#include "test-utils/utils.h"

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    LineArray gpuMatchScene()
    {
        return LineArray{
                {0, 8, 1, 7, 2, 6, 3, 5},
                {0, 0, 6, 1, 1, 5, 2, 4},
                {8, 0, 7, 2, 6, 3, 5, 4},
                {6, 8, 1, 7, 5, 2, 4, 3}};
    }

    LineArray gpuMatchTemplate()
    {
        return LineArray{
                {0, 8, 1, 7},
                {0, 0, 6, 1},
                {8, 0, 7, 2},
                {6, 8, 1, 7}};
    }

    void requireScoreClose(float expected, float actual)
    {
        // The CPU uses Eigen's possibly vectorized sum; the GPU accumulates each
        // candidate serially. Only floating-point summation order may differ.
        REQUIRE(actual == Catch::Approx(expected).margin(1e-4).epsilon(1e-6));
    }
}

TEST_CASE("Dt3Gpu resident evaluation matches CPU scores")
{
    const LineArray scene = gpuMatchScene();
    const Dt3CpuParameters params{6, 5.f, 1.25f};
    const Dt3Cpu cpu = buildCpuFeaturemap(scene, params, nullptr);
    const Dt3Gpu gpu = buildGpuFeaturemapResident(scene, params);

    REQUIRE(allClose(cpu.getSceneTranslation(), gpu.getSceneTranslation()));
    REQUIRE(allClose(cpu.getFeatureSize(), gpu.getFeatureSize()));
    REQUIRE(gpu.prefersBatchedEvaluation());
    REQUIRE(FeatureMap{gpu}.prefersBatchedEvaluation());
    REQUIRE_FALSE(refinesRotation(gpu));
    REQUIRE_FALSE(refinesRotation(FeatureMap{gpu}));
    std::size_t expectedBytes = 0;
    for (const auto& [angle, image] : cpu.getDt3Map())
        expectedBytes += image.size() * sizeof(float);
    REQUIRE(gpu.getDeviceMapSize() == expectedBytes);

    const std::vector<LineArray> templates{
            gpuMatchTemplate(),
            LineArray{{1, 2, 3}, {1, 2, 1}, {4, 5, 4}, {1, 1, 4}}};
    const std::vector<std::vector<Point2>> translations{
            {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, -1}, {0.25f, 0.5f}, {-0.5f, 0.25f}},
            {{0, 0}, {1, 1}, {-1, -1}, {0.5f, -0.25f}}};

    const auto expected = evaluate(cpu, templates, translations);
    const auto actual = evaluate(gpu, templates, translations);
    REQUIRE(actual.size() == expected.size());
    for (std::size_t templateIndex = 0; templateIndex < expected.size(); ++templateIndex)
    {
        REQUIRE(actual[templateIndex].size() == expected[templateIndex].size());
        for (std::size_t candidate = 0; candidate < expected[templateIndex].size(); ++candidate)
            requireScoreClose(expected[templateIndex][candidate], actual[templateIndex][candidate]);
    }

    const auto integerExpected = evaluateInteger(cpu, templates, translations);
    const auto integerActual = evaluateInteger(gpu, templates, translations);
    for (std::size_t templateIndex = 0; templateIndex < integerExpected.size(); ++templateIndex)
        for (std::size_t candidate = 0; candidate < integerExpected[templateIndex].size(); ++candidate)
            requireScoreClose(
                    integerExpected[templateIndex][candidate], integerActual[templateIndex][candidate]);

    // Copies through FeatureMap share the device map and use the same evaluator.
    const FeatureMap erased = gpu;
    const auto erasedScores = evaluate(erased, templates, translations);
    REQUIRE(erasedScores.size() == actual.size());
    for (std::size_t templateIndex = 0; templateIndex < actual.size(); ++templateIndex)
        for (std::size_t candidate = 0; candidate < actual[templateIndex].size(); ++candidate)
            REQUIRE(erasedScores[templateIndex][candidate] == actual[templateIndex][candidate]);

    const auto erasedIntegerScores = evaluateInteger(erased, templates, translations);
    for (std::size_t templateIndex = 0; templateIndex < integerActual.size(); ++templateIndex)
        for (std::size_t candidate = 0; candidate < integerActual[templateIndex].size(); ++candidate)
            REQUIRE(erasedIntegerScores[templateIndex][candidate] == integerActual[templateIndex][candidate]);
}

TEST_CASE("Dt3Gpu resident DefaultMatch matches CPU results")
{
    const LineArray scene = gpuMatchScene();
    const std::vector<LineArray> templates{gpuMatchTemplate()};
    const Dt3CpuParameters params{6, 5.f, 1.25f};
    const Dt3Cpu cpu = buildCpuFeaturemap(scene, params, nullptr);
    const Dt3Gpu gpu = buildGpuFeaturemapResident(scene, params);

    const DefaultMatch matcher;
    const DefaultSearch searcher{2, 2};
    const OptimizeStrategy optimizer = BatchOptimize{4, 2};
    const auto expected = search(matcher, searcher, optimizer, cpu, templates, scene);
    const auto actual = search(matcher, searcher, optimizer, gpu, templates, scene);

    REQUIRE(actual.size() == expected.size());
    for (std::size_t match = 0; match < expected.size(); ++match)
    {
        REQUIRE(actual[match].tmplIdx == expected[match].tmplIdx);
        requireScoreClose(expected[match].score, actual[match].score);
        REQUIRE(allClose(expected[match].transform, actual[match].transform, 1e-5, 1e-5));
    }
}

TEST_CASE("Dt3Gpu resident empty scene")
{
    const Dt3Gpu featuremap = buildGpuFeaturemapResident(LineArray{}, Dt3CpuParameters{});
    REQUIRE(featuremap.getDeviceMapSize() == 0);
    REQUIRE(allClose(featuremap.getFeatureSize(), Size{0, 0}));
    REQUIRE(allClose(featuremap.getSceneTranslation(), Point2{0, 0}));
    REQUIRE(featuremap.download(nullptr).getDt3Map().empty());
}
#endif
