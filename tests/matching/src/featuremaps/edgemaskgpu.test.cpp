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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "openfdcm/matching/featuremaps/edgemaskgpu.h"
#include "openfdcm/matching/matchstrategies/defaultmatch.h"
#include "openfdcm/matching/optimizestrategies/batchoptimize.h"
#include "openfdcm/matching/searchstrategies/defaultsearch.h"
#include "test-utils/utils.h"

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    LineArray makeGpuRing(const Point2& center, float radius, int segmentCount)
    {
        LineArray ring{4, segmentCount};
        for (int segment = 0; segment < segmentCount; ++segment)
        {
            const float firstAngle = 2.f * M_PIf * static_cast<float>(segment) /
                                     static_cast<float>(segmentCount);
            const float lastAngle = 2.f * M_PIf * static_cast<float>(segment + 1) /
                                    static_cast<float>(segmentCount);
            const Point2 first = center + radius * Point2{std::cos(firstAngle), std::sin(firstAngle)};
            const Point2 last = center + radius * Point2{std::cos(lastAngle), std::sin(lastAngle)};
            ring(0, segment) = first.x();
            ring(1, segment) = first.y();
            ring(2, segment) = last.x();
            ring(3, segment) = last.y();
        }
        return ring;
    }

    RawImage<std::uint8_t> rasterizeGpuMask(const LineArray& lines, const Size& size)
    {
        RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(
                static_cast<Eigen::Index>(size.y()), static_cast<Eigen::Index>(size.x()));
        drawLines(mask, lines, std::uint8_t{1});
        return mask;
    }

    void requireMapClose(const EdgeMaskCpu& expected, const EdgeMaskCpu& actual)
    {
        REQUIRE(allClose(expected.getFeatureSize(), actual.getFeatureSize()));
        REQUIRE(allClose(expected.getSceneTranslation(), actual.getSceneTranslation()));
        REQUIRE(expected.getDistanceMap().rows() == actual.getDistanceMap().rows());
        REQUIRE(expected.getDistanceMap().cols() == actual.getDistanceMap().cols());
        for (Eigen::Index index = 0; index < expected.getDistanceMap().size(); ++index)
            REQUIRE(actual.getDistanceMap().data()[index] == Catch::Approx(
                    expected.getDistanceMap().data()[index]).margin(1e-4).epsilon(1e-6));
    }

    void requireScoresClose(
            const std::vector<std::vector<float>>& expected,
            const std::vector<std::vector<float>>& actual)
    {
        REQUIRE(actual.size() == expected.size());
        for (std::size_t templateIndex = 0; templateIndex < expected.size(); ++templateIndex)
        {
            REQUIRE(actual[templateIndex].size() == expected[templateIndex].size());
            for (std::size_t candidate = 0; candidate < expected[templateIndex].size(); ++candidate)
                REQUIRE(actual[templateIndex][candidate] == Catch::Approx(
                        expected[templateIndex][candidate]).margin(1e-4).epsilon(1e-6));
        }
    }
}

TEST_CASE("EdgeMaskGpu fixed-mask CPU equivalence", "[EdgeMaskGpu]")
{
    RawImage<std::uint8_t> sparse = RawImage<std::uint8_t>::Zero(7, 9);
    sparse(0, 0) = 1;
    sparse(3, 4) = 1;
    sparse(6, 8) = 1;
    sparse(5, 2) = 1;
    RawImage<std::uint8_t> single = RawImage<std::uint8_t>::Zero(1, 1);
    single(0, 0) = 1;
    RawImage<std::uint8_t> column = RawImage<std::uint8_t>::Zero(9, 1);
    column(4, 0) = 1;
    RawImage<std::uint8_t> empty = RawImage<std::uint8_t>::Zero(4, 6);
    RawImage<std::uint8_t> full = RawImage<std::uint8_t>::Ones(5, 8);
    const LineArray ring = makeGpuRing(Point2{16.f, 16.f}, 10.f, 48);
    const auto curved = rasterizeGpuMask(ring, Size{33, 33});

    const std::vector<RawImage<std::uint8_t>> masks{sparse, single, column, empty, full, curved};
    for (const auto& mask : masks)
    {
        const EdgeMaskParameters parameters{20.f, 0.25f, Point2{3.f, -2.f}};
        const EdgeMaskCpu expected = buildCpuEdgeMaskFeaturemap(mask, parameters);
        EdgeMaskGpuProfile profile;
        const EdgeMaskGpu resident = buildGpuEdgeMaskFeaturemapResident(mask, parameters, &profile);
        requireMapClose(expected, resident.download());
        requireMapClose(expected, buildGpuEdgeMaskFeaturemap(mask, parameters));
        REQUIRE(resident.getDeviceMapSize() == expected.getDistanceMap().size() * sizeof(float));
        REQUIRE(resident.prefersBatchedEvaluation());
        REQUIRE(FeatureMap{resident}.prefersBatchedEvaluation());
        REQUIRE(profile.distanceTransform > 0.0);
        REQUIRE(profile.distanceTransformDevice > 0.0);
        REQUIRE(profile.total > 0.0);

        const EdgeMaskGpu second = buildGpuEdgeMaskFeaturemapResident(mask, parameters);
        const auto firstDownload = resident.download().getDistanceMap();
        const auto secondDownload = second.download().getDistanceMap();
        REQUIRE(std::memcmp(
                        firstDownload.data(), secondDownload.data(),
                        firstDownload.size() * sizeof(float)) == 0);
    }

    const EdgeMaskGpu zeroSized = buildGpuEdgeMaskFeaturemapResident(RawImage<std::uint8_t>{});
    REQUIRE(allClose(zeroSized.getFeatureSize(), Size{0, 0}));
    REQUIRE(zeroSized.getDeviceMapSize() == 0);
    REQUIRE(allClose(zeroSized.download().getFeatureSize(), Size{0, 0}));
    const LineArray point{{0.f}, {0.f}, {0.f}, {0.f}};
    REQUIRE(evaluate(zeroSized, {point}, {{{0.f, 0.f}}}).at(0).at(0) ==
            Catch::Approx(EdgeMaskParameters{}.maxDistance));
}

TEST_CASE("EdgeMaskGpu evaluation matches CPU and is deterministic", "[EdgeMaskGpu]")
{
    const LineArray ring = makeGpuRing(Point2{24.f, 24.f}, 15.f, 64);
    const auto mask = rasterizeGpuMask(ring, Size{49, 49});
    const EdgeMaskParameters parameters{20.f, 0.25f};
    const EdgeMaskCpu cpu = buildCpuEdgeMaskFeaturemap(mask, parameters);
    const EdgeMaskGpu gpu = buildGpuEdgeMaskFeaturemapResident(mask, parameters);
    const LineArray point{{2.f}, {3.f}, {2.f}, {3.f}};
    const std::vector<LineArray> templates{ring, point, LineArray{}};
    const std::vector<std::vector<Point2>> translations{
            {{0.f, 0.f}, {0.25f, -0.5f}, {8.f, 3.f}, {40.f, 0.f}, {-40.f, 0.f}},
            {{0.f, 0.f}, {0.5f, 0.5f}, {-10.f, -10.f}},
            {{0.f, 0.f}, {1.f, 1.f}}};

    const auto expected = evaluate(cpu, templates, translations);
    const auto actual = evaluate(gpu, templates, translations);
    requireScoresClose(expected, actual);
    requireScoresClose(evaluateInteger(cpu, templates, translations),
                       evaluateInteger(gpu, templates, translations));
    REQUIRE(evaluate(gpu, templates, translations) == actual);

    const FeatureMap erased = gpu;
    REQUIRE(evaluate(erased, templates, translations) == actual);
    REQUIRE(evaluateInteger(erased, templates, translations) == actual);

    const EdgeMaskGpu empty;
    const auto emptyScores = evaluate(empty, templates, translations);
    for (const auto& templateScores : emptyScores)
        for (float score : templateScores)
            REQUIRE(score == Catch::Approx(EdgeMaskParameters{}.maxDistance));
}

TEST_CASE("EdgeMaskGpu DefaultMatch matches CPU results", "[EdgeMaskGpu]")
{
    const LineArray ring = makeGpuRing(Point2{24.f, 24.f}, 15.f, 24);
    const auto mask = rasterizeGpuMask(ring, Size{49, 49});
    const EdgeMaskParameters parameters{20.f, 0.5f};
    const EdgeMaskCpu cpu = buildCpuEdgeMaskFeaturemap(mask, parameters);
    const EdgeMaskGpu gpu = buildGpuEdgeMaskFeaturemapResident(mask, parameters);
    const DefaultMatch matcher;
    const DefaultSearch searcher{4, 4};
    const OptimizeStrategy optimizer = BatchOptimize{4, 2};

    const auto expected = search(matcher, searcher, optimizer, cpu, {ring}, ring);
    const auto actual = search(matcher, searcher, optimizer, gpu, {ring}, ring);
    REQUIRE_FALSE(expected.empty());
    REQUIRE(actual.size() == expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index)
    {
        REQUIRE(actual[index].tmplIdx == expected[index].tmplIdx);
        REQUIRE(actual[index].score == Catch::Approx(expected[index].score).margin(1e-4).epsilon(1e-6));
        REQUIRE(allClose(expected[index].transform, actual[index].transform, 1e-5, 1e-5));
    }
}

TEST_CASE("EdgeMaskGpu pose refinement matches CPU results", "[EdgeMaskGpu]")
{
    // An outline without rotational symmetry, seen rotated and shifted by a
    // sub-pixel amount: the refinement must move in rotation and translation.
    const LineArray tmpl = tests::createAsymmetricOutline(4.f);
    const Point2 center{120.f, 90.f};
    const Mat23 scenePose = tests::makeRotationAbout(0.6f * M_PIf / 180.f, center, Point2{80.4f, 109.7f});
    const auto mask = rasterizeGpuMask(transform(tmpl, scenePose), Size{400, 400});
    const EdgeMaskParameters parameters{20.f, 0.5f};
    const FeatureMap cpu = buildCpuEdgeMaskFeaturemap(mask, parameters);
    const FeatureMap gpu = buildGpuEdgeMaskFeaturemapResident(mask, parameters);
    REQUIRE(refinesRotation(cpu));
    REQUIRE(refinesRotation(gpu));

    std::vector<Match> expected;
    for (const float angle : {-0.5f, 0.f, 1.5f})
        expected.emplace_back(0, 0.f, tests::makeRotationAbout(
                angle * M_PIf / 180.f, center, Point2{80.f, 110.f}));
    std::vector<Match> actual = expected;
    const std::vector<Match> unrefined = expected;
    detail::PoseRefinementWorkspace workspace;
    detail::refineMatchPoses(cpu, {tmpl}, expected, workspace);
    detail::refineMatchPoses(gpu, {tmpl}, actual, workspace);

    for (std::size_t index = 0; index < expected.size(); ++index)
    {
        REQUIRE(expected[index].transform != unrefined[index].transform);
        REQUIRE(actual[index].score == Catch::Approx(expected[index].score).margin(1e-4).epsilon(1e-6));
        REQUIRE(allClose(expected[index].transform, actual[index].transform, 1e-5, 1e-5));
    }
}
#endif
