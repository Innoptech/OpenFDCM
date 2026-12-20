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

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "openfdcm/matching/featuremaps/edgemaskcpu.h"
#include "openfdcm/matching/matchstrategies/defaultmatch.h"
#include "openfdcm/matching/optimizestrategies/batchoptimize.h"
#include "openfdcm/matching/searchstrategies/defaultsearch.h"
#include "test-utils/utils.h"

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    LineArray makeRing(const Point2& center, float radius, int segmentCount)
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

    RawImage<std::uint8_t> rasterizeMask(const LineArray& lines, const Size& size)
    {
        RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(
                static_cast<Eigen::Index>(size.y()), static_cast<Eigen::Index>(size.x()));
        drawLines(mask, lines, std::uint8_t{1});
        return mask;
    }

    void requireDistanceMapDeterministic(const EdgeMaskCpu& first, const EdgeMaskCpu& second)
    {
        REQUIRE(allClose(first.getFeatureSize(), second.getFeatureSize()));
        REQUIRE(first.getDistanceMap().rows() == second.getDistanceMap().rows());
        REQUIRE(first.getDistanceMap().cols() == second.getDistanceMap().cols());
        REQUIRE(std::memcmp(
                        first.getDistanceMap().data(), second.getDistanceMap().data(),
                        first.getDistanceMap().size() * sizeof(float)) == 0);
    }
}

TEST_CASE("EdgeMaskCpu exact distance transform and truncation", "[EdgeMaskCpu]")
{
    RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(4, 5);
    mask(1, 3) = 255;
    const EdgeMaskCpu featuremap = buildCpuEdgeMaskFeaturemap(mask, EdgeMaskParameters{2.f, 0.5f});

    REQUIRE(allClose(featuremap.getFeatureSize(), Size{5, 4}));
    REQUIRE(featuremap.getDistanceMap()(1, 3) == Catch::Approx(0.f));
    REQUIRE(featuremap.getDistanceMap()(1, 2) == Catch::Approx(1.f));
    REQUIRE(featuremap.getDistanceMap()(0, 2) == Catch::Approx(std::sqrt(2.f)));
    REQUIRE(featuremap.getDistanceMap()(3, 0) == Catch::Approx(2.f));

    RawImage<std::uint8_t> fixedMask = RawImage<std::uint8_t>::Zero(7, 9);
    fixedMask(0, 0) = 1;
    fixedMask(3, 4) = 1;
    fixedMask(6, 8) = 1;
    fixedMask(5, 2) = 1;
    const auto actual = buildCpuEdgeMaskFeaturemap(fixedMask).getDistanceMap();
    for (Eigen::Index x = 0; x < fixedMask.cols(); ++x)
    {
        for (Eigen::Index y = 0; y < fixedMask.rows(); ++y)
        {
            float expected = std::numeric_limits<float>::max();
            for (Eigen::Index seedX = 0; seedX < fixedMask.cols(); ++seedX)
                for (Eigen::Index seedY = 0; seedY < fixedMask.rows(); ++seedY)
                    if (fixedMask(seedY, seedX) != 0)
                        expected = std::min(expected, std::hypot(
                                static_cast<float>(x - seedX), static_cast<float>(y - seedY)));
            REQUIRE(actual(y, x) == Catch::Approx(expected).margin(1e-6).epsilon(1e-6));
        }
    }
}

TEST_CASE("EdgeMaskCpu bilinear chamfer evaluation and image origin", "[EdgeMaskCpu]")
{
    RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(3, 3);
    mask(0, 0) = 1;
    const EdgeMaskCpu featuremap = buildCpuEdgeMaskFeaturemap(mask, EdgeMaskParameters{8.f, 0.25f});
    const LineArray point{{0.5f}, {0.f}, {0.5f}, {0.f}};
    const auto scores = evaluate(featuremap, {point}, {{{0.f, 0.f}, {3.f, 0.f}}});
    REQUIRE(scores.at(0).at(0) == Catch::Approx(0.5f).margin(1e-6));
    REQUIRE(scores.at(0).at(1) == Catch::Approx(8.f));
    REQUIRE(evaluateInteger(featuremap, {point}, {{{0.f, 0.f}}}).at(0).at(0) ==
            Catch::Approx(0.5f).margin(1e-6));

    RawImage<std::uint8_t> offsetMask = RawImage<std::uint8_t>::Zero(5, 5);
    offsetMask(1, 1) = 1;
    const EdgeMaskParameters offsetParameters{10.f, 0.5f, Point2{10.f, 20.f}};
    const EdgeMaskCpu offsetMap = buildCpuEdgeMaskFeaturemap(offsetMask, offsetParameters);
    const LineArray offsetPoint{{11.f}, {21.f}, {11.f}, {21.f}};
    REQUIRE(evaluate(offsetMap, {offsetPoint}, {{{0.f, 0.f}}}).at(0).at(0) == Catch::Approx(0.f));
    REQUIRE(allClose(offsetMap.getSceneTranslation(), Point2{-10.f, -20.f}));
    const auto [minimum, maximum] = minmaxTranslation(offsetMap, offsetPoint, Point2{1.f, 0.f});
    REQUIRE(minimum == Catch::Approx(-1.f));
    REQUIRE(maximum == Catch::Approx(3.f));
}

TEST_CASE("EdgeMaskCpu empty and degenerate inputs are deterministic", "[EdgeMaskCpu]")
{
    RawImage<std::uint8_t> emptyMask = RawImage<std::uint8_t>::Zero(4, 6);
    const EdgeMaskParameters parameters{7.f, 0.5f};
    const EdgeMaskCpu emptyMap = buildCpuEdgeMaskFeaturemap(emptyMask, parameters);
    REQUIRE(allClose(emptyMap.getFeatureSize(), Size{6, 4}));
    REQUIRE((emptyMap.getDistanceMap() == 7.f).all());

    const LineArray point{{2.f}, {2.f}, {2.f}, {2.f}};
    const std::vector<LineArray> templates{point, LineArray{}};
    const std::vector<std::vector<Point2>> translations{
            {{0.f, 0.f}, {100.f, 100.f}}, {{0.f, 0.f}}};
    const auto scores = evaluate(emptyMap, templates, translations);
    const std::vector<float> expectedPointScores{7.f, 7.f};
    const std::vector<float> expectedEmptyScores{7.f};
    REQUIRE(scores.at(0) == expectedPointScores);
    REQUIRE(scores.at(1) == expectedEmptyScores);

    const EdgeMaskCpu zeroMap = buildCpuEdgeMaskFeaturemap(RawImage<std::uint8_t>{}, parameters);
    REQUIRE(allClose(zeroMap.getFeatureSize(), Size{0, 0}));
    REQUIRE(evaluate(zeroMap, {point}, {{{0.f, 0.f}}}).at(0).at(0) == 7.f);

    RawImage<std::uint8_t> pointMask = RawImage<std::uint8_t>::Zero(5, 5);
    pointMask(2, 2) = 1;
    const EdgeMaskCpu pointMap = buildCpuEdgeMaskFeaturemap(pointMask, parameters);
    REQUIRE(evaluate(pointMap, {point}, {{{0.f, 0.f}}}).at(0).at(0) == Catch::Approx(0.f));
    requireDistanceMapDeterministic(pointMap, buildCpuEdgeMaskFeaturemap(pointMask, parameters));
    REQUIRE(evaluate(pointMap, templates, translations) == evaluate(pointMap, templates, translations));

    REQUIRE_THROWS_AS(evaluate(pointMap, {point}, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(
            buildCpuEdgeMaskFeaturemap(pointMask, EdgeMaskParameters{0.f, 0.5f}), std::invalid_argument);
    REQUIRE_THROWS_AS(
            buildCpuEdgeMaskFeaturemap(pointMask, EdgeMaskParameters{5.f, 0.f}), std::invalid_argument);
}

TEST_CASE("EdgeMaskCpu discriminates a curved ring at sub-pixel poses", "[EdgeMaskCpu]")
{
    const LineArray ring = makeRing(Point2{32.f, 32.f}, 20.f, 128);
    const auto mask = rasterizeMask(ring, Size{65, 65});
    const EdgeMaskCpu featuremap = buildCpuEdgeMaskFeaturemap(mask, EdgeMaskParameters{30.f, 0.25f});
    const std::vector<std::vector<Point2>> translations{{
            {0.f, 0.f}, {0.25f, -0.25f}, {12.f, 0.f}, {40.f, 0.f}}};
    const auto scores = evaluate(featuremap, {ring}, translations).at(0);

    REQUIRE(scores.at(0) < 0.75f);
    REQUIRE(scores.at(1) < 1.f);
    REQUIRE(scores.at(2) > scores.at(0) + 5.f);
    REQUIRE(scores.at(3) > scores.at(0) + 10.f);

    const LineArray coarseRing = makeRing(Point2{32.f, 32.f}, 20.f, 64);
    const float coarseScore = evaluate(featuremap, {coarseRing}, {{{0.f, 0.f}}}).at(0).at(0);
    REQUIRE(coarseScore == Catch::Approx(scores.at(0)).margin(0.2f));

    LineArray duplicatedRing{4, ring.cols() * 2};
    duplicatedRing << ring, ring;
    const float duplicatedScore = evaluate(featuremap, {duplicatedRing}, {{{0.f, 0.f}}}).at(0).at(0);
    REQUIRE(duplicatedScore == Catch::Approx(scores.at(0)).margin(1e-5f));
}

TEST_CASE("EdgeMaskCpu works through the public search strategies", "[EdgeMaskCpu]")
{
    const LineArray ring = makeRing(Point2{24.f, 24.f}, 15.f, 24);
    const auto mask = rasterizeMask(ring, Size{49, 49});
    const FeatureMap featuremap = buildCpuEdgeMaskFeaturemap(mask, EdgeMaskParameters{20.f, 0.5f});
    const DefaultMatch matcher;
    const DefaultSearch searcher{4, 4};
    const OptimizeStrategy optimizer = BatchOptimize{4, 2};

    const auto matches = search(matcher, searcher, optimizer, featuremap, {ring}, ring);
    REQUIRE_FALSE(matches.empty());
    const auto best = std::min_element(matches.begin(), matches.end());
    REQUIRE(best->score < 1.f);

    const auto direct = evaluate(featuremap, {ring}, {{{0.f, 0.f}}});
    const FeatureMap copied = featuremap;
    REQUIRE(evaluate(copied, {ring}, {{{0.f, 0.f}}}) == direct);
}
