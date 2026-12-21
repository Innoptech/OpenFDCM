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
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstdint>

#include "test-utils/utils.h"
#include "openfdcm/core/drawing.h"
#include "openfdcm/matching/featuremaps/dt3cpu.h"
#include "openfdcm/matching/featuremaps/edgemaskcpu.h"
#include "openfdcm/matching/matchstrategies/poserefinement.h"

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    constexpr float degrees = static_cast<float>(M_PI) / 180.f;
    // A 240 x 180 px outline: its rim is 150 px from its centre, so that one
    // degree moves the rim by 2.6 px, well above the resolution of a pixel mask.
    constexpr float outlineScale = 4.f;
    const Point2 outlineCenter{120.f, 90.f};
    const Point2 sceneOffset{80.f, 110.f};

    LineArray outline()
    {
        return tests::createAsymmetricOutline(outlineScale);
    }

    /// The outline rotated about its centre and moved into a 400 x 400 image.
    Mat23 outlinePose(const float angle, const Point2& translation = Point2{0.f, 0.f})
    {
        return tests::makeRotationAbout(angle, outlineCenter, sceneOffset + translation);
    }

    float rotationAngle(const Mat23& transform)
    {
        return std::atan2(transform(1, 0), transform(0, 0));
    }

    EdgeMaskCpu edgeMaskOf(const LineArray& sceneLines)
    {
        RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(400, 400);
        drawLines(mask, sceneLines, std::uint8_t{1});
        return buildCpuEdgeMaskFeaturemap(mask, EdgeMaskParameters{20.f, 0.5f});
    }

    EdgeMaskCpu outlineEdgeMask(const Mat23& scenePose)
    {
        return edgeMaskOf(transform(outline(), scenePose));
    }

    float directScore(const FeatureMap& featuremap, const LineArray& tmpl, const Match& match)
    {
        return evaluate(featuremap, {transform(tmpl, match.imageTransform())}, {{{0.f, 0.f}}}).at(0).at(0);
    }
}

TEST_CASE("Feature maps declare whether their score can refine a rotation")
{
    const Dt3Cpu dt3 = buildCpuFeaturemap(
            tests::createLines(4, 10), Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const EdgeMaskCpu edgeMask = outlineEdgeMask(outlinePose(0.f));

    REQUIRE_FALSE(refinesRotation(dt3));
    REQUIRE_FALSE(refinesRotation(FeatureMap{dt3}));
    REQUIRE(refinesRotation(edgeMask));
    REQUIRE(refinesRotation(FeatureMap{edgeMask}));
}

TEST_CASE("Pose refinement recovers an in-plane rotation on an edge mask")
{
    const LineArray tmpl = outline();
    // Within reach: the search moves the rim by at most 2 px, i.e. 0.75 degrees.
    constexpr float sceneAngle = 0.6f * degrees;
    const FeatureMap featuremap = outlineEdgeMask(outlinePose(sceneAngle, Point2{0.4f, -0.3f}));

    std::vector<Match> matches;
    matches.emplace_back(0, 0.f, outlinePose(0.f));
    detail::PoseRefinementWorkspace workspace;
    const float unrefinedScore = directScore(featuremap, tmpl, matches.front());
    detail::refineMatchPoses(featuremap, {tmpl}, matches, workspace);

    const Match& refined = matches.front();
    REQUIRE(refined.score < unrefinedScore);
    REQUIRE(rotationAngle(refined.transform) == Catch::Approx(sceneAngle).margin(0.1f * degrees));
    const Point2 refinedCenter = refined.transform.block<2, 2>(0, 0) * outlineCenter
            + refined.transform.block<2, 1>(0, 2);
    REQUIRE(allClose(refinedCenter, outlineCenter + sceneOffset + Point2{0.4f, -0.3f}, 0.f, 0.5f));

    // The pose stays rigid, and its score is the map's score at that pose.
    const Mat22 rotation = refined.transform.block<2, 2>(0, 0);
    REQUIRE(allClose(rotation * rotation.transpose(), Mat22::Identity(), 0.f, 1e-5f));
    REQUIRE(refined.scale == 1.f);
    REQUIRE(refined.score == Catch::Approx(directScore(featuremap, tmpl, refined)).margin(1e-4));
}

TEST_CASE("Pose refinement is deterministic and never worsens a score")
{
    const LineArray tmpl = outline();
    const FeatureMap featuremap = outlineEdgeMask(outlinePose(-1.f * degrees));

    // More starts than the refinement moves: the worst ones are only rescored.
    std::vector<Match> initial;
    for (const float angle : {-2.f, -1.5f, -1.f, 0.f, 0.5f})
        for (int shift = 0; shift < 8; ++shift)
            initial.emplace_back(0, 0.f, outlinePose(angle * degrees, Point2{0.3f * shift, -0.4f * shift}));

    std::vector<Match> first = initial;
    std::vector<Match> second = initial;
    detail::PoseRefinementWorkspace workspace;
    detail::refineMatchPoses(featuremap, {tmpl}, first, workspace);
    detail::refineMatchPoses(featuremap, {tmpl}, second, workspace);

    std::size_t movedPoses = 0;
    for (std::size_t index = 0; index < initial.size(); ++index)
    {
        REQUIRE(first[index].score == second[index].score);
        REQUIRE(first[index].transform == second[index].transform);
        REQUIRE(first[index].score <= directScore(featuremap, tmpl, initial[index]));
        REQUIRE(first[index].score == Catch::Approx(
                directScore(featuremap, tmpl, first[index])).margin(1e-4));
        movedPoses += first[index].transform != initial[index].transform;
    }
    REQUIRE(movedPoses > 0);
    REQUIRE(movedPoses < initial.size());
}

TEST_CASE("Pose refinement preserves the scale of a scaled match")
{
    const LineArray tmpl = outline();
    constexpr float sceneScale = 1.1f;
    Mat23 scenePose = outlinePose(0.6f * degrees);
    scenePose.block<2, 2>(0, 0) *= sceneScale;
    scenePose.block<2, 1>(0, 2) = outlineCenter + sceneOffset - scenePose.block<2, 2>(0, 0) * outlineCenter;
    const FeatureMap featuremap = edgeMaskOf(transform(tmpl, scenePose));

    std::vector<Match> matches;
    matches.emplace_back(0, 0.f, outlinePose(0.f));
    matches.front().scale = sceneScale;
    matches.front().scaleCenter = outlineCenter;
    const float unrefinedScore = directScore(featuremap, tmpl, matches.front());
    detail::PoseRefinementWorkspace workspace;
    detail::refineMatchPoses(featuremap, {tmpl}, matches, workspace);

    const Match& refined = matches.front();
    REQUIRE(refined.scale == sceneScale);
    REQUIRE(allClose(refined.scaleCenter, outlineCenter));
    REQUIRE(refined.score < unrefinedScore);
    REQUIRE(rotationAngle(refined.transform) == Catch::Approx(0.6f * degrees).margin(0.1f * degrees));
    const Mat22 rotation = refined.transform.block<2, 2>(0, 0);
    REQUIRE(allClose(rotation * rotation.transpose(), Mat22::Identity(), 0.f, 1e-5f));
    REQUIRE(refined.score == Catch::Approx(directScore(featuremap, tmpl, refined)).margin(1e-4));
}

TEST_CASE("Pose refinement keeps the rotation on a DT3 map")
{
    const LineArray tmpl = tests::createLines(8, 12);
    const Mat23 scenePose{{1.f, 0.f, 0.4f}, {0.f, 1.f, -0.3f}};
    const FeatureMap featuremap = buildCpuFeaturemap(
            transform(tmpl, scenePose), Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const Mat23 initialPose = tests::makeRotationAbout(1.f * degrees, Point2{0.f, 0.f}, Point2{0.f, 0.f});

    std::vector<Match> matches;
    matches.emplace_back(0, 0.f, initialPose);
    const float unrefinedScore = directScore(featuremap, tmpl, matches.front());
    detail::PoseRefinementWorkspace workspace;
    detail::refineMatchPoses(featuremap, {tmpl}, matches, workspace);

    REQUIRE(matches.front().score <= unrefinedScore);
    REQUIRE(matches.front().transform.block<2, 2>(0, 0) == initialPose.block<2, 2>(0, 0));
}
