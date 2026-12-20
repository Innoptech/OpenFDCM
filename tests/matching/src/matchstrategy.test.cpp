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
#include "test-utils/utils.h"
#include "openfdcm/matching/matchstrategies/defaultmatch.h"
#include "openfdcm/matching/searchstrategies/defaultsearch.h"
#include "openfdcm/matching/searchstrategies/concentricrange.h"
#include "openfdcm/matching/optimizestrategies/defaultoptimize.h"
#include "openfdcm/matching/featuremaps/dt3cpu.h"

using namespace openfdcm::core;
using namespace openfdcm::matching;


void run_test(float scene_ratio, BS::concurrency_t num_threads) {
    size_t const max_tmpl_lines{3}, max_scene_lines{3};
    size_t const depth{30};
    float const scene_padding{2.2f};
    float const coeff{5.f};

    auto threadpool = std::make_shared<BS::thread_pool>(num_threads);

    DefaultSearch searchStrategy{max_tmpl_lines, max_scene_lines};
    DefaultOptimize optimizerStrategy{threadpool};
    DefaultMatch matcher{};
    size_t const numberOfLines{10};
    size_t const lineLength{10};
    LineArray tmpl = tests::createLines(numberOfLines, lineLength);

    // Test for rotation
    {
        Mat23 scene_transform{{-1, 0, lineLength}, {0, -1, lineLength}};
        LineArray scene = transform(tmpl, scene_transform);
        const Dt3Cpu& featuremap = buildCpuFeaturemap(scene, Dt3CpuParameters{depth, coeff, scene_padding}, threadpool);
        auto matches = search(matcher, searchStrategy, optimizerStrategy, featuremap, {tmpl}, scene);
        sortMatches(matches);
        
        Mat22 best_match_rotation = matches[0].transform.block<2, 2>(0, 0);
        Point2 best_match_translation = matches[0].transform.block<2, 1>(0, 2);

        REQUIRE(matches.size() < std::min(max_tmpl_lines, numberOfLines) * std::min(numberOfLines, max_scene_lines) * 2);
        REQUIRE_FALSE(matches.empty());
        REQUIRE(allClose(scene_transform.block<2, 2>(0, 0), best_match_rotation, 1e-5));
        REQUIRE(allClose(scene_transform.block<2, 1>(0, 2), best_match_translation, 1e0 * 1 / scene_ratio));
        REQUIRE(matches[0].tmplIdx == 0);
    }

    // Test for translation
    {
        Mat23 scene_transform{{1, 0, 0}, {0, 1, 0}};
        LineArray scene = transform(tmpl, scene_transform);
        const Dt3Cpu& featuremap = buildCpuFeaturemap(scene, Dt3CpuParameters{depth, coeff, scene_padding}, threadpool);
        auto matches = search(matcher, searchStrategy, optimizerStrategy, featuremap, {tmpl}, scene);
        std::sort(std::begin(matches), std::end(matches));
        Mat22 best_match_rotation = matches[0].transform.block<2, 2>(0, 0);
        Point2 best_match_translation = matches[0].transform.block<2, 1>(0, 2);

        REQUIRE(matches.size() < max_tmpl_lines * max_scene_lines * 2);
        REQUIRE_FALSE(matches.empty());
        REQUIRE(allClose(scene_transform.block<2, 2>(0, 0), best_match_rotation, 1e-5));
        REQUIRE(allClose(scene_transform.block<2, 1>(0, 2), best_match_translation, 1e0 * 1 / scene_ratio));
        REQUIRE(matches[0].tmplIdx == 0);
    }

    // Test for empty scene
    {
        LineArray scene(4, 0);
        const Dt3Cpu& featuremap = buildCpuFeaturemap(scene, Dt3CpuParameters{depth, coeff, scene_padding}, threadpool);
        auto matches = search(matcher, searchStrategy, optimizerStrategy, featuremap, {tmpl}, scene);
        std::sort(std::begin(matches), std::end(matches));
        REQUIRE(matches.empty());
    }

    // Test for empty template
    {
        std::vector<LineArray> templates;
        LineArray scene = tmpl;
        const Dt3Cpu& featuremap = buildCpuFeaturemap(scene, Dt3CpuParameters{depth, coeff, scene_padding}, threadpool);
        auto matches = search(matcher, searchStrategy, optimizerStrategy, featuremap, templates, scene);
        std::sort(std::begin(matches), std::end(matches));
        REQUIRE(matches.empty());
    }

    // Test for template with empty line
    {
        std::vector<LineArray> templates{LineArray(4, 0)};
        LineArray scene = tmpl;
        const Dt3Cpu& featuremap = buildCpuFeaturemap(scene, Dt3CpuParameters{depth, coeff, scene_padding}, threadpool);
        auto matches = search(matcher, searchStrategy, optimizerStrategy, featuremap, templates, scene);
        std::sort(std::begin(matches), std::end(matches));
        REQUIRE(matches.empty());
    }
}

TEST_CASE("DefaultMatch") {
    run_test(1.0f, 1);
    run_test(1.0f, 2);
}

TEST_CASE("Scale down scene") {
    run_test(0.3f, 1);
    run_test(0.3f, 2);
}

TEST_CASE("Consensus hypotheses require multiple supporting lines")
{
    const LineArray tmpl{
            {0, 0},
            {0, 0},
            {10, 0},
            {0, 10}};
    const Mat23 sceneTransform{{0, -1, 30}, {1, 0, 20}};
    const LineArray completeScene = transform(tmpl, sceneTransform);
    const LineArray loneSceneLine = completeScene(Eigen::all, {0});
    const Dt3CpuParameters parameters{30, 5.f, 2.2f};
    const DefaultMatch matcher;
    const DefaultSearch searcher{2, 5};
    const DefaultOptimize optimizer{1};

    const Dt3Cpu loneFeatureMap = buildCpuFeaturemap(loneSceneLine, parameters, nullptr);
    REQUIRE(search(matcher, searcher, optimizer, loneFeatureMap, {tmpl}, loneSceneLine).empty());

    const Dt3Cpu featureMap = buildCpuFeaturemap(completeScene, parameters, nullptr);
    auto matches = search(matcher, searcher, optimizer, featureMap, {tmpl}, completeScene);
    REQUIRE_FALSE(matches.empty());
    sortMatches(matches);
    REQUIRE(allClose(matches.front().transform, sceneTransform, 1e-5, 1e-3));
}

TEST_CASE("Consensus hypotheses are deterministic and scores equal direct DT3 evaluation")
{
    const LineArray tmpl = tests::createLines(8, 12);
    const Mat23 sceneTransform{{0.8f, -0.6f, 17}, {0.6f, 0.8f, -9}};
    const LineArray scene = transform(tmpl, sceneTransform);
    const Dt3Cpu featureMap = buildCpuFeaturemap(scene, Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const DefaultMatch matcher;
    const DefaultSearch searcher{3, 5};
    const DefaultOptimize optimizer{1};

    const auto first = search(matcher, searcher, optimizer, featureMap, {tmpl}, scene);
    const auto second = search(matcher, searcher, optimizer, featureMap, {tmpl}, scene);
    REQUIRE(first.size() == second.size());
    REQUIRE_FALSE(first.empty());

    for (std::size_t index = 0; index < first.size(); ++index)
    {
        REQUIRE(first[index].tmplIdx == second[index].tmplIdx);
        REQUIRE(first[index].score == second[index].score);
        REQUIRE(first[index].transform == second[index].transform);

        const LineArray evaluatedTemplate = transform(tmpl, first[index].transform);
        const float directScore = evaluate(
                featureMap, {evaluatedTemplate}, {{{0.f, 0.f}}}).at(0).at(0);
        REQUIRE(first[index].score == Catch::Approx(directScore).margin(1e-4));
    }
}

TEST_CASE("Concentric search recovers a scaled scene while returning a rigid pose")
{
    const LineArray tmpl = tests::createLines(8, 12);
    constexpr float sceneScale = 1.1f;
    const Mat22 rotation{{0.8f, -0.6f}, {0.6f, 0.8f}};
    Mat23 sceneTransform{};
    sceneTransform.block<2, 2>(0, 0) = sceneScale * rotation;
    sceneTransform.block<2, 1>(0, 2) = Point2{17.f, -9.f};
    const LineArray scene = transform(tmpl, sceneTransform);
    const Dt3Cpu featureMap = buildCpuFeaturemap(scene, Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const DefaultMatch matcher;
    const ConcentricRangeStrategy searcher{
            3, 5, {0.f, 0.f}, 0.f, std::numeric_limits<float>::infinity(), {0.75f, 1.25f}};
    const DefaultOptimize optimizer{1};
    const auto combinations = establishSearchStrategy(searcher, tmpl, scene);

    auto matches = search(matcher, searcher, optimizer, featureMap, {tmpl}, scene);
    REQUIRE_FALSE(matches.empty());
    REQUIRE_FALSE(combinations.empty());
    for (const auto& combination : combinations)
        REQUIRE(combination.getScale() == Catch::Approx(sceneScale).margin(1e-5));
    sortMatches(matches);
    REQUIRE(std::any_of(matches.begin(), matches.end(),
                        [](const Match& match) { return match.scale == 1.f; }));
    const auto scaled = std::find_if(matches.begin(), matches.end(),
                                     [](const Match& match) { return match.scale > 1.05f; });
    REQUIRE(scaled != matches.end());
    const Match& best = *scaled;
    REQUIRE(best.scale == Catch::Approx(sceneScale).margin(0.02));
    REQUIRE(allClose(best.transform.block<2, 2>(0, 0), rotation, 1e-5, 1e-5));
    REQUIRE(allClose(best.imageTransform(), sceneTransform, 0.f, 1.0f));

    const LineArray evaluatedTemplate = transform(tmpl, best.imageTransform());
    const float directScore = evaluate(
            featureMap, {evaluatedTemplate}, {{{0.f, 0.f}}}).at(0).at(0);
    REQUIRE(best.score == Catch::Approx(directScore).margin(1e-4));
}

TEST_CASE("Multi-view concentric search retains the rigid legacy path")
{
    const LineArray tmpl = tests::createLines(8, 12);
    const Mat23 sceneTransform{{0.88f, -0.66f, 17.f}, {0.66f, 0.88f, -9.f}};
    const LineArray scene = transform(tmpl, sceneTransform);
    const Dt3Cpu featureMap = buildCpuFeaturemap(scene, Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const DefaultMatch matcher;
    const DefaultOptimize optimizer{1};
    const ConcentricRangeStrategy withScaleRange{
            3, 5, {0.f, 0.f}, 0.f, std::numeric_limits<float>::infinity(), {0.75f, 1.25f}};
    const ConcentricRangeStrategy rigidOnly{
            3, 5, {0.f, 0.f}, 0.f, std::numeric_limits<float>::infinity(), {1.f, 1.f}};
    const std::vector<LineArray> templates{tmpl, tmpl};

    const auto scaledRangeMatches = search(
            matcher, withScaleRange, optimizer, featureMap, templates, scene);
    const auto rigidMatches = search(matcher, rigidOnly, optimizer, featureMap, templates, scene);
    REQUIRE(scaledRangeMatches.size() == rigidMatches.size());
    for (std::size_t index = 0; index < rigidMatches.size(); ++index) {
        REQUIRE(scaledRangeMatches[index].scale == 1.f);
        REQUIRE(scaledRangeMatches[index].score == rigidMatches[index].score);
        REQUIRE(scaledRangeMatches[index].transform == rigidMatches[index].transform);
    }
}

TEST_CASE("Local pose refinement is deterministic and non-regressing")
{
    const LineArray tmpl = tests::createLines(8, 12);
    const Mat23 sceneTransform{{1.f, 0.f, 0.4f}, {0.f, 1.f, -0.3f}};
    const LineArray scene = transform(tmpl, sceneTransform);
    const FeatureMap featureMap = buildCpuFeaturemap(
            scene, Dt3CpuParameters{30, 5.f, 2.2f}, nullptr);
    const Mat23 initialTransform{{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}};
    const LineArray initialTemplate = transform(tmpl, initialTransform);
    const float initialScore = evaluate(
            featureMap, {initialTemplate}, {{{0.f, 0.f}}}).at(0).at(0);

    std::vector<Match> first;
    first.emplace_back(0, initialScore, initialTransform);
    std::vector<Match> second = first;
    detail::PoseRefinementWorkspace workspace;
    detail::refineMatchPoses(featureMap, {tmpl}, first, workspace);
    detail::refineMatchPoses(featureMap, {tmpl}, second, workspace);

    REQUIRE(first.front().score < initialScore);
    REQUIRE(first.front().score == second.front().score);
    REQUIRE(first.front().transform == second.front().transform);
    const LineArray refinedTemplate = transform(tmpl, first.front().transform);
    const float directScore = evaluate(
            featureMap, {refinedTemplate}, {{{0.f, 0.f}}}).at(0).at(0);
    REQUIRE(first.front().score == Catch::Approx(directScore).margin(1e-4));
}
