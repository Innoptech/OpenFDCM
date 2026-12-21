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

#include "openfdcm/matching/matchstrategies/poserefinement.h"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace openfdcm::core;

namespace openfdcm::matching::detail
{
    namespace
    {
        // Coarse hypothesis generation stays on the integer evaluator. Only the
        // best returned poses receive this bounded, five-level local refinement.
        // A search returns several hypotheses per object instance and scenes hold
        // many instances: refining too few matches leaves most instances unrefined
        // and ranks them against refined ones on scores that are not comparable.
        constexpr std::size_t refinedMatchCount = 32;
        constexpr int refinementLevelCount = 5;
        constexpr float initialTranslationStep = 0.5f;
        // Arc, in pixels, by which a first-level rotation step moves the template
        // rim. Line search places a template within a pixel, whereas line-pair
        // alignment leaves about a degree of in-plane error, which is more than a
        // pixel at the rim of a typical template: rotation starts coarser.
        constexpr float initialRotationArc = 1.f;
        // Bound the angular step for small templates, whose rim barely moves.
        constexpr float maximumRotationStep = 2.f * static_cast<float>(M_PI) / 180.f;

        /// Displacements, in pixels, of the neighbours of one refinement level.
        struct RefinementStep
        {
            float translation;
            float rimArc;

            [[nodiscard]] RefinementStep halved() const noexcept
            {
                return {translation / 2.f, rimArc / 2.f};
            }
        };

        [[nodiscard]] bool isInsideFeatureMap(const FeatureMap& featuremap, const LineArray& tmpl)
        {
            const auto [minimum, maximum] = minmaxTranslation(featuremap, tmpl, Point2{1.f, 0.f});
            return std::isfinite(minimum) && std::isfinite(maximum);
        }

        [[nodiscard]] Point2 boundingBoxCenter(const LineArray& tmpl) noexcept
        {
            const auto points = tmpl.reshaped(2, tmpl.cols() * 2);
            return (points.rowwise().minCoeff() + points.rowwise().maxCoeff()) / 2.f;
        }

        [[nodiscard]] float largestDistanceTo(const Point2& point, const LineArray& tmpl) noexcept
        {
            const auto points = tmpl.reshaped(2, tmpl.cols() * 2);
            return (points.colwise() - point).colwise().norm().maxCoeff();
        }

        [[nodiscard]] RefinedPose makeRefinedPose(
                const std::size_t matchIndex, const Match& match, const LineArray& tmpl)
        {
            RefinedPose pose{matchIndex, match.imageTransform(), match.score};
            if (tmpl.cols() == 0)
                return pose;

            pose.templatePivot = boundingBoxCenter(tmpl);
            const float imageScale = pose.imageTransform.block<2, 1>(0, 0).norm();
            pose.rimRadius = imageScale * largestDistanceTo(pose.templatePivot, tmpl);
            return pose;
        }

        [[nodiscard]] float rotationStep(const RefinedPose& pose, const float rimArc) noexcept
        {
            return pose.rimRadius > 0.f
                    ? std::min(rimArc / pose.rimRadius, maximumRotationStep)
                    : 0.f;
        }

        /// Rotate a pose about its template pivot, then translate it, in the image plane.
        [[nodiscard]] Mat23 moveInImagePlane(
                const RefinedPose& pose, const float angle, const Point2& translation) noexcept
        {
            const Mat22 rotation{{std::cos(angle), -std::sin(angle)},
                                 {std::sin(angle), std::cos(angle)}};
            const Mat22 linear = pose.imageTransform.block<2, 2>(0, 0);
            const Point2 imagePivot = linear * pose.templatePivot + pose.imageTransform.block<2, 1>(0, 2);

            Mat23 moved{};
            moved.block<2, 2>(0, 0) = rotation * linear;
            // The pivot stays fixed under the rotation and moves by the translation.
            moved.block<2, 1>(0, 2) = imagePivot + translation
                    - moved.block<2, 2>(0, 0) * pose.templatePivot;
            return moved;
        }

        void rescoreMatches(
                const FeatureMap& featuremap,
                const std::vector<LineArray>& templates,
                std::vector<Match>& matches,
                PoseRefinementWorkspace& workspace)
        {
            workspace.candidateTemplates.clear();
            workspace.candidateTranslations.clear();
            workspace.candidateTemplates.reserve(matches.size());
            workspace.candidateTranslations.reserve(matches.size());
            for (const Match& match : matches)
            {
                workspace.candidateTemplates.push_back(
                        transform(templates[match.tmplIdx], match.imageTransform()));
                workspace.candidateTranslations.push_back({Point2{0.f, 0.f}});
            }

            const auto scores = evaluate(
                    featuremap, workspace.candidateTemplates, workspace.candidateTranslations);
            for (std::size_t index = 0; index < matches.size(); ++index)
                matches[index].score = scores[index][0];
        }

        void selectBestPoses(
                const std::vector<LineArray>& templates,
                const std::vector<Match>& matches,
                PoseRefinementWorkspace& workspace)
        {
            workspace.rankedIndices.resize(matches.size());
            std::iota(workspace.rankedIndices.begin(), workspace.rankedIndices.end(), 0);
            std::stable_sort(
                    workspace.rankedIndices.begin(), workspace.rankedIndices.end(),
                    [&](const std::size_t lhs, const std::size_t rhs) {
                        return matches[lhs].score < matches[rhs].score;
                    });
            workspace.rankedIndices.resize(std::min(refinedMatchCount, matches.size()));

            workspace.poses.clear();
            for (const std::size_t index : workspace.rankedIndices)
                workspace.poses.push_back(
                        makeRefinedPose(index, matches[index], templates[matches[index].tmplIdx]));
        }

        /// The translations of the 3x3 neighbourhood that keep a template inside the map.
        [[nodiscard]] std::vector<Point2> neighborTranslations(
                const FeatureMap& featuremap,
                const LineArray& rotatedTemplate,
                const float translationStep,
                const bool includeCenter)
        {
            std::vector<Point2> translations;
            translations.reserve(9);
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x)
                {
                    if (x == 0 && y == 0 && !includeCenter)
                        continue;
                    const Point2 translation{x * translationStep, y * translationStep};
                    if (isInsideFeatureMap(featuremap, translate(rotatedTemplate, translation)))
                        translations.push_back(translation);
                }
            return translations;
        }

        /// Append the neighbours of a pose that share one rotation as a single
        /// template with its translations: evaluate() renders a template once
        /// for all of its translations, which is what keeps a level cheap.
        void appendRotationGroup(
                const FeatureMap& featuremap,
                const LineArray& tmpl,
                const Mat23& rotatedTransform,
                const float translationStep,
                const bool includeCenter,
                const std::size_t owner,
                PoseRefinementWorkspace& workspace)
        {
            LineArray rotatedTemplate = transform(tmpl, rotatedTransform);
            auto translations = neighborTranslations(
                    featuremap, rotatedTemplate, translationStep, includeCenter);
            if (translations.empty())
                return;

            workspace.candidateTemplates.push_back(std::move(rotatedTemplate));
            workspace.candidateTranslations.push_back(std::move(translations));
            workspace.candidateTransforms.push_back(rotatedTransform);
            workspace.candidateOwners.push_back(owner);
        }

        void generateNeighbors(
                const FeatureMap& featuremap,
                const std::vector<LineArray>& templates,
                const std::vector<Match>& matches,
                const RefinementStep& step,
                const bool refineRotation,
                PoseRefinementWorkspace& workspace)
        {
            workspace.candidateTemplates.clear();
            workspace.candidateTranslations.clear();
            workspace.candidateTransforms.clear();
            workspace.candidateOwners.clear();
            for (std::size_t owner = 0; owner < workspace.poses.size(); ++owner)
            {
                const RefinedPose& pose = workspace.poses[owner];
                const LineArray& tmpl = templates[matches[pose.matchIndex].tmplIdx];
                const float angleStep = rotationStep(pose, step.rimArc);
                const int rotationReach = refineRotation && angleStep > 0.f ? 1 : 0;
                for (int turn = -rotationReach; turn <= rotationReach; ++turn)
                    appendRotationGroup(
                            featuremap, tmpl,
                            moveInImagePlane(pose, turn * angleStep, Point2{0.f, 0.f}),
                            step.translation, turn != 0, owner, workspace);
            }
        }

        void acceptImprovingNeighbors(
                const std::vector<std::vector<float>>& scores,
                PoseRefinementWorkspace& workspace)
        {
            // Neighbours of one level were all generated from the level's starting
            // pose, so a pose may move to each better neighbour as it is met.
            for (std::size_t group = 0; group < workspace.candidateOwners.size(); ++group)
            {
                RefinedPose& pose = workspace.poses[workspace.candidateOwners[group]];
                const auto& translations = workspace.candidateTranslations[group];
                for (std::size_t neighbor = 0; neighbor < translations.size(); ++neighbor)
                    if (scores[group][neighbor] < pose.score)
                    {
                        pose.score = scores[group][neighbor];
                        pose.imageTransform = combine(
                                translations[neighbor], workspace.candidateTransforms[group]);
                    }
            }
        }

        void storeRefinedPoses(const PoseRefinementWorkspace& workspace, std::vector<Match>& matches)
        {
            for (const RefinedPose& pose : workspace.poses)
            {
                Match& match = matches[pose.matchIndex];
                match.setImageTransform(pose.imageTransform, match.scale, match.scaleCenter);
                match.score = pose.score;
            }
        }
    }

    void refineMatchPoses(
            const FeatureMap& featuremap,
            const std::vector<LineArray>& templates,
            std::vector<Match>& matches,
            PoseRefinementWorkspace& workspace)
    {
        if (matches.empty())
            return;

        rescoreMatches(featuremap, templates, matches, workspace);
        selectBestPoses(templates, matches, workspace);

        const bool refineRotation = refinesRotation(featuremap);
        RefinementStep step{initialTranslationStep, initialRotationArc};
        for (int level = 0; level < refinementLevelCount; ++level, step = step.halved())
        {
            generateNeighbors(featuremap, templates, matches, step, refineRotation, workspace);
            if (workspace.candidateTemplates.empty())
                continue;
            const auto scores = evaluate(
                    featuremap, workspace.candidateTemplates, workspace.candidateTranslations);
            acceptImprovingNeighbors(scores, workspace);
        }

        storeRefinedPoses(workspace, matches);
    }
}
