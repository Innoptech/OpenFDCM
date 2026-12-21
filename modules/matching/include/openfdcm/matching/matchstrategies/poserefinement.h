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

#ifndef OPENFDCM_POSEREFINEMENT_H
#define OPENFDCM_POSEREFINEMENT_H
#include <cstddef>
#include <vector>
#include "openfdcm/matching/featuremap.h"
#include "openfdcm/matching/matchstrategy.h"

namespace openfdcm::matching::detail
{
    /// One pose under local refinement: an image-plane similarity and its score.
    struct RefinedPose
    {
        std::size_t matchIndex{};
        core::Mat23 imageTransform{};
        float score{};
        /// Rotation centre in template coordinates (centre of the template's bounding box).
        core::Point2 templatePivot{0.f, 0.f};
        /// Largest image-plane distance from the pivot to a template endpoint, in pixels.
        float rimRadius{};
    };

    /// Reusable host storage for refineMatchPoses(). It carries no state between
    /// calls: every call overwrites it, so reuse only saves allocations.
    struct PoseRefinementWorkspace
    {
        // One entry per evaluated template: a pose at one rotation, with the
        // translations to score it at, its transform and the pose it belongs to.
        std::vector<core::LineArray> candidateTemplates;
        std::vector<std::vector<core::Point2>> candidateTranslations;
        std::vector<core::Mat23> candidateTransforms;
        std::vector<std::size_t> candidateOwners;
        std::vector<std::size_t> rankedIndices;
        std::vector<RefinedPose> poses;
    };

    /**
     * @brief Rescore all matches with evaluate(), then refine the best few poses
     *
     * The best matches receive a deterministic pattern search over image-plane
     * translation and in-plane rotation. Each level evaluates, in one batch, the
     * 3x3 translation neighbourhood combined with a rotation of {-step, 0, +step}
     * about the template centre, and moves to the best strictly improving
     * neighbour; steps halve between levels. A refined score is therefore never
     * worse than the rescored one, and is evaluate() at the returned transform up
     * to the rounding of a sub-pixel translation.
     *
     * The rotation step is an arc length at the template rim, so that a rotation
     * neighbour displaces the template by a set number of pixels, as a translation
     * neighbour does, whatever the template size. Scale is preserved. Rotation is refined only on
     * maps for which refinesRotation() holds; others keep the translation-only
     * search, because their score is not a continuous function of rotation.
     *
     * @param featuremap The feature map; only evaluate() and minmaxTranslation() are used
     * @param templates The templates indexed by Match::tmplIdx
     * @param matches The matches to rescore and refine in place (order is preserved)
     * @param workspace Scratch storage, typically owned by the match strategy
     */
    void refineMatchPoses(
            const FeatureMap& featuremap,
            const std::vector<core::LineArray>& templates,
            std::vector<Match>& matches,
            PoseRefinementWorkspace& workspace);
}

#endif //OPENFDCM_POSEREFINEMENT_H
