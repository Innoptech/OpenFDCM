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

#include "openfdcm/matching/featuremaps/dt3cpu.h"

namespace openfdcm::matching
{
    namespace detail {
        std::array<float, 2>
        minmaxTranslation(const core::LineArray& tmpl, core::Point2 const& align_vec, core::Size const& featuresize,
                          core::Point2 const& extraTranslation)
        {
            if (core::allClose(align_vec, core::Point2{0,0}))
                return {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
            Eigen::Array<float,2,1> size = featuresize.cast<float>();
            auto [min_point, max_point] = core::minmaxPoint(tmpl);
            min_point += extraTranslation;
            max_point += extraTranslation;

            if (((size - 1 - max_point.array() ) < 0).any())
                return {NAN, NAN};
            if ((min_point.array() < 0).any())
                return {NAN, NAN};

            // Evaluate intersection of the four image boundaries for two lines
            // The reason is that align_vec can be negative or positive
            Eigen::Array<float,2,4> multipliers{};
            multipliers.block<2,1>(0,0) = - max_point;
            multipliers.block<2,1>(0,1) = - min_point;
            multipliers.block<2,1>(0,2) = (size - max_point.array() - 1.f);
            multipliers.block<2,1>(0,3) = (size - min_point.array() - 1.f);
            multipliers.colwise() /= align_vec.array();
            Eigen::Array<bool,2,4> const multiplier_sign = Eigen::Array<bool, 2,4>::NullaryExpr(
                    [&multipliers](Eigen::Index row, Eigen::Index col) {return std::signbit(multipliers(row, col));});

            Eigen::Array<float,2,4> const pos_coeffs = (multiplier_sign)
                    .select(std::numeric_limits<float>::infinity(), multipliers);
            Eigen::Array<float,2,4> const neg_coeffs = (multiplier_sign)
                    .select(multipliers, -std::numeric_limits<float>::infinity());

            // extremum_coeffs:
            // | negative_x, negative_y |
            // | positive_x, positive_y |
            Eigen::Array<float,2,2> extremum_coeffs{
                    {neg_coeffs.row(0).maxCoeff<Eigen::PropagateNaN>(), neg_coeffs.row(1).maxCoeff<Eigen::PropagateNaN>()},
                    {pos_coeffs.row(0).minCoeff<Eigen::PropagateNaN>(), pos_coeffs.row(1).minCoeff<Eigen::PropagateNaN>()}
            };

            if (extremum_coeffs.allFinite())
                return {extremum_coeffs.row(0).maxCoeff(), extremum_coeffs.row(1).minCoeff()};
            if (extremum_coeffs.col(0).allFinite())
                return {extremum_coeffs(0,0), extremum_coeffs(1,0)};
            return {extremum_coeffs(0,1), extremum_coeffs(1,1)};
        }

        void propagateOrientation(Dt3CpuMap<float> &featuremap, float coeff, BS::thread_pool* pool) {
            if (featuremap.empty())
                return;

            std::vector<float> angles;
            std::vector<core::RawImage<float>*> features;
            angles.reserve(featuremap.size());
            features.reserve(featuremap.size());
            for (auto &item: featuremap) {
                angles.push_back(item.first);
                features.push_back(&item.second);
            }

            struct PropagationStep {
                int source;
                int destination;
                float scaledAngle;
            };

            // Each pixel is independent in orientation space. Recording the steps once
            // avoids repeated map lookups and lets each worker keep a column strip hot.
            std::vector<PropagationStep> steps;
            steps.reserve(4 * featuremap.size());
            const int m = static_cast<int>(featuremap.size());
            const int one_and_a_half_cycle_forward = static_cast<int>(std::ceil(1.5 * m));
            const int one_and_a_half_cycle_backward = -static_cast<int>(std::floor(1.5 * m));

            auto recordSteps = [&](int start, int end, int step) {
                for (int c = start; c != end; c += step) {
                    const int c1 = (m + ((c - step) % m)) % m;
                    const int c2 = (m + (c % m)) % m;
                    const float h = std::abs(angles[c1] - angles[c2]);
                    const float min_h = std::min(h, std::abs(h - M_PIf));
                    steps.push_back({c1, c2, coeff * min_h});
                }
            };
            recordSteps(0, one_and_a_half_cycle_forward, 1);
            recordSteps(m, one_and_a_half_cycle_backward, -1);

            const Eigen::Index rows = features.front()->rows();
            auto propagateColumns = [&](Eigen::Index first, Eigen::Index last) {
                const Eigen::Index count = last - first;
                for (const auto& step : steps) {
                    auto destination = features[step.destination]->block(0, first, rows, count);
                    destination = destination.min(
                            features[step.source]->block(0, first, rows, count) + step.scaledAngle);
                }
            };

            if (pool && features.front()->cols() > 0) {
                pool->submit_blocks(Eigen::Index{0}, features.front()->cols(), propagateColumns,
                                    4 * pool->get_thread_count()).get();
            } else {
                propagateColumns(0, features.front()->cols());
            }
        }

        void propagateOrientation(Dt3CpuMap<float> &featuremap, float coeff) noexcept {
            propagateOrientation(featuremap, coeff, nullptr);
        }

        SceneShift getSceneCenteredTranslation(core::LineArray const &scene, float scene_padding) noexcept {
            auto const &[min_point, max_point] = core::minmaxPoint(scene);
            core::Point2 const distanceminmax = max_point - min_point;
            float const corrected_ratio = std::max(1.f, scene_padding);
            core::Point2 const required_max = corrected_ratio * distanceminmax.maxCoeff() * core::Point2{1.f, 1.f};
            core::Point2 const center_diff = required_max / 2.f - (max_point + min_point) / 2.f;
            return {center_diff, (required_max.array() + 1.f).ceil().cast<size_t>()};
        }
    } // namespace detail

    template<>
    std::array<float, 2>
    minmaxTranslation(const Dt3Cpu& featuremap, const core::LineArray& tmpl, core::Point2 const& align_vec)
    {
        return detail::minmaxTranslation(tmpl, align_vec, featuremap.getFeatureSize(), featuremap.getSceneTranslation());
    }

    namespace
    {
        [[nodiscard]] float sampleBilinear(
                const core::RawImage<float>& feature, const core::Point2& point) noexcept
        {
            const auto x = static_cast<Eigen::Index>(std::floor(point.x()));
            const auto y = static_cast<Eigen::Index>(std::floor(point.y()));
            const float xWeight = point.x() - static_cast<float>(x);
            const float yWeight = point.y() - static_cast<float>(y);
            if (xWeight == 0.f && yWeight == 0.f)
                return feature(y, x);

            const Eigen::Index nextX = std::min(x + 1, feature.cols() - 1);
            const Eigen::Index nextY = std::min(y + 1, feature.rows() - 1);
            const float top = (1.f - xWeight) * feature(y, x) + xWeight * feature(y, nextX);
            const float bottom = (1.f - xWeight) * feature(nextY, x) + xWeight * feature(nextY, nextX);
            return (1.f - yWeight) * top + yWeight * bottom;
        }

        /// True when both endpoints of a line can be sampled inside the feature image.
        /// Candidates outside the map are rejected instead of reading out of bounds:
        /// the refinement rescores every match, including ones the search placed
        /// partly outside the feature image.
        [[nodiscard]] bool insideFeatureImage(
                const core::RawImage<float>& feature, const core::Point2& point) noexcept
        {
            return point.x() >= 0.f && point.y() >= 0.f
                && point.x() < static_cast<float>(feature.cols())
                && point.y() < static_cast<float>(feature.rows());
        }

        template<bool Bilinear>
        [[nodiscard]] float sampleFeature(
                const core::RawImage<float>& feature, const core::Point2& point) noexcept
        {
            if constexpr (Bilinear)
                return sampleBilinear(feature, point);

            const Eigen::Matrix<int, 2, 1> integerPoint = point.cast<int>();
            return feature(integerPoint.y(), integerPoint.x());
        }

        template<bool Bilinear>
        std::vector<std::vector<float>> evaluateImpl(
                const Dt3Cpu& featuremap, const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations)
        {
            const auto& dt3map = featuremap.getDt3Map();
            std::vector<std::vector<float>> scores(templates.size());
            for (size_t tmpl_idx = 0; tmpl_idx < templates.size(); ++tmpl_idx)
            {
                const auto& tmpl = templates[tmpl_idx];
                const auto& tmpl_translations = translations[tmpl_idx];
                scores[tmpl_idx].reserve(tmpl_translations.size());

                std::vector<Dt3CpuMap<float>::const_iterator> line_orientation_it(tmpl.cols());
                for (long i = 0; i < tmpl.cols(); ++i)
                {
                    const core::Line& line = core::getLine(tmpl, i);
                    line_orientation_it[i] = detail::closestOrientation(dt3map, line);
                }

                for (const auto& translation : tmpl_translations)
                {
                    const core::LineArray& translatedTmpl = core::translate(
                            tmpl, featuremap.getSceneTranslation() + translation);
                    Eigen::VectorXf score_per_line(translatedTmpl.cols());
                    bool candidateInside{true};
                    for (long i = 0; i < translatedTmpl.cols(); ++i)
                    {
                        const core::Line& line = core::getLine(translatedTmpl, i);
                        const auto& feature = line_orientation_it[i]->second;
                        if (!insideFeatureImage(feature, core::p1(line))
                            || !insideFeatureImage(feature, core::p2(line))) {
                            candidateInside = false;
                            break;
                        }
                        const float lookup_p1 = sampleFeature<Bilinear>(feature, core::p1(line));
                        const float lookup_p2 = sampleFeature<Bilinear>(feature, core::p2(line));
                        score_per_line(i) = std::abs(lookup_p1 - lookup_p2);
                    }
                    scores[tmpl_idx].emplace_back(
                            candidateInside ? score_per_line.sum()
                                            : std::numeric_limits<float>::max());
                }
            }
            return scores;
        }
    }

    template<>
    std::vector<std::vector<float>> evaluate(
            const Dt3Cpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return evaluateImpl<true>(featuremap, templates, translations);
    }

    template<>
    std::vector<std::vector<float>> evaluateInteger(
            const Dt3Cpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return evaluateImpl<false>(featuremap, templates, translations);
    }

}