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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openfdcm/matching/featuremaps/dt3cpu.h"
#include "openfdcm/matching/featuremaps/edgemaskcpu.h"
#ifdef OPENFDCM_HAS_CUDA
#include "openfdcm/matching/featuremaps/dt3gpu.h"
#include "openfdcm/matching/featuremaps/edgemaskgpu.h"
#endif

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    using Clock = std::chrono::steady_clock;
    constexpr int measurementCount = 9;

    struct Statistics
    {
        double median;
        double minimum;
        double maximum;
    };

    LineArray makeEllipse(
            const Point2& center, const Point2& radii, int segmentCount, float phase = 0.f)
    {
        LineArray ellipse{4, segmentCount};
        for (int segment = 0; segment < segmentCount; ++segment)
        {
            const float firstAngle = phase + 2.f * M_PIf * static_cast<float>(segment) /
                                             static_cast<float>(segmentCount);
            const float lastAngle = phase + 2.f * M_PIf * static_cast<float>(segment + 1) /
                                            static_cast<float>(segmentCount);
            const Point2 first = center + radii.cwiseProduct(
                    Point2{std::cos(firstAngle), std::sin(firstAngle)});
            const Point2 last = center + radii.cwiseProduct(
                    Point2{std::cos(lastAngle), std::sin(lastAngle)});
            ellipse(0, segment) = first.x();
            ellipse(1, segment) = first.y();
            ellipse(2, segment) = last.x();
            ellipse(3, segment) = last.y();
        }
        return ellipse;
    }

    LineArray concatenate(const std::vector<LineArray>& arrays)
    {
        Eigen::Index columnCount = 0;
        for (const auto& array : arrays)
            columnCount += array.cols();
        LineArray result{4, columnCount};
        Eigen::Index offset = 0;
        for (const auto& array : arrays)
        {
            result.middleCols(offset, array.cols()) = array;
            offset += array.cols();
        }
        return result;
    }

    LineArray makeRealisticScene()
    {
        std::vector<LineArray> shapes;
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 4; ++column)
            {
                const Point2 center{80.f + 155.f * column, 85.f + 150.f * row};
                const Point2 radii{28.f + 5.f * column, 24.f + 7.f * row};
                shapes.push_back(makeEllipse(center, radii, 48, 0.07f * (row + column)));
            }
        for (int index = 0; index < 80; ++index)
        {
            const float x = 5.f + 625.f * (0.5f + 0.49f * std::sin(1.71f * index));
            const float y = 5.f + 465.f * (0.5f + 0.49f * std::cos(2.13f * index));
            const float angle = 0.37f * index;
            const float length = 4.f + static_cast<float>(index % 17);
            shapes.push_back(LineArray{{x}, {y},
                                       {x + length * std::cos(angle)},
                                       {y + length * std::sin(angle)}});
        }
        return concatenate(shapes);
    }

    RawImage<std::uint8_t> rasterizeMask(const LineArray& scene, int width, int height)
    {
        RawImage<std::uint8_t> mask = RawImage<std::uint8_t>::Zero(height, width);
        drawLines(mask, scene, std::uint8_t{1});
        return mask;
    }

    std::vector<std::vector<Point2>> makeTranslations()
    {
        std::vector<Point2> translations;
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x)
                translations.push_back({0.75f * (x - 7.5f), 0.75f * (y - 7.5f)});
        return {translations};
    }

    template<typename Function>
    Statistics measureEvaluation(Function&& function)
    {
        for (int warmup = 0; warmup < 2; ++warmup)
            function();
        std::vector<double> samples;
        samples.reserve(measurementCount);
        for (int measurement = 0; measurement < measurementCount; ++measurement)
        {
            const auto start = Clock::now();
            function();
            samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        std::sort(samples.begin(), samples.end());
        return {samples[samples.size() / 2], samples.front(), samples.back()};
    }

    template<typename Map, typename Builder>
    Statistics measureConstruction(Builder&& builder)
    {
        std::optional<Map> map;
        for (int warmup = 0; warmup < 2; ++warmup)
        {
            map.emplace(builder());
            map.reset();
        }
        std::vector<double> samples;
        samples.reserve(measurementCount);
        for (int measurement = 0; measurement < measurementCount; ++measurement)
        {
            const auto start = Clock::now();
            map.emplace(builder());
            samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            map.reset();
        }
        std::sort(samples.begin(), samples.end());
        return {samples[samples.size() / 2], samples.front(), samples.back()};
    }

    void printStatistics(const std::string& label, const Statistics& statistics)
    {
        std::cout << label << ',' << statistics.median << ',' << statistics.minimum << ','
                  << statistics.maximum << '\n';
    }
}

int main()
{
    constexpr int width = 640;
    constexpr int height = 480;
    const LineArray scene = makeRealisticScene();
    const auto mask = rasterizeMask(scene, width, height);
    const auto edgeCount = static_cast<std::size_t>((mask != 0).count());
    const LineArray evaluationTemplate = makeEllipse(Point2{80.f, 85.f}, Point2{28.f, 24.f}, 96);
    const auto translations = makeTranslations();
    const EdgeMaskParameters maskParameters{50.f, 0.5f};
    const Dt3CpuParameters dt3Parameters{};
    auto pool = std::make_shared<BS::thread_pool>(8);

    std::cout << "scene," << width << 'x' << height << ",edges," << edgeCount
              << ",lines," << scene.cols() << ",template_lines," << evaluationTemplate.cols()
              << ",candidates," << translations.front().size() << ",measurements," << measurementCount
              << "\nmetric,median_ms,min_ms,max_ms\n";

    printStatistics("edge_mask_cpu_build", measureConstruction<EdgeMaskCpu>([&] {
        return buildCpuEdgeMaskFeaturemap(mask, maskParameters);
    }));
    printStatistics("dt3_cpu_build", measureConstruction<Dt3Cpu>([&] {
        return buildCpuFeaturemap(scene, dt3Parameters, pool);
    }));

    const EdgeMaskCpu cpuMask = buildCpuEdgeMaskFeaturemap(mask, maskParameters);
    const Dt3Cpu cpuDt3 = buildCpuFeaturemap(scene, dt3Parameters, pool);
    printStatistics("edge_mask_cpu_evaluate", measureEvaluation([&] {
        return evaluate(cpuMask, {evaluationTemplate}, translations);
    }));
    printStatistics("dt3_cpu_evaluate", measureEvaluation([&] {
        return evaluate(cpuDt3, {evaluationTemplate}, translations);
    }));

#ifdef OPENFDCM_HAS_CUDA
    printStatistics("edge_mask_gpu_build", measureConstruction<EdgeMaskGpu>([&] {
        return buildGpuEdgeMaskFeaturemapResident(mask, maskParameters);
    }));
    printStatistics("dt3_gpu_build", measureConstruction<Dt3Gpu>([&] {
        return buildGpuFeaturemapResident(scene, dt3Parameters);
    }));
    const EdgeMaskGpu gpuMask = buildGpuEdgeMaskFeaturemapResident(mask, maskParameters);
    const Dt3Gpu gpuDt3 = buildGpuFeaturemapResident(scene, dt3Parameters);
    printStatistics("edge_mask_gpu_evaluate", measureEvaluation([&] {
        return evaluate(gpuMask, {evaluationTemplate}, translations);
    }));
    printStatistics("dt3_gpu_evaluate", measureEvaluation([&] {
        return evaluate(gpuDt3, {evaluationTemplate}, translations);
    }));
#endif

    const LineArray ring = makeEllipse(Point2{64.f, 64.f}, Point2{40.f, 40.f}, 128);
    const auto ringMask = rasterizeMask(ring, 129, 129);
    const EdgeMaskCpu ringMap = buildCpuEdgeMaskFeaturemap(ringMask, EdgeMaskParameters{40.f, 0.25f});
    const auto ringScores = evaluate(
            ringMap, {ring}, {{{0.f, 0.f}, {0.25f, -0.25f}, {35.f, 20.f}}}).front();
    std::cout << std::setprecision(6)
              << "ring_correct_score," << ringScores[0]
              << "\nring_subpixel_score," << ringScores[1]
              << "\nring_wrong_score," << ringScores[2]
              << "\nring_wrong_minus_correct," << ringScores[2] - ringScores[0] << '\n';
    return ringScores[2] > ringScores[0] + 5.f ? 0 : 2;
}
