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

#include "openfdcm/matching/featuremaps/dt3gpu.h"
#include "dt3gpu_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace openfdcm::matching
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double milliseconds(Clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        void checkCuda(cudaError_t error, const char* operation)
        {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string{"CUDA DT3: "} + operation + ": " + cudaGetErrorString(error));
        }

        template<typename T>
        class DeviceBuffer
        {
            T* pointer_{};

        public:
            explicit DeviceBuffer(std::size_t count)
            {
                if (count == 0)
                    return;
                if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
                    throw std::runtime_error("CUDA DT3: device allocation size overflow");
                checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)), "device allocation");
            }

            ~DeviceBuffer()
            {
                if (pointer_)
                    cudaFree(pointer_);
            }

            DeviceBuffer(const DeviceBuffer&) = delete;
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;

            T* get() { return pointer_; }
        };

        std::size_t checkedProduct(std::size_t lhs, std::size_t rhs, const char* message)
        {
            if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
                throw std::runtime_error(message);
            return lhs * rhs;
        }
    }

    Dt3Cpu buildGpuFeaturemap(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            const std::shared_ptr<BS::thread_pool>& pool_ptr,
            Dt3GpuProfile* profile)
    {
        const auto totalStart = Clock::now();
        if (scene.cols() == 0)
            return {Dt3CpuMap<float>{}, core::Point2{0, 0}, core::Size{0, 0}};
        if (params.depth == 0)
            throw std::invalid_argument("CUDA DT3: depth must be greater than zero");

        const detail::SceneShift sceneShift = detail::getSceneCenteredTranslation(scene, params.padding);
        const core::LineArray translatedScene = core::translate(scene, sceneShift.translation);

        std::set<float> angles;
        for (std::size_t i = 0; i < params.depth; ++i)
            angles.insert(static_cast<float>(i) * M_PIf / static_cast<float>(params.depth) - M_PI_2f);
        const auto classifiedLines = detail::classifyLines(angles, translatedScene);
        const std::vector<float> orderedAngles{angles.begin(), angles.end()};

        const std::size_t width = sceneShift.sceneSize.x();
        const std::size_t height = sceneShift.sceneSize.y();
        const std::size_t depth = orderedAngles.size();
        if (width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            height > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            depth > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("CUDA DT3: image dimensions exceed the supported integer range");

        const std::size_t imageSize = checkedProduct(width, height, "CUDA DT3: image size overflow");
        const std::size_t valueCount = checkedProduct(imageSize, depth, "CUDA DT3: feature-map size overflow");
        if (valueCount > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::runtime_error("CUDA DT3: feature-map indices exceed the supported integer range");

        const auto distanceStart = Clock::now();
        std::vector<std::int64_t> seeds;
        const core::Box cropBox{0.f, static_cast<float>(width - 1), 0.f, static_cast<float>(height - 1)};
        for (std::size_t orientation = 0; orientation < depth; ++orientation)
        {
            const Eigen::VectorXi indices = detail::vectorToEigenVector(classifiedLines.at(orderedAngles[orientation]));
            const core::LineArray lines = translatedScene(Eigen::all, indices);
            if (lines.cols() == 0)
                continue;
            const core::LineArray clippedLines = core::clipLines(lines, cropBox);
            for (const auto& line : clippedLines.colwise())
            {
                const auto rasterization = core::rasterizeLine(line);
                for (const auto& point : rasterization.colwise())
                {
                    const std::size_t index = orientation * imageSize +
                            static_cast<std::size_t>(point.x()) * height + static_cast<std::size_t>(point.y());
                    seeds.push_back(static_cast<std::int64_t>(index));
                }
            }
        }

        auto data = std::make_unique<DeviceBuffer<float>>(valueCount);
        auto transpose = std::make_unique<DeviceBuffer<float>>(valueCount);
        {
            DeviceBuffer<std::int64_t> deviceSeeds{seeds.size()};
            if (!seeds.empty())
            {
                checkCuda(cudaMemcpy(
                                  deviceSeeds.get(), seeds.data(), seeds.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice),
                          "seed upload");
            }

            constexpr int batchLimit = 3;
            const int orientationBatch = static_cast<int>(std::min<std::size_t>(batchLimit, depth));
            const std::size_t batchColumns = checkedProduct(
                    static_cast<std::size_t>(orientationBatch), height, "CUDA DT3: workspace size overflow");
            const std::size_t envelopeIndexCount = std::max(
                    checkedProduct(batchColumns, width, "CUDA DT3: workspace size overflow"),
                    checkedProduct(depth, width, "CUDA DT3: workspace size overflow"));
            const std::size_t envelopeBoundaryCount = checkedProduct(
                    batchColumns, width + 1, "CUDA DT3: workspace size overflow");
            DeviceBuffer<int> envelopeIndices{envelopeIndexCount};
            DeviceBuffer<float> envelopeBoundaries{envelopeBoundaryCount};

            detail::gpuDistanceTransform(
                    data->get(), transpose->get(), deviceSeeds.get(), seeds.size(),
                    static_cast<int>(width), static_cast<int>(height), static_cast<int>(depth),
                    orientationBatch, envelopeIndices.get(), envelopeBoundaries.get());
        }
        if (profile)
            profile->distanceTransform = milliseconds(distanceStart);

        const auto propagationStart = Clock::now();
        std::vector<detail::GpuPropagationStep> steps;
        steps.reserve(4 * depth);
        const int m = static_cast<int>(depth);
        const int forwardEnd = static_cast<int>(std::ceil(1.5 * m));
        const int backwardEnd = -static_cast<int>(std::floor(1.5 * m));
        auto recordSteps = [&](int start, int end, int step) {
            for (int c = start; c != end; c += step)
            {
                const int c1 = (m + ((c - step) % m)) % m;
                const int c2 = (m + (c % m)) % m;
                const float h = std::abs(orderedAngles[c1] - orderedAngles[c2]);
                const float min_h = std::min(h, std::abs(h - M_PIf));
                steps.push_back({c1, c2, params.dt3Coeff * min_h});
            }
        };
        recordSteps(0, forwardEnd, 1);
        recordSteps(m, backwardEnd, -1);
        detail::gpuPropagateOrientation(transpose->get(), imageSize, steps.data(), steps.size());
        if (profile)
            profile->orientationPropagation = milliseconds(propagationStart);

        const auto integralStart = Clock::now();
        std::vector<detail::GpuLineIntegralParams> lineParams;
        lineParams.reserve(depth);
        for (const float angle : orderedAngles)
        {
            const core::Point2 raster = core::rasterizeVector(core::Point2{std::cos(angle), std::sin(angle)});
            lineParams.push_back({raster.x(), raster.y()});
        }
        DeviceBuffer<detail::GpuLineIntegralParams> deviceLineParams{lineParams.size()};
        checkCuda(cudaMemcpy(
                          deviceLineParams.get(), lineParams.data(), lineParams.size() * sizeof(detail::GpuLineIntegralParams),
                          cudaMemcpyHostToDevice),
                  "line-integral parameter upload");
        detail::gpuLineIntegral(
                data->get(), transpose->get(), static_cast<int>(width), static_cast<int>(height),
                static_cast<int>(depth), deviceLineParams.get());
        if (profile)
            profile->lineIntegral = milliseconds(integralStart);

        const auto downloadStart = Clock::now();
        Dt3CpuMap<float> dt3map;
        std::vector<core::RawImage<float>*> images;
        images.reserve(depth);
        for (const float angle : orderedAngles)
        {
            auto [iterator, inserted] = dt3map.emplace(
                    angle, core::RawImage<float>(static_cast<Eigen::Index>(height), static_cast<Eigen::Index>(width)));
            (void)inserted;
            images.push_back(&iterator->second);
        }

        // Fresh large allocations incur expensive first-touch page faults during
        // pageable CUDA copies. Touch them in parallel before starting the copies.
        auto preTouch = [&](std::size_t i) {
            std::memset(images[i]->data(), 0, imageSize * sizeof(float));
        };
        if (pool_ptr)
            pool_ptr->submit_loop(std::size_t{0}, images.size(), preTouch).get();
        else
            for (std::size_t i = 0; i < images.size(); ++i)
                preTouch(i);

        for (std::size_t orientation = 0; orientation < depth; ++orientation)
        {
            checkCuda(cudaMemcpy(
                              images[orientation]->data(), data->get() + orientation * imageSize,
                              imageSize * sizeof(float), cudaMemcpyDeviceToHost),
                      "feature-map download");
        }
        if (profile)
        {
            profile->download = milliseconds(downloadStart);
            profile->total = milliseconds(totalStart);
        }

        return {std::move(dt3map), sceneShift.translation, sceneShift.sceneSize};
    }
}
