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
#include <map>
#include <memory>
#include <mutex>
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

            T* get() const { return pointer_; }
        };

        std::size_t checkedProduct(std::size_t lhs, std::size_t rhs, const char* message)
        {
            if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
                throw std::runtime_error(message);
            return lhs * rhs;
        }

        template<typename T>
        void ensureDeviceCapacity(
                std::unique_ptr<DeviceBuffer<T>>& buffer, std::size_t& capacity, std::size_t required)
        {
            if (buffer && required <= capacity)
                return;
            auto replacement = std::make_unique<DeviceBuffer<T>>(required);
            buffer = std::move(replacement);
            capacity = required;
        }
    }

    struct Dt3Gpu::Impl
    {
        std::unique_ptr<DeviceBuffer<float>> data;
        std::vector<float> angles;
        std::map<float, int> orientationIndices;
        core::Point2 sceneTranslation{0.f, 0.f};
        core::Size featureSize{0, 0};
        std::size_t imageSize{};
        std::size_t valueCount{};

        // Optimizers may evaluate from several host threads. Reuse small work
        // buffers under one lock instead of paying cudaMalloc/cudaFree per pose.
        mutable std::mutex evaluationMutex;
        mutable std::unique_ptr<DeviceBuffer<detail::GpuEvaluationLine>> evaluationLines;
        mutable std::unique_ptr<DeviceBuffer<detail::GpuEvaluationCandidate>> evaluationCandidates;
        mutable std::unique_ptr<DeviceBuffer<float>> evaluationScores;
        mutable std::size_t evaluationLineCapacity{};
        mutable std::size_t evaluationCandidateCapacity{};
        mutable std::size_t evaluationScoreCapacity{};
    };

    core::Point2 Dt3Gpu::getSceneTranslation() const noexcept
    {
        return impl_ ? impl_->sceneTranslation : core::Point2{0.f, 0.f};
    }

    core::Size Dt3Gpu::getFeatureSize() const noexcept
    {
        return impl_ ? impl_->featureSize : core::Size{0, 0};
    }

    std::size_t Dt3Gpu::getDeviceMapSize() const noexcept
    {
        return impl_ ? impl_->valueCount * sizeof(float) : 0;
    }

    std::vector<std::vector<float>> Dt3Gpu::evaluateImpl(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations,
            const bool bilinear) const
    {
        std::vector<std::vector<float>> scores(templates.size());
        std::size_t candidateCount = 0;
        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
        {
            scores[templateIndex].resize(translations[templateIndex].size(), 0.f);
            candidateCount += translations[templateIndex].size();
        }
        if (candidateCount == 0)
            return scores;
        if (!impl_)
        {
            for (const auto& tmpl : templates)
                if (tmpl.cols() != 0)
                    throw std::runtime_error("CUDA DT3: cannot evaluate lines on an empty feature map");
            return scores;
        }

        std::vector<detail::GpuEvaluationLine> lines;
        std::vector<detail::GpuEvaluationCandidate> candidates;
        candidates.reserve(candidateCount);

        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
        {
            const auto& tmpl = templates[templateIndex];
            if (tmpl.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
                lines.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) - tmpl.cols())
                throw std::runtime_error("CUDA DT3: too many template lines for evaluation");

            const int firstLine = static_cast<int>(lines.size());
            const int lineCount = static_cast<int>(tmpl.cols());
            for (Eigen::Index lineIndex = 0; lineIndex < tmpl.cols(); ++lineIndex)
            {
                const core::Line line = core::getLine(tmpl, lineIndex);
                const auto orientation = detail::closestOrientation(impl_->orientationIndices, line);
                lines.push_back({line.x(), line.y(), line.z(), line.w(), orientation->second});
            }

            for (const core::Point2& translation : translations[templateIndex])
            {
                // Match core::translate(tmpl, sceneTranslation + translation)
                // exactly: combine translations on the host before endpoint addition.
                const core::Point2 combinedTranslation = impl_->sceneTranslation + translation;
                candidates.push_back({firstLine, lineCount, combinedTranslation.x(), combinedTranslation.y()});
            }
        }

        std::lock_guard<std::mutex> evaluationLock{impl_->evaluationMutex};
        ensureDeviceCapacity(impl_->evaluationLines, impl_->evaluationLineCapacity, lines.size());
        ensureDeviceCapacity(impl_->evaluationCandidates, impl_->evaluationCandidateCapacity, candidates.size());
        ensureDeviceCapacity(impl_->evaluationScores, impl_->evaluationScoreCapacity, candidates.size());
        auto& deviceLines = *impl_->evaluationLines;
        auto& deviceCandidates = *impl_->evaluationCandidates;
        auto& deviceScores = *impl_->evaluationScores;
        if (!lines.empty())
            checkCuda(cudaMemcpy(
                              deviceLines.get(), lines.data(), lines.size() * sizeof(detail::GpuEvaluationLine),
                              cudaMemcpyHostToDevice),
                      "evaluation line upload");
        checkCuda(cudaMemcpy(
                          deviceCandidates.get(), candidates.data(),
                          candidates.size() * sizeof(detail::GpuEvaluationCandidate), cudaMemcpyHostToDevice),
                  "evaluation candidate upload");

        if (bilinear)
        {
            detail::gpuEvaluateBilinear(
                    impl_->data->get(), impl_->imageSize,
                    static_cast<int>(impl_->featureSize.x()), static_cast<int>(impl_->featureSize.y()),
                    deviceLines.get(), deviceCandidates.get(), candidates.size(), deviceScores.get());
        }
        else
        {
            detail::gpuEvaluate(
                    impl_->data->get(), impl_->imageSize, static_cast<int>(impl_->featureSize.y()),
                    deviceLines.get(), deviceCandidates.get(), candidates.size(), deviceScores.get());
        }

        std::vector<float> flatScores(candidates.size());
        checkCuda(cudaMemcpy(
                          flatScores.data(), deviceScores.get(), flatScores.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
                  "evaluation score download");

        std::size_t scoreIndex = 0;
        for (auto& templateScores : scores)
            for (float& score : templateScores)
                score = flatScores[scoreIndex++];
        return scores;
    }

    std::vector<std::vector<float>> Dt3Gpu::evaluate(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations) const
    {
        return evaluateImpl(templates, translations, true);
    }

    std::vector<std::vector<float>> Dt3Gpu::evaluateInteger(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations) const
    {
        return evaluateImpl(templates, translations, false);
    }

    Dt3Cpu Dt3Gpu::download(const std::shared_ptr<BS::thread_pool>& pool_ptr) const
    {
        if (!impl_)
            return {Dt3CpuMap<float>{}, core::Point2{0, 0}, core::Size{0, 0}};

        Dt3CpuMap<float> dt3map;
        std::vector<core::RawImage<float>*> images;
        images.reserve(impl_->angles.size());
        for (const float angle : impl_->angles)
        {
            auto [iterator, inserted] = dt3map.emplace(
                    angle, core::RawImage<float>(
                            static_cast<Eigen::Index>(impl_->featureSize.y()),
                            static_cast<Eigen::Index>(impl_->featureSize.x())));
            (void)inserted;
            images.push_back(&iterator->second);
        }

        // Fresh large allocations incur expensive first-touch page faults during
        // pageable CUDA copies. Touch them in parallel before starting the copies.
        auto preTouch = [&](std::size_t i) {
            std::memset(images[i]->data(), 0, impl_->imageSize * sizeof(float));
        };
        if (pool_ptr)
            pool_ptr->submit_loop(std::size_t{0}, images.size(), preTouch).get();
        else
            for (std::size_t i = 0; i < images.size(); ++i)
                preTouch(i);

        for (std::size_t orientation = 0; orientation < impl_->angles.size(); ++orientation)
        {
            checkCuda(cudaMemcpy(
                              images[orientation]->data(), impl_->data->get() + orientation * impl_->imageSize,
                              impl_->imageSize * sizeof(float), cudaMemcpyDeviceToHost),
                      "feature-map download");
        }
        return {std::move(dt3map), impl_->sceneTranslation, impl_->featureSize};
    }

    Dt3Gpu buildGpuFeaturemapResident(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            Dt3GpuProfile* profile)
    {
        const auto totalStart = Clock::now();
        if (scene.cols() == 0)
            return {};
        if (params.depth == 0)
            throw std::invalid_argument("CUDA DT3: depth must be greater than zero");

        const detail::SceneShift sceneShift = detail::getSceneCenteredTranslation(scene, params.padding);
        const core::LineArray translatedScene = core::translate(scene, sceneShift.translation);

        std::set<float> angles;
        for (std::size_t i = 0; i < params.depth; ++i)
            angles.insert(static_cast<float>(i) * M_PIf / static_cast<float>(params.depth) - M_PI_2f);
        const auto classifiedLines = detail::classifyLines(angles, translatedScene);
        std::vector<float> orderedAngles{angles.begin(), angles.end()};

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
        const double hostPreprocessMs = milliseconds(totalStart);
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

        const double hostRasterizationMs = milliseconds(distanceStart);

        constexpr int batchLimit = 12;
        const int orientationBatch = static_cast<int>(std::min<std::size_t>(batchLimit, depth));
        const std::size_t batchColumns = checkedProduct(
                static_cast<std::size_t>(orientationBatch), height, "CUDA DT3: workspace size overflow");
        const std::size_t envelopeIndexCount = checkedProduct(
                batchColumns, width, "CUDA DT3: workspace size overflow");
        const std::size_t envelopeBoundaryCount = checkedProduct(
                batchColumns, width + 1, "CUDA DT3: workspace size overflow");
        if (envelopeIndexCount > std::numeric_limits<std::size_t>::max() - envelopeBoundaryCount)
            throw std::runtime_error("CUDA DT3: workspace size overflow");
        // The transpose allocation is idle during the EDT. Use it as the envelope
        // workspace, growing it only when a small-depth map needs the extra room.
        const std::size_t transposeStorageCount = std::max(
                valueCount, envelopeIndexCount + envelopeBoundaryCount);

        const auto mapAllocationStart = Clock::now();
        auto data = std::make_unique<DeviceBuffer<float>>(valueCount);
        auto transpose = std::make_unique<DeviceBuffer<float>>(transposeStorageCount);
        double deviceAllocationMs = milliseconds(mapAllocationStart);
        double hostToDeviceMs = 0.0;
        double distanceTransformDeviceMs = 0.0;
        {
            const auto workspaceAllocationStart = Clock::now();
            DeviceBuffer<std::int64_t> deviceSeeds{seeds.size()};
            DeviceBuffer<int> columnFlags{checkedProduct(depth, width, "CUDA DT3: column-flag size overflow")};
            deviceAllocationMs += milliseconds(workspaceAllocationStart);
            if (!seeds.empty())
            {
                const auto uploadStart = Clock::now();
                checkCuda(cudaMemcpy(
                                  deviceSeeds.get(), seeds.data(), seeds.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice),
                          "seed upload");
                hostToDeviceMs += milliseconds(uploadStart);
            }

            static_assert(sizeof(float) == sizeof(int));
            auto* envelopeIndices = reinterpret_cast<int*>(transpose->get());
            auto* envelopeBoundaries = transpose->get() + envelopeIndexCount;
            const auto deviceDistanceStart = Clock::now();
            detail::gpuDistanceTransform(
                    data->get(), deviceSeeds.get(), seeds.size(),
                    static_cast<int>(width), static_cast<int>(height), static_cast<int>(depth),
                    orientationBatch, envelopeIndices, envelopeBoundaries, columnFlags.get());
            distanceTransformDeviceMs = milliseconds(deviceDistanceStart);
        }
        if (profile)
        {
            profile->hostPreprocess = hostPreprocessMs;
            profile->hostRasterization = hostRasterizationMs;
            profile->hostToDevice = hostToDeviceMs;
            profile->deviceAllocation = deviceAllocationMs;
            profile->distanceTransformDevice = distanceTransformDeviceMs;
            profile->distanceTransform = milliseconds(distanceStart);
        }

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
        const auto propagationAllocationStart = Clock::now();
        DeviceBuffer<detail::GpuPropagationStep> deviceSteps{steps.size()};
        deviceAllocationMs += milliseconds(propagationAllocationStart);
        const auto propagationUploadStart = Clock::now();
        checkCuda(cudaMemcpy(
                          deviceSteps.get(), steps.data(), steps.size() * sizeof(detail::GpuPropagationStep),
                          cudaMemcpyHostToDevice),
                  "orientation-propagation parameter upload");
        hostToDeviceMs += milliseconds(propagationUploadStart);
        detail::gpuPropagateOrientation(data->get(), imageSize, deviceSteps.get(), steps.size());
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
        const auto lineAllocationStart = Clock::now();
        DeviceBuffer<detail::GpuLineIntegralParams> deviceLineParams{lineParams.size()};
        deviceAllocationMs += milliseconds(lineAllocationStart);
        const auto lineUploadStart = Clock::now();
        checkCuda(cudaMemcpy(
                          deviceLineParams.get(), lineParams.data(), lineParams.size() * sizeof(detail::GpuLineIntegralParams),
                          cudaMemcpyHostToDevice),
                  "line-integral parameter upload");
        hostToDeviceMs += milliseconds(lineUploadStart);
        detail::gpuLineIntegral(
                data->get(), transpose->get(), static_cast<int>(width), static_cast<int>(height),
                static_cast<int>(depth), deviceLineParams.get());
        if (profile)
            profile->lineIntegral = milliseconds(integralStart);

        auto impl = std::make_shared<Dt3Gpu::Impl>();
        impl->data = std::move(data);
        impl->angles = orderedAngles;
        for (std::size_t orientation = 0; orientation < orderedAngles.size(); ++orientation)
            impl->orientationIndices.emplace(orderedAngles[orientation], static_cast<int>(orientation));
        impl->sceneTranslation = sceneShift.translation;
        impl->featureSize = sceneShift.sceneSize;
        impl->imageSize = imageSize;
        impl->valueCount = valueCount;

        if (profile)
        {
            profile->hostToDevice = hostToDeviceMs;
            profile->deviceAllocation = deviceAllocationMs;
            profile->download = 0.0;
            profile->total = milliseconds(totalStart);
        }
        return Dt3Gpu{std::move(impl)};
    }

    Dt3Cpu buildGpuFeaturemap(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            const std::shared_ptr<BS::thread_pool>& pool_ptr,
            Dt3GpuProfile* profile)
    {
        const auto totalStart = Clock::now();
        const Dt3Gpu featuremap = buildGpuFeaturemapResident(scene, params, profile);
        const auto downloadStart = Clock::now();
        Dt3Cpu result = featuremap.download(pool_ptr);
        if (profile)
        {
            profile->download = milliseconds(downloadStart);
            profile->total = milliseconds(totalStart);
        }
        return result;
    }

    template<>
    std::array<float, 2>
    minmaxTranslation<Dt3Gpu>(const Dt3Gpu& featuremap, const core::LineArray& tmpl,
                              core::Point2 const& align_vec)
    {
        return detail::minmaxTranslation(
                tmpl, align_vec, featuremap.getFeatureSize(), featuremap.getSceneTranslation());
    }

    template<>
    std::vector<std::vector<float>> evaluate<Dt3Gpu>(
            const Dt3Gpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return featuremap.evaluate(templates, translations);
    }

    template<>
    std::vector<std::vector<float>> evaluateInteger<Dt3Gpu>(
            const Dt3Gpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return featuremap.evaluateInteger(templates, translations);
    }
}
