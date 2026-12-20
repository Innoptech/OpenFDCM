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

#include "openfdcm/matching/featuremaps/edgemaskgpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "dt3gpu_kernels.h"
#include "edgemask_common.h"
#include "edgemaskgpu_kernels.h"
#include "openfdcm/matching/featuremaps/dt3cpu.h"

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
                throw std::runtime_error(
                        std::string{"CUDA edge mask: "} + operation + ": " + cudaGetErrorString(error));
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
                    throw std::runtime_error("CUDA edge mask: device allocation size overflow");
                checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)),
                          "device allocation");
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
            buffer = std::make_unique<DeviceBuffer<T>>(required);
            capacity = required;
        }
    }

    struct EdgeMaskGpu::Impl
    {
        std::unique_ptr<DeviceBuffer<float>> data;
        EdgeMaskParameters parameters{};
        core::Size featureSize{0, 0};
        std::size_t imageSize{};

        mutable std::mutex evaluationMutex;
        mutable std::unique_ptr<DeviceBuffer<detail::GpuEdgeMaskPoint>> evaluationPoints;
        mutable std::unique_ptr<DeviceBuffer<detail::GpuEdgeMaskCandidate>> evaluationCandidates;
        mutable std::unique_ptr<DeviceBuffer<float>> evaluationScores;
        mutable std::size_t evaluationPointCapacity{};
        mutable std::size_t evaluationCandidateCapacity{};
        mutable std::size_t evaluationScoreCapacity{};
    };

    core::Size EdgeMaskGpu::getFeatureSize() const noexcept
    {
        return impl_ ? impl_->featureSize : core::Size{0, 0};
    }

    core::Point2 EdgeMaskGpu::getSceneTranslation() const noexcept
    {
        return -getParameters().imageOrigin;
    }

    EdgeMaskParameters EdgeMaskGpu::getParameters() const noexcept
    {
        return impl_ ? impl_->parameters : EdgeMaskParameters{};
    }

    std::size_t EdgeMaskGpu::getDeviceMapSize() const noexcept
    {
        return impl_ ? impl_->imageSize * sizeof(float) : 0;
    }

    std::vector<std::vector<float>> EdgeMaskGpu::evaluate(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations) const
    {
        const EdgeMaskParameters parameters = getParameters();
        const auto input = detail::makeEdgeMaskEvaluationInput(templates, translations, parameters);
        std::vector<std::vector<float>> scores(templates.size());
        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
            scores[templateIndex].resize(translations[templateIndex].size(), parameters.maxDistance);
        if (input.candidates.empty() || !impl_ || impl_->imageSize == 0)
            return scores;

        std::lock_guard<std::mutex> evaluationLock{impl_->evaluationMutex};
        ensureDeviceCapacity(
                impl_->evaluationPoints, impl_->evaluationPointCapacity, input.points.size());
        ensureDeviceCapacity(
                impl_->evaluationCandidates, impl_->evaluationCandidateCapacity, input.candidates.size());
        ensureDeviceCapacity(
                impl_->evaluationScores, impl_->evaluationScoreCapacity, input.candidates.size());
        if (!input.points.empty())
            checkCuda(cudaMemcpy(
                              impl_->evaluationPoints->get(), input.points.data(),
                              input.points.size() * sizeof(detail::GpuEdgeMaskPoint), cudaMemcpyHostToDevice),
                      "evaluation point upload");
        checkCuda(cudaMemcpy(
                          impl_->evaluationCandidates->get(), input.candidates.data(),
                          input.candidates.size() * sizeof(detail::GpuEdgeMaskCandidate),
                          cudaMemcpyHostToDevice),
                  "evaluation candidate upload");

        detail::gpuEvaluateEdgeMask(
                impl_->data->get(), static_cast<int>(impl_->featureSize.x()),
                static_cast<int>(impl_->featureSize.y()), parameters.maxDistance,
                impl_->evaluationPoints->get(), impl_->evaluationCandidates->get(),
                input.candidates.size(), impl_->evaluationScores->get());

        std::vector<float> flatScores(input.candidates.size());
        checkCuda(cudaMemcpy(
                          flatScores.data(), impl_->evaluationScores->get(),
                          flatScores.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  "evaluation score download");
        for (std::size_t templateIndex = 0; templateIndex < templates.size(); ++templateIndex)
        {
            const std::size_t begin = input.candidateOffsets[templateIndex];
            for (std::size_t candidate = 0; candidate < translations[templateIndex].size(); ++candidate)
                scores[templateIndex][candidate] = flatScores[begin + candidate];
        }
        return scores;
    }

    std::vector<std::vector<float>> EdgeMaskGpu::evaluateInteger(
            const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations) const
    {
        return evaluate(templates, translations);
    }

    EdgeMaskCpu EdgeMaskGpu::download() const
    {
        if (!impl_ || impl_->imageSize == 0)
            return EdgeMaskCpu{core::RawImage<float>{}, getParameters()};

        core::RawImage<float> distanceMap(
                static_cast<Eigen::Index>(impl_->featureSize.y()),
                static_cast<Eigen::Index>(impl_->featureSize.x()));
        checkCuda(cudaMemcpy(
                          distanceMap.data(), impl_->data->get(), impl_->imageSize * sizeof(float),
                          cudaMemcpyDeviceToHost),
                  "feature-map download");
        return EdgeMaskCpu{std::move(distanceMap), impl_->parameters};
    }

    EdgeMaskGpu buildGpuEdgeMaskFeaturemapResident(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters,
            EdgeMaskGpuProfile* profile)
    {
        const auto totalStart = Clock::now();
        detail::validateEdgeMaskParameters(parameters);
        auto impl = std::make_shared<EdgeMaskGpu::Impl>();
        impl->parameters = parameters;
        if (edgeMask.rows() == 0 || edgeMask.cols() == 0)
        {
            if (profile)
                profile->total = milliseconds(totalStart);
            return EdgeMaskGpu{std::move(impl)};
        }

        const std::size_t width = static_cast<std::size_t>(edgeMask.cols());
        const std::size_t height = static_cast<std::size_t>(edgeMask.rows());
        if (width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            height > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("CUDA edge mask: image dimensions exceed the supported integer range");
        const std::size_t imageSize = checkedProduct(width, height, "CUDA edge mask: image size overflow");
        impl->featureSize = core::Size{width, height};
        impl->imageSize = imageSize;

        const auto distanceStart = Clock::now();
        const double hostPreprocessMs = milliseconds(totalStart);
        std::vector<std::int64_t> seeds;
        for (Eigen::Index x = 0; x < edgeMask.cols(); ++x)
            for (Eigen::Index y = 0; y < edgeMask.rows(); ++y)
                if (edgeMask(y, x) != 0)
                    seeds.push_back(static_cast<std::int64_t>(x) * static_cast<std::int64_t>(height) + y);

        const auto allocationStart = Clock::now();
        auto data = std::make_unique<DeviceBuffer<float>>(imageSize);
        DeviceBuffer<std::int64_t> deviceSeeds{seeds.size()};
        DeviceBuffer<int> envelopeIndices{imageSize};
        DeviceBuffer<float> envelopeBoundaries{checkedProduct(
                height, width + 1, "CUDA edge mask: workspace size overflow")};
        DeviceBuffer<int> columnFlags{width};
        double deviceAllocationMs = milliseconds(allocationStart);

        double hostToDeviceMs = 0.0;
        if (!seeds.empty())
        {
            const auto uploadStart = Clock::now();
            checkCuda(cudaMemcpy(
                              deviceSeeds.get(), seeds.data(), seeds.size() * sizeof(std::int64_t),
                              cudaMemcpyHostToDevice),
                      "seed upload");
            hostToDeviceMs = milliseconds(uploadStart);
        }

        const auto deviceDistanceStart = Clock::now();
        detail::gpuDistanceTransform(
                data->get(), deviceSeeds.get(), seeds.size(), static_cast<int>(width),
                static_cast<int>(height), 1, 1, envelopeIndices.get(), envelopeBoundaries.get(),
                columnFlags.get());
        detail::gpuClampEdgeMaskDistance(data->get(), imageSize, parameters.maxDistance);
        const double distanceTransformDeviceMs = milliseconds(deviceDistanceStart);
        impl->data = std::move(data);

        if (profile)
        {
            profile->hostPreprocess = hostPreprocessMs;
            profile->hostToDevice = hostToDeviceMs;
            profile->deviceAllocation = deviceAllocationMs;
            profile->distanceTransformDevice = distanceTransformDeviceMs;
            profile->distanceTransform = milliseconds(distanceStart);
            profile->download = 0.0;
            profile->total = milliseconds(totalStart);
        }
        return EdgeMaskGpu{std::move(impl)};
    }

    EdgeMaskCpu buildGpuEdgeMaskFeaturemap(
            const core::RawImage<std::uint8_t>& edgeMask,
            const EdgeMaskParameters& parameters,
            EdgeMaskGpuProfile* profile)
    {
        const auto totalStart = Clock::now();
        const EdgeMaskGpu featuremap = buildGpuEdgeMaskFeaturemapResident(edgeMask, parameters, profile);
        const auto downloadStart = Clock::now();
        EdgeMaskCpu result = featuremap.download();
        if (profile)
        {
            profile->download = milliseconds(downloadStart);
            profile->total = milliseconds(totalStart);
        }
        return result;
    }

    template<>
    std::array<float, 2> minmaxTranslation<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const core::LineArray& tmpl,
            core::Point2 const& align_vec)
    {
        return detail::minmaxTranslation(
                tmpl, align_vec, featuremap.getFeatureSize(), featuremap.getSceneTranslation());
    }

    template<>
    std::vector<std::vector<float>> evaluate<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return featuremap.evaluate(templates, translations);
    }

    template<>
    std::vector<std::vector<float>> evaluateInteger<EdgeMaskGpu>(
            const EdgeMaskGpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return featuremap.evaluateInteger(templates, translations);
    }
}
