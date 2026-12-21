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

#ifndef OPENFDCM_FEATUREMAPS_DT3GPU_H
#define OPENFDCM_FEATUREMAPS_DT3GPU_H

#include "openfdcm/matching/featuremaps/dt3cpu.h"

namespace openfdcm::matching
{
    /** Wall-clock timings for the CUDA feature-map stages, in milliseconds. */
    struct Dt3GpuProfile
    {
        double distanceTransform{};
        double orientationPropagation{};
        double lineIntegral{};
        double download{};
        double total{};

        // Fine-grained construction timings. distanceTransform remains the
        // complete distance-transform stage, including its host preparation.
        double hostPreprocess{};
        double hostRasterization{};
        double hostToDevice{};
        double deviceAllocation{};
        double distanceTransformDevice{};
    };

    /**
     * @brief A DT3 feature map whose image data remains in CUDA device memory.
     *
     * Copies share the same read-only device allocation. This makes the class
     * inexpensive to store in the existing type-erased FeatureMap interface.
     * Scene classification metadata and image dimensions remain on the host.
     */
    class Dt3Gpu : public FeatureMapInstance
    {
        struct Impl;
        std::shared_ptr<const Impl> impl_;

        explicit Dt3Gpu(std::shared_ptr<const Impl> impl) noexcept : impl_{std::move(impl)} {}

        [[nodiscard]] std::vector<std::vector<float>> evaluateImpl(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations,
                bool bilinear) const;

        friend Dt3Gpu buildGpuFeaturemapResident(
                const core::LineArray& scene,
                const Dt3CpuParameters& params,
                Dt3GpuProfile* profile);

    public:
        /** Construct an empty feature map. */
        Dt3Gpu() noexcept = default;

        [[nodiscard]] core::Point2 getSceneTranslation() const noexcept;
        [[nodiscard]] core::Size getFeatureSize() const noexcept;
        [[nodiscard]] bool prefersBatchedEvaluation() const noexcept { return true; }

        /** Return the number of bytes occupied by the device-resident map. */
        [[nodiscard]] std::size_t getDeviceMapSize() const noexcept;

        /**
         * @brief Evaluate template candidates directly on the device map.
         *
         * Only template lines, translations, and scores are transferred. The
         * feature map itself is never downloaded by this operation. Endpoints
         * are sampled bilinearly; evaluateInteger() retains the discrete path.
         * Scores can differ from the CPU by floating-point rounding because the
         * GPU sums line contributions serially while Eigen may vectorize the CPU sum.
         */
        [[nodiscard]] std::vector<std::vector<float>> evaluate(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations) const;

        /** Evaluate with the original integer-pixel endpoint sampling. */
        [[nodiscard]] std::vector<std::vector<float>> evaluateInteger(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations) const;

        /**
         * @brief Explicitly download the complete map into the CPU representation.
         *
         * Matching does not call this function. It is provided for callers that
         * need to inspect or serialize the feature images on the host.
         */
        [[nodiscard]] Dt3Cpu download(
                const std::shared_ptr<BS::thread_pool>& pool_ptr = std::make_shared<BS::thread_pool>()) const;
    };

    template<>
    inline core::Size getFeatureSize(const Dt3Gpu& featuremap) noexcept {
        return featuremap.getFeatureSize();
    }

    template<>
    [[nodiscard]] inline bool prefersBatchedEvaluation<Dt3Gpu>(const Dt3Gpu& featuremap) noexcept
    {
        return featuremap.prefersBatchedEvaluation();
    }

    /// DT3 scores each template line on the orientation channel nearest its
    /// direction: the score steps as a rotating line changes channel, so it is not
    /// an objective for a continuous rotation. Pose refinement keeps the rotation.
    template<>
    [[nodiscard]] inline bool refinesRotation<Dt3Gpu>(const Dt3Gpu& featuremap) noexcept
    {
        (void)featuremap;
        return false;
    }

    template<>
    std::array<float, 2>
    minmaxTranslation<Dt3Gpu>(const Dt3Gpu& featuremap, const core::LineArray& tmpl,
                              core::Point2 const& align_vec);

    template<>
    std::vector<std::vector<float>> evaluate<Dt3Gpu>(
            const Dt3Gpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    template<>
    std::vector<std::vector<float>> evaluateInteger<Dt3Gpu>(
            const Dt3Gpu& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations);

    /**
     * @brief Build an L2 DT3 feature map and keep the completed map on the GPU.
     *
     * Line classification and rasterization use the same CPU implementation as
     * buildCpuFeaturemap. Distance transforms, orientation propagation, line
     * integrals, and subsequent candidate evaluation run on the GPU.
     *
     * @param scene The scene lines.
     * @param params The DT3 feature-map parameters.
     * @param profile Optional stage timings. download is zero for this overload.
     * @return The device-resident DT3 feature map.
     * @throws std::runtime_error on a CUDA failure or unsupported image size.
     */
    Dt3Gpu buildGpuFeaturemapResident(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            Dt3GpuProfile* profile = nullptr);

    /**
     * @brief Build an L2 DT3 feature map using CUDA and download it to the CPU.
     *
     * This compatibility API retains the original behavior. Use
     * buildGpuFeaturemapResident to avoid the full-map device-to-host transfer.
     *
     * @param scene The scene lines.
     * @param params The DT3 feature-map parameters.
     * @param pool_ptr A thread pool used to pre-touch output pages before download.
     * @param profile Optional stage timings. Pass nullptr to disable profiling.
     * @return The completed DT3 feature map in host memory.
     * @throws std::runtime_error on a CUDA failure or unsupported image size.
     */
    Dt3Cpu buildGpuFeaturemap(
            const core::LineArray& scene,
            const Dt3CpuParameters& params,
            const std::shared_ptr<BS::thread_pool>& pool_ptr = std::make_shared<BS::thread_pool>(),
            Dt3GpuProfile* profile = nullptr);
}

#endif // OPENFDCM_FEATUREMAPS_DT3GPU_H
