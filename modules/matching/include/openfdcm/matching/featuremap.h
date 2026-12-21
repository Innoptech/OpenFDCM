#ifndef OPENFDCM_MATCHING_FEATUREMAPS_H
#define OPENFDCM_MATCHING_FEATUREMAPS_H
#include <memory>
#include <optional>
#include "openfdcm/core/math.h"

namespace openfdcm::matching {
    // ************************************************************************************************************
    // Concepts
    // ************************************************************************************************************
    class FeatureMapInstance {
    };

    template<typename T>
    concept IsFeatureMapInstance = std::is_base_of_v<FeatureMapInstance, T>;

    // ************************************************************************************************************
    // Functions for featuremap implementations
    // ************************************************************************************************************

    /**
     * @brief Get the size of the features
     * @tparam T The specialized featuremap type
     * @param featuremap The given featuremap
     * @return The size of the features in pixels
     */
    template<IsFeatureMapInstance T>
    inline core::Size getFeatureSize(const T& featuremap) noexcept;

    /**
     * @brief Compute the negative and positive values for the maximum translation of the template in the DT3 window
     * @tparam T The specialized featuremap type
     * @param featuremap The given featuremap
     * @param tmpl The given template
     * @param align_vec The translation vector
     * @return The negative and positive values for the maximum translation of the template if possible
     */
    template<IsFeatureMapInstance T>
    std::array<float, 2>
    minmaxTranslation(const T& featuremap, const core::LineArray& tmpl, core::Point2 const& align_vec);

    /**
     * @brief Evaluate a vector of templates on the featuremap
     * @tparam T The specialized featuremap type
     * @param featuremap The given featuremap
     * @param templates The given templates
     * @param translations The translations for which to evaluate each template
     * @return The score of the evaluation
     */
    template<IsFeatureMapInstance T>
    std::vector<std::vector<float>> evaluate(const T& featuremap, const std::vector<core::LineArray>& templates,
                                             const std::vector<std::vector<core::Point2>>& translations);

    /**
     * @brief Evaluate with the original integer-pixel endpoint sampling
     *
     * DT3 feature maps specialize this as the discrete reference for evaluate().
     * Third-party maps retain their existing evaluate() behavior by default.
     */
    template<IsFeatureMapInstance T>
    std::vector<std::vector<float>> evaluateInteger(
            const T& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return evaluate(featuremap, templates, translations);
    }

    /**
     * @brief Indicate whether batched evaluation is substantially cheaper than repeated small calls
     * @tparam T The specialized featuremap type
     * @param featuremap The given featuremap
     * @return True when strategies should batch candidates across templates
     */
    template<IsFeatureMapInstance T>
    [[nodiscard]] inline bool prefersBatchedEvaluation(const T& featuremap) noexcept
    {
        (void)featuremap;
        return false;
    }

    /**
     * @brief Indicate whether evaluate() is a sound objective for refining an in-plane rotation
     *
     * True (the default) when the score varies continuously as a template rotates,
     * as a distance sampled along the template does. A map whose score quantises
     * line orientation opts out: below one orientation step its preferred angle is
     * a quantisation artefact, and pose refinement then keeps the searched rotation.
     * @tparam T The specialized featuremap type
     * @param featuremap The given featuremap
     * @return True when pose refinement may refine the in-plane rotation on this map
     */
    template<IsFeatureMapInstance T>
    [[nodiscard]] inline bool refinesRotation(const T& featuremap) noexcept
    {
        (void)featuremap;
        return true;
    }


    namespace detail
    {
        struct FeatureMapConcept
        {
            virtual ~FeatureMapConcept() noexcept = default;
            [[nodiscard]] virtual std::unique_ptr<FeatureMapConcept> clone() const = 0;
            [[nodiscard]] virtual core::Size getFeatureSize() const = 0;
            [[nodiscard]] virtual std::array<float, 2>
            minmaxTranslation(const core::LineArray& tmpl, core::Point2 const& align_vec) const = 0;
            [[nodiscard]] virtual std::vector<std::vector<float>> evaluate(const std::vector<core::LineArray>& templates,
                                                              const std::vector<std::vector<core::Point2>>& translations) const = 0;
            [[nodiscard]] virtual std::vector<std::vector<float>> evaluateInteger(
                    const std::vector<core::LineArray>& templates,
                    const std::vector<std::vector<core::Point2>>& translations) const = 0;
            [[nodiscard]] virtual bool prefersBatchedEvaluation() const noexcept = 0;
            [[nodiscard]] virtual bool refinesRotation() const noexcept = 0;
        };

        template<IsFeatureMapInstance T>
        struct FeatureMapModel : public FeatureMapConcept
        {
            explicit FeatureMapModel( T value ) noexcept : object{ std::move(value) }
                    {}

            [[nodiscard]] std::unique_ptr<FeatureMapConcept> clone() const final
            {
                return std::make_unique<FeatureMapModel<T>>(*this);
            }

            [[nodiscard]] core::Size getFeatureSize() const final {
                return openfdcm::matching::getFeatureSize(object);
            }

            [[nodiscard]] std::array<float, 2>
            minmaxTranslation(const core::LineArray& tmpl, core::Point2 const& align_vec) const final {
                return openfdcm::matching::minmaxTranslation(object, tmpl, align_vec);
            }

            [[nodiscard]] std::vector<std::vector<float>> evaluate(const std::vector<core::LineArray>& templates,
                                                      const std::vector<std::vector<core::Point2>>& translations) const final {
                return openfdcm::matching::evaluate(object, templates, translations);
            }

            [[nodiscard]] std::vector<std::vector<float>> evaluateInteger(
                    const std::vector<core::LineArray>& templates,
                    const std::vector<std::vector<core::Point2>>& translations) const final
            {
                return openfdcm::matching::evaluateInteger(object, templates, translations);
            }

            [[nodiscard]] bool prefersBatchedEvaluation() const noexcept final
            {
                return openfdcm::matching::prefersBatchedEvaluation(object);
            }

            [[nodiscard]] bool refinesRotation() const noexcept final
            {
                return openfdcm::matching::refinesRotation(object);
            }

            T object;
        };
    }

    /// Type erased FeatureMap
    class FeatureMap : public FeatureMapInstance
    {
        std::unique_ptr<detail::FeatureMapConcept> pimpl;

    public:
        template<IsFeatureMapInstance T>
        /* implicit */ FeatureMap(T const& x) : pimpl{std::make_unique<detail::FeatureMapModel<T>>(x)}
        {}

        FeatureMap(FeatureMap const& other) : pimpl{other.pimpl->clone()} {}
        FeatureMap& operator=(FeatureMap const& other) { pimpl = other.pimpl->clone(); return *this; }
        FeatureMap(FeatureMap&& other) noexcept = default;
        FeatureMap& operator=(FeatureMap&& other) noexcept = default;

        [[nodiscard]] auto getFeatureSize() const {
            return pimpl->getFeatureSize();
        }

        [[nodiscard]] auto minmaxTranslation(const core::LineArray& tmpl, core::Point2 const& align_vec) const {
            return pimpl->minmaxTranslation(tmpl, align_vec);
        }

        [[nodiscard]] auto evaluate(const std::vector<core::LineArray>& templates,
                                    const std::vector<std::vector<core::Point2>>& translations) const {
            return pimpl->evaluate(templates, translations);
        }

        [[nodiscard]] auto evaluateInteger(
                const std::vector<core::LineArray>& templates,
                const std::vector<std::vector<core::Point2>>& translations) const
        {
            return pimpl->evaluateInteger(templates, translations);
        }

        /// True when one batched evaluate() call is much cheaper than many small
        /// ones (device-resident maps). Strategies use it to pick their schedule.
        [[nodiscard]] bool prefersBatchedEvaluation() const noexcept
        {
            return pimpl->prefersBatchedEvaluation();
        }

        /// True when evaluate() varies continuously with template rotation, so
        /// that pose refinement may refine the in-plane rotation on this map.
        [[nodiscard]] bool refinesRotation() const noexcept
        {
            return pimpl->refinesRotation();
        }
    };


    // ************************************************************************************************************
    // Free Functions for FeatureMap
    // ************************************************************************************************************
    
    /**
     * @brief Get the size of the features
     * @param featuremap The given featuremap
     * @return The size of the features in pixels
     */
    inline core::Size getFeatureSize(const FeatureMap& featuremap) noexcept {
        return featuremap.getFeatureSize();
    }

    /**
     * @brief Compute the negative and positive values for the maximum translation of the template in the DT3 window
     * @param featuremap The given featuremap
     * @param tmpl The given template
     * @param align_vec The translation vector
     * @return The negative and positive values for the maximum translation of the template if possible
     */
    inline std::array<float, 2>
    minmaxTranslation(const FeatureMap& featuremap, const core::LineArray& tmpl, core::Point2 const& align_vec) {
        return featuremap.minmaxTranslation(tmpl, align_vec);
    }

    /**
     * @brief Evaluate a template on the featuremap
     * @param featuremap The given featuremap
     * @param templates The given templates
     * @param translations The translations for which to evaluate each template
     * @return The score of the evaluation
     */
    inline std::vector<std::vector<float>> evaluate(const FeatureMap& featuremap, const std::vector<core::LineArray>& templates,
                                       const std::vector<std::vector<core::Point2>>& translations) {
        return featuremap.evaluate(templates, translations);
    }

    /**
     * @brief Evaluate a template with the original integer-pixel DT3 sampling
     * @param featuremap The given featuremap
     * @param templates The given templates
     * @param translations The translations for which to evaluate each template
     * @return The score of the evaluation
     */
    inline std::vector<std::vector<float>> evaluateInteger(
            const FeatureMap& featuremap, const std::vector<core::LineArray>& templates,
            const std::vector<std::vector<core::Point2>>& translations)
    {
        return featuremap.evaluateInteger(templates, translations);
    }

    /**
     * @brief Indicate whether strategies should batch candidates across templates
     * @param featuremap The given featuremap
     * @return True when batched evaluation is substantially cheaper
     */
    [[nodiscard]] inline bool prefersBatchedEvaluation(const FeatureMap& featuremap) noexcept
    {
        return featuremap.prefersBatchedEvaluation();
    }

    /**
     * @brief Indicate whether pose refinement may refine the in-plane rotation on this map
     * @param featuremap The given featuremap
     * @return True when evaluate() varies continuously with template rotation
     */
    [[nodiscard]] inline bool refinesRotation(const FeatureMap& featuremap) noexcept
    {
        return featuremap.refinesRotation();
    }

} //namespace openfdcm::matching
#endif //OPENFDCM_MATCHING_FEATUREMAPS_H
