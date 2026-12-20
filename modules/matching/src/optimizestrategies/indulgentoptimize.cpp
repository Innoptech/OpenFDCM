#include "openfdcm/matching/optimizestrategies/indulgentoptimize.h"

namespace openfdcm::matching
{
    template<>
    std::vector<std::optional<OptimalTranslation>>
    optimize(IndulgentOptimize const& optimizer, const std::vector<core::LineArray>& templates,
             std::vector<core::Point2> const& alignments, FeatureMap const& featuremap)
    {
        const detail::LineSearchOptions options{
                detail::LineSearchKind::Indulgent, 1,
                optimizer.getNumberOfPassthroughs()};
        return detail::optimizeLineSearch(
                options, optimizer.getPool(), templates, alignments,
                featuremap, detail::LineSearchAccess::workspace(optimizer));
    }
}
