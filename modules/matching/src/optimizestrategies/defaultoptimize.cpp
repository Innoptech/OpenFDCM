#include "openfdcm/matching/optimizestrategies/defaultoptimize.h"

namespace openfdcm::matching
{
    template<>
    std::vector<std::optional<OptimalTranslation>>
    optimize(DefaultOptimize const& optimizer, const std::vector<core::LineArray>& templates,
             std::vector<core::Point2> const& alignments, FeatureMap const& featuremap)
    {
        const detail::LineSearchOptions options{detail::LineSearchKind::Default};
        return detail::optimizeLineSearch(
                options, optimizer.getPool(), templates, alignments,
                featuremap, detail::LineSearchAccess::workspace(optimizer));
    }
}
