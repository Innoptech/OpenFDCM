#include <catch2/catch_test_macros.hpp>
#include "openfdcm/matching/featuremaps/dt3cpu.h"
#ifdef OPENFDCM_HAS_CUDA
#include "openfdcm/matching/featuremaps/dt3gpu.h"
#endif
#include <limits>

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    LineArray smallScene()
    {
        return LineArray{
                {0, 8, 1, 7, 2, 6, 3, 5},
                {0, 0, 6, 1, 1, 5, 2, 4},
                {8, 0, 7, 2, 6, 3, 5, 4},
                {6, 8, 1, 7, 5, 2, 4, 3}};
    }

    LineArray smallTemplate()
    {
        return LineArray{
                {0, 8, 1, 7},
                {0, 0, 6, 1},
                {8, 0, 7, 2},
                {6, 8, 1, 7}};
    }

    const std::vector<std::vector<Point2>> translations{
            {{0, 0}, {10000, 10000}, {-10000, -10000}}};

    void requireRejected(const std::vector<std::vector<float>>& scores)
    {
        REQUIRE(scores.size() == 1);
        REQUIRE(scores[0].size() == 3);
        // The in-image candidate keeps a finite score; the two out-of-image
        // candidates are rejected instead of reading out of bounds.
        REQUIRE(scores[0][0] < std::numeric_limits<float>::max());
        REQUIRE(scores[0][1] == std::numeric_limits<float>::max());
        REQUIRE(scores[0][2] == std::numeric_limits<float>::max());
    }
}

TEST_CASE("Out-of-image candidates are rejected on CPU")
{
    const Dt3CpuParameters params{6, 5.f, 1.25f};
    const Dt3Cpu cpu = buildCpuFeaturemap(smallScene(), params, nullptr);
    const std::vector<LineArray> templates{smallTemplate()};
    requireRejected(evaluate(cpu, templates, translations));
    requireRejected(evaluateInteger(cpu, templates, translations));
}

#ifdef OPENFDCM_HAS_CUDA
TEST_CASE("Out-of-image candidates are rejected on GPU")
{
    const Dt3CpuParameters params{6, 5.f, 1.25f};
    const Dt3Gpu gpu = buildGpuFeaturemapResident(smallScene(), params);
    const std::vector<LineArray> templates{smallTemplate()};
    requireRejected(evaluate(gpu, templates, translations));
    requireRejected(evaluateInteger(gpu, templates, translations));
}
#endif
