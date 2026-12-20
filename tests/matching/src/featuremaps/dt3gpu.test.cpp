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

#include <catch2/catch_test_macros.hpp>
#include "openfdcm/matching/featuremaps/dt3cpu.h"
#include "test-utils/utils.h"

#ifdef OPENFDCM_HAS_CUDA
#include "openfdcm/matching/featuremaps/dt3gpu.h"

#include <cstring>

using namespace openfdcm::core;
using namespace openfdcm::matching;

namespace
{
    void requireBitwiseEqual(const Dt3Cpu& expected, const Dt3Cpu& actual)
    {
        REQUIRE(allClose(expected.getSceneTranslation(), actual.getSceneTranslation()));
        REQUIRE(allClose(expected.getFeatureSize(), actual.getFeatureSize()));
        REQUIRE(expected.getDt3Map().size() == actual.getDt3Map().size());
        auto expectedIt = expected.getDt3Map().begin();
        auto actualIt = actual.getDt3Map().begin();
        for (; expectedIt != expected.getDt3Map().end(); ++expectedIt, ++actualIt)
        {
            REQUIRE(expectedIt->first == actualIt->first);
            REQUIRE(expectedIt->second.rows() == actualIt->second.rows());
            REQUIRE(expectedIt->second.cols() == actualIt->second.cols());
            REQUIRE(std::memcmp(expectedIt->second.data(), actualIt->second.data(),
                                expectedIt->second.size() * sizeof(float)) == 0);
        }
    }
}

TEST_CASE("Dt3Gpu fixed-scene bitwise CPU equivalence")
{
    const LineArray scene{
            {0, 8, 1, 7, 2, 6, 3, 5},
            {0, 0, 6, 1, 1, 5, 2, 4},
            {8, 0, 7, 2, 6, 3, 5, 4},
            {6, 8, 1, 7, 5, 2, 4, 3}
    };
    const Dt3CpuParameters params{6, 5.f, 1.25f};
    const Dt3Cpu expected = buildCpuFeaturemap(scene, params, nullptr);
    Dt3GpuProfile profile;
    const Dt3Cpu parallel = buildGpuFeaturemap(scene, params, std::make_shared<BS::thread_pool>(3), &profile);
    const Dt3Cpu sequential = buildGpuFeaturemap(scene, params, nullptr);

    for (const Dt3Cpu* actual : {&parallel, &sequential})
        requireBitwiseEqual(expected, *actual);
    REQUIRE(profile.distanceTransform > 0.0);
    REQUIRE(profile.hostPreprocess >= 0.0);
    REQUIRE(profile.hostRasterization > 0.0);
    REQUIRE(profile.hostToDevice > 0.0);
    REQUIRE(profile.deviceAllocation > 0.0);
    REQUIRE(profile.distanceTransformDevice > 0.0);
    REQUIRE(profile.orientationPropagation > 0.0);
    REQUIRE(profile.lineIntegral > 0.0);
    REQUIRE(profile.download > 0.0);
    REQUIRE(profile.total > 0.0);
}

TEST_CASE("Dt3Gpu sparse scenes and empty orientations match CPU bitwise")
{
    const std::vector<std::pair<LineArray, Dt3CpuParameters>> cases{
            {LineArray{{1}, {2}, {9}, {2}}, Dt3CpuParameters{8, 5.f, 2.2f}},
            {LineArray{{3}, {1}, {3}, {12}}, Dt3CpuParameters{7, 5.f, 1.5f}},
            {LineArray{{0, 20, 3, 14}, {0, 1, 15, 4}, {4, 20, 3, 18}, {0, 21, 15, 9}},
             Dt3CpuParameters{15, 5.f, 2.2f}}};

    for (const auto& [scene, params] : cases)
    {
        const Dt3Cpu expected = buildCpuFeaturemap(scene, params, nullptr);
        const Dt3Cpu actual = buildGpuFeaturemap(scene, params, nullptr);
        requireBitwiseEqual(expected, actual);
    }
}

TEST_CASE("Dt3Gpu empty scene")
{
    const Dt3Cpu featuremap = buildGpuFeaturemap(LineArray{}, Dt3CpuParameters{}, nullptr);
    REQUIRE(featuremap.getDt3Map().empty());
    REQUIRE(allClose(featuremap.getFeatureSize(), Size{0, 0}));
    REQUIRE(allClose(featuremap.getSceneTranslation(), Point2{0, 0}));
}
#endif
