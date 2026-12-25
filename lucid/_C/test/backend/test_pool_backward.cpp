// lucid/_C/test/backend/test_pool_backward.cpp
//
// The CPU pool backwards (backend/cpu/Pool.h) run in parallel and must give the bits of a
// serial scatter over the outputs in row-major order (LCD-1183): planes and input lines are
// handed to tasks, and each element still takes its terms in that order.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "../../backend/cpu/Pool.h"

namespace cpu = lucid::backend::cpu;

namespace {

template <class T>
std::vector<T> values(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal;
    std::uniform_int_distribution<int> scale(-3, 3);
    std::vector<T> v(n);
    for (auto& x : v)
        x = static_cast<T>(normal(rng) * std::pow(10.0, scale(rng)));
    return v;
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

struct Case {
    int n;
    int in[3];
    int out[3];
    int kernel[3];
    int stride[3];
    int pad[3];
};

// Large enough that both backwards split over tasks; 1-, 2- and 3-d; overlap, gaps, padding
// and a ceil-mode overhang.
const Case kCases[] = {
    {1, {3137}, {1569}, {3}, {2}, {1}},
    {2, {56, 56}, {28, 28}, {3, 3}, {2, 2}, {1, 1}},
    {2, {31, 30}, {11, 15}, {2, 3}, {3, 2}, {0, 1}},
    {2, {30, 30}, {16, 16}, {3, 3}, {2, 2}, {1, 1}},
    {3, {9, 17, 17}, {5, 9, 9}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}},
};

std::size_t volume(const int* v, int n) {
    std::size_t total = 1;
    for (int i = 0; i < n; ++i)
        total *= static_cast<std::size_t>(v[i]);
    return total;
}

template <class T>
void max_backward_matches_serial(const Case& c, std::size_t planes) {
    const cpu::PoolExtents e = cpu::pool_extents(c.n, c.in, c.out, c.kernel, c.stride, c.pad);
    const std::size_t in = volume(c.in, c.n), out = volume(c.out, c.n);
    auto x = values<T>(planes * in, 1);
    for (std::size_t i = 0; i < x.size(); i += 7)
        x[i] = std::numeric_limits<T>::quiet_NaN();
    const auto g = values<T>(planes * out, 2);
    std::vector<T> y(planes * out), want(planes * in, T{}), got(planes * in, T(5));
    std::vector<std::int32_t> argmax(planes * out);
    cpu::max_pool_forward(x.data(), y.data(), argmax.data(), planes, e);
    for (std::size_t p = 0; p < planes; ++p)
        for (std::size_t o = 0; o < out; ++o)
            if (argmax[p * out + o] >= 0)
                want[p * in + argmax[p * out + o]] += g[p * out + o];
    cpu::max_pool_backward(g.data(), argmax.data(), got.data(), planes, e);
    EXPECT_TRUE(same_bits(got, want)) << "n=" << c.n << " planes=" << planes;
}

// The divisor contribution of axis ``d`` for the window at output ``o``.
int divisor_span(const cpu::PoolExtents& e, int d, int o, bool count_include_pad) {
    const int start = o * e.stride[d] - e.pad[d];
    const int end = std::min(start + e.kernel[d], e.in[d] + e.pad[d]);
    if (count_include_pad)
        return end - start;
    return std::max(std::min(end, e.in[d]) - std::max(start, 0), 0);
}

// Add ``share`` to every input element of the plane that the window at ``o`` covers.
template <class T>
void add_to_window(const cpu::PoolExtents& e, const int (&o)[3], T share, T* plane) {
    for (int k = 0; k < e.kernel[0] * e.kernel[1] * e.kernel[2]; ++k) {
        const int tap[3] = {k / (e.kernel[1] * e.kernel[2]), k / e.kernel[2] % e.kernel[1],
                            k % e.kernel[2]};
        int at = 0;
        bool inside = true;
        for (int d = 0; d < 3; ++d) {
            const int i = o[d] * e.stride[d] - e.pad[d] + tap[d];
            inside = inside && i >= 0 && i < e.in[d];
            at = at * e.in[d] + i;
        }
        if (inside)
            plane[at] += share;
    }
}

template <class T>
void avg_backward_matches_serial(const Case& c, std::size_t planes, bool count_include_pad) {
    const cpu::PoolExtents e = cpu::pool_extents(c.n, c.in, c.out, c.kernel, c.stride, c.pad);
    const std::size_t in = volume(c.in, c.n), out = volume(c.out, c.n);
    const auto g = values<T>(planes * out, 3);
    std::vector<T> want(planes * in, T{}), got(planes * in, T(5));
    for (std::size_t i = 0; i < planes * out; ++i) {
        const int flat = static_cast<int>(i % out);
        const int o[3] = {flat / (e.out[1] * e.out[2]), flat / e.out[2] % e.out[1],
                          flat % e.out[2]};
        const int denom = divisor_span(e, 0, o[0], count_include_pad) *
                          divisor_span(e, 1, o[1], count_include_pad) *
                          divisor_span(e, 2, o[2], count_include_pad);
        if (denom > 0)
            add_to_window(e, o, g[i] / static_cast<T>(denom), want.data() + i / out * in);
    }
    cpu::avg_pool_backward(g.data(), got.data(), planes, e, count_include_pad);
    EXPECT_TRUE(same_bits(got, want))
        << "n=" << c.n << " planes=" << planes << " count_include_pad=" << count_include_pad;
}

}  // namespace

TEST(PoolBackward, MaxGivesTheBitsOfASerialScatter) {
    for (const Case& c : kCases)
        for (std::size_t planes : {std::size_t{1}, std::size_t{96}}) {
            max_backward_matches_serial<float>(c, planes);
            max_backward_matches_serial<double>(c, planes);
        }
}

TEST(PoolBackward, AvgGivesTheBitsOfASerialScatter) {
    for (const Case& c : kCases)
        for (std::size_t planes : {std::size_t{1}, std::size_t{96}})
            for (bool count_include_pad : {false, true}) {
                avg_backward_matches_serial<float>(c, planes, count_include_pad);
                avg_backward_matches_serial<double>(c, planes, count_include_pad);
            }
}

TEST(PoolBackward, AWindowWithNoInputElementWritesNowhere) {
    // One element, window 2 at dilation 2 with padding 1: both taps fall outside.
    const int in[1] = {1}, out[1] = {1}, kernel[1] = {2}, stride[1] = {1}, pad[1] = {1},
              dilation[1] = {2};
    const cpu::PoolExtents e = cpu::pool_extents(1, in, out, kernel, stride, pad, dilation);
    const float x = 3.0f, g = 7.0f;
    float y = 0.0f, dx = 5.0f;
    std::int32_t argmax = 0;
    cpu::max_pool_forward(&x, &y, &argmax, 1, e);
    EXPECT_EQ(argmax, -1);
    cpu::max_pool_backward(&g, &argmax, &dx, 1, e);
    EXPECT_EQ(dx, 0.0f);
}

TEST(PoolBackward, NoPlanesAndNoOutputs) {
    const int in[1] = {4}, out[1] = {2}, kernel[1] = {2}, stride[1] = {2}, pad[1] = {0};
    const cpu::PoolExtents e = cpu::pool_extents(1, in, out, kernel, stride, pad);
    float dx = 5.0f;
    cpu::max_pool_backward<float>(nullptr, nullptr, &dx, 0, e);
    cpu::avg_pool_backward<float>(nullptr, &dx, 0, e, true);
    EXPECT_EQ(dx, 5.0f);
}
