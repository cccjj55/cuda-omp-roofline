#include "../src/gemm_checks.h"

#include <cassert>
#include <limits>

int main() {
    int value = 0;
    for (auto s : {"", "-1", "0", "96x", "1.0", " 64", "2147483648", "9999999999999999999999"})
        assert(!gemm::parse_positive(s, value));
    assert(gemm::parse_positive("96", value) && value == 96);
    for (int n : {32, 64, 96, 128, 160, 46336}) assert(gemm::supported(n));
    for (int n : {-64, 0, 1, 63, 65, 46368, 65536}) assert(!gemm::supported(n));

    float nan = std::numeric_limits<float>::quiet_NaN();
    float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> ref{2, -4, 0};
    assert(gemm::compare(ref, ref).passes(0));
    assert(!gemm::compare(ref, {2, nan, 0}).passes(1));
    assert(!gemm::compare({inf, -4, 0}, ref).passes(1));
    assert(gemm::compare(ref, {nan, -inf, 0}).nonfinite == 2);
    assert(gemm::compare(ref, {1, -4, 0}).error == 0.25);
    assert(!gemm::compare(ref, {1, -4, 0}).passes(0.24));
    assert(gemm::compare({0}, {0.5f}).passes(0.5));
}
