#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace gemm {
// All device offsets are signed int. The 32x32 kernel has no tail handling.
inline bool parse_positive(const char* s, int& out) {
    if (*s < '0' || *s > '9') return false;
    char* end = nullptr;
    errno = 0;
    long x = std::strtol(s, &end, 10);
    if (*end || errno == ERANGE || x <= 0 || x > INT_MAX) return false;
    out = static_cast<int>(x);
    return true;
}

inline bool supported(int n) {
    return n > 0 && n % 32 == 0 && n <= INT_MAX / n;
}

struct Comparison {
    std::size_t nonfinite;
    double error;
    bool passes(double tolerance) const {
        return nonfinite == 0 && error <= tolerance;
    }
};

// A max reduction with fmax alone silently ignores NaNs. Count them separately.
inline Comparison compare(const std::vector<float>& ref, const std::vector<float>& got) {
    std::size_t invalid = 0;
    double max_d = 0.0, scale = 1.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++invalid;
            continue;
        }
        max_d = std::max(max_d, std::abs(double(ref[i]) - got[i]));
        scale = std::max(scale, std::abs(double(ref[i])));
    }
    return {invalid, max_d / scale};
}
}  // namespace gemm
