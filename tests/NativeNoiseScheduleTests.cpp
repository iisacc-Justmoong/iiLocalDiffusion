#include "Generation/NativeNoiseSchedule.hpp"

#include <limits>

int main()
{
    using iiLocalDiffusion::native_detail::rescaleZeroTerminalSnr;
    std::vector<float> alpha{.81f, .36f, .09f};
    if (!rescaleZeroTerminalSnr(alpha) || alpha.front() != .81f || std::abs(alpha[1] - .2025f) > 1e-6f
        || alpha.back() < 4e-8f || alpha.back() > 6e-8f) return 1;
    const auto adjusted = alpha;
    if (!rescaleZeroTerminalSnr(alpha) || alpha != adjusted) return 2;
    std::vector<float> invalid{.9f, .2f, .3f, .1f};
    const auto original = invalid;
    if (rescaleZeroTerminalSnr(invalid) || invalid != original) return 3;
    invalid[1] = std::numeric_limits<float>::quiet_NaN();
    if (rescaleZeroTerminalSnr(invalid) || invalid.front() != original.front()) return 4;
    using iiLocalDiffusion::native_detail::hiresScheduleLength;
    if (hiresScheduleLength(7, .35f, 1000) != 20 || hiresScheduleLength(10, .5f, 1000) != 20
        || hiresScheduleLength(1, 1e-17f, 1000) != 1000 || hiresScheduleLength(5, 1.f, 1000) != 5) return 5;
}
