#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace iiLocalDiffusion::native_detail {
// The sampler needs one or more active steps from the end of a training
// schedule. Very low strength can request a longer grid than training used;
// the longest supported grid still has to produce a valid tail.
inline int hiresScheduleLength(int activeSteps, float strength, int trainingSteps) noexcept
{
    const int longest = std::max(activeSteps, trainingSteps);
    return static_cast<int>(std::clamp(static_cast<double>(activeSteps) / strength,
        static_cast<double>(activeSteps), static_cast<double>(longest)));
}

// Apply the zero-terminal-SNR alpha-bar transformation to the denoiser's
// owned training schedule. Retain the first point and use a finite terminal
// sigma for solvers that evaluate log(sigma) and 1/sigma. Invalid schedules
// are rejected before mutation. No tensor or runtime state is accessed here.
inline bool rescaleZeroTerminalSnr(std::vector<float> &alphaBar) noexcept
{
    constexpr float terminal = 4.8973451890853435e-08f;
    if (alphaBar.size() < 2 || !(alphaBar.front() > alphaBar.back()) || alphaBar.front() >= 1.f)
        return false;
    float previous = alphaBar.front();
    for (float alpha : alphaBar) {
        if (!std::isfinite(alpha) || alpha <= 0.f || alpha > previous) return false;
        previous = alpha;
    }
    // A checkpoint may already have serialized a rescaled alpha schedule.
    if (alphaBar.back() <= terminal) return true;
    const double first = std::sqrt(double(alphaBar.front()));
    const double last = std::sqrt(double(alphaBar.back()));
    const double scale = first / (first - last);
    for (auto point = alphaBar.begin() + 1; point != alphaBar.end() - 1; ++point) {
        const double scaled = (std::sqrt(double(*point)) - last) * scale;
        *point = std::max(terminal, static_cast<float>(scaled * scaled));
    }
    alphaBar.back() = terminal;
    return true;
}
} // namespace iiLocalDiffusion::native_detail
