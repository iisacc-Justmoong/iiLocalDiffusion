#pragma once
#include <string>

namespace iiLocalDiffusion::native_detail {
// Return a locale-independent decimal that round-trips an input float. The
// caller supplies the value; this operation has no model or file authority.
// It does not use floating-point charconv, which is unavailable on macOS 12.
[[nodiscard]] std::string formatNativeFloat(float value);
}
