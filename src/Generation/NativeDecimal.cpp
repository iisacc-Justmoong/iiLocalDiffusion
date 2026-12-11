#include "NativeDecimal.h"
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace iiLocalDiffusion::native_detail {
std::string formatNativeFloat(float value) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<float>::max_digits10) << value;
    if (!output) throw std::runtime_error("Cannot report a native float setting.");
    return output.str();
}
}
