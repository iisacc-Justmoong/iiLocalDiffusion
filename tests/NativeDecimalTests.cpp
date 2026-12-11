#include "Generation/NativeDecimal.h"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <locale>
#include <sstream>
#include <stdexcept>

int main() {
    const std::array values{0.5f, 0.0000001f, std::nextafter(0.5f,1.0f), 123456.75f, -0.25f};
    for (const float value : values) {
        const auto text = iiLocalDiffusion::native_detail::formatNativeFloat(value);
        std::istringstream input(text);
        input.imbue(std::locale::classic());
        float parsed = 0;
        input >> parsed;
        if (!input || !input.eof() || std::bit_cast<std::uint32_t>(parsed) != std::bit_cast<std::uint32_t>(value))
            throw std::runtime_error("Native float report lost precision");
        if (text.find(',') != std::string::npos) throw std::runtime_error("Native float report depends on locale");
    }
}
