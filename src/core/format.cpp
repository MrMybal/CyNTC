#include <cyntc/core/format.hpp>

#include <bit>
#include <cmath>

namespace cyntc {

uint32_t computeCrc32(const void* data, size_t size, uint32_t seed) noexcept {
    static constexpr auto kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();

    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < size; ++i) {
        crc = kTable[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

uint16_t floatToHalf(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t half_mant = (mant + round_bit) >> shift;
        return static_cast<uint16_t>(sign | half_mant);
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            // NaN
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Round to nearest even
    uint32_t half_bits = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_bits & 1u))) {
        half_bits += 1u;
    }
    return static_cast<uint16_t>(half_bits);
}

float halfToFloat(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

std::string_view toString(ColorSpace cs) noexcept {
    switch (cs) {
        case ColorSpace::Linear:   return "Linear";
        case ColorSpace::SRGB:     return "sRGB";
        case ColorSpace::NormalXY: return "NormalXY";
        case ColorSpace::HDR_Log:  return "HDR_Log";
    }
    return "Unknown";
}

std::string_view toString(DesktopFormat fmt) noexcept {
    switch (fmt) {
        case DesktopFormat::None: return "None";
        case DesktopFormat::BC1:  return "BC1";
        case DesktopFormat::BC3:  return "BC3";
        case DesktopFormat::BC4:  return "BC4";
        case DesktopFormat::BC5:  return "BC5";
        case DesktopFormat::BC6H: return "BC6H";
        case DesktopFormat::BC7:  return "BC7";
    }
    return "Unknown";
}

std::string_view toString(ArmFormat fmt) noexcept {
    switch (fmt) {
        case ArmFormat::None:     return "None";
        case ArmFormat::ASTC_4x4: return "ASTC_4x4";
        case ArmFormat::ASTC_6x6: return "ASTC_6x6";
    }
    return "Unknown";
}

std::string_view toString(MlpProfile profile) noexcept {
    switch (profile) {
        case MlpProfile::Tiny32:     return "Tiny32";
        case MlpProfile::Standard48: return "Standard48";
        case MlpProfile::Standard64: return "Standard64";
        case MlpProfile::Deep64:     return "Deep64";
        case MlpProfile::Custom:     return "Custom";
    }
    return "Unknown";
}

std::string_view toString(LatentFormat fmt) noexcept {
    switch (fmt) {
        case LatentFormat::Int8Snorm: return "INT8_SNORM";
        case LatentFormat::Float16:   return "FP16";
    }
    return "Unknown";
}

std::string_view toString(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Int8PerRow: return "INT8_PER_ROW";
        case WeightFormat::Float16:    return "FP16";
    }
    return "Unknown";
}

float formatBpp(DesktopFormat fmt) noexcept {
    switch (fmt) {
        case DesktopFormat::BC1:  return 4.0f;
        case DesktopFormat::BC4:  return 4.0f;
        case DesktopFormat::BC3:  return 8.0f;
        case DesktopFormat::BC5:  return 8.0f;
        case DesktopFormat::BC6H: return 8.0f;
        case DesktopFormat::BC7:  return 8.0f;
        case DesktopFormat::None: return 0.0f;
    }
    return 0.0f;
}

float formatBpp(ArmFormat fmt) noexcept {
    switch (fmt) {
        case ArmFormat::ASTC_4x4: return 8.0f;
        case ArmFormat::ASTC_6x6: return 128.0f / 36.0f; // 3.5556 bpp
        case ArmFormat::None:     return 0.0f;
    }
    return 0.0f;
}

} // namespace cyntc
