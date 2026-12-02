#include <cyntc/core/format.hpp>

#include <cynnl/core/types.hpp>

#include <span>

namespace cyntc {

uint32_t computeCrc32(const void* data, size_t size, uint32_t seed) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    return cynnl::crc32(std::span<const uint8_t>(bytes, size), seed);
}

uint16_t floatToHalf(float value) noexcept {
    return cynnl::floatToHalfBits(value);
}

float halfToFloat(uint16_t h) noexcept {
    return cynnl::halfBitsToFloat(h);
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
