#include <doctest/doctest.h>
#include "scratch_dir.hpp"

#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/encode/image_io.hpp>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

using namespace cyntc;

namespace {

void append(std::vector<uint8_t>& out, std::initializer_list<int> bytes) {
    for (const int b : bytes) out.push_back(static_cast<uint8_t>(b));
}

void appendText(std::vector<uint8_t>& out, std::string_view text) {
    out.insert(out.end(), text.begin(), text.end());
}

// 1x1 PNG with 16 bits per channel: stored (uncompressed) deflate block; stb_image reads neither the
// CRCs nor the Adler-32.
std::vector<uint8_t> png16(int color_type, std::initializer_list<int> samples) {
    std::vector<uint8_t> f;
    append(f, {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A});
    append(f, {0, 0, 0, 13, 'I', 'H', 'D', 'R', 0, 0, 0, 1, 0, 0, 0, 1, 16, color_type, 0, 0, 0, 0, 0, 0, 0});
    const int raw = 1 + 2 * static_cast<int>(samples.size()); // filter byte + samples
    append(f, {0, 0, 0, 2 + 5 + raw + 4, 'I', 'D', 'A', 'T', 0x78, 0x01, 0x01, raw, 0, 255 - raw, 255, 0});
    for (const int s : samples) append(f, {s >> 8, s & 255});
    append(f, {0, 0, 0, 0, 0, 0, 0, 0});
    append(f, {0, 0, 0, 0, 'I', 'E', 'N', 'D', 0, 0, 0, 0});
    return f;
}

// 1x1 uncompressed true-colour TGA (BGR or BGRA in the file).
std::vector<uint8_t> tga(std::initializer_list<int> bgr) {
    std::vector<uint8_t> f;
    append(f, {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 8 * static_cast<int>(bgr.size()), 0});
    append(f, bgr);
    return f;
}

// 1x1 Radiance picture: mantissas 128.5, 32.5 and 16.5 over 256 (stb takes the middle of a step), times 2^3.
std::vector<uint8_t> radiance() {
    std::vector<uint8_t> f;
    appendText(f, "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n");
    append(f, {128, 32, 16, 128 + 3});
    return f;
}

std::vector<float> load(const std::filesystem::path& path, uint32_t channels) {
    FloatImage img{};
    std::string err;
    REQUIRE_MESSAGE(loadImageFile(path, channels, img, err), err);
    CHECK(img.channels == channels);
    REQUIRE(img.pixels.size() == static_cast<size_t>(img.width) * img.height * channels);
    return {img.pixels.begin(), img.pixels.begin() + channels};
}

void checkPixel(const std::vector<float>& got, std::initializer_list<float> want) {
    REQUIRE(got.size() == want.size());
    size_t c = 0;
    for (const float w : want) {
        CAPTURE(c);
        CHECK(got[c++] == doctest::Approx(w).epsilon(1e-5));
    }
}

constexpr float u8f(int v) { return static_cast<float>(v) / 255.0f; }

} // namespace

TEST_CASE("Images read with fewer channels than the file keep its first channels, not luminance and alpha") {
    const test::ScratchDir dir;
    auto write = [&](const char* name, const std::vector<uint8_t>& bytes) {
        const auto path = dir.path / name;
        REQUIRE(writeFileBytes(path, bytes.data(), bytes.size()).ok);
        return path;
    };

    // A normal map saved as RGB: the manual's `--input normal.png --channels 2`.
    std::string err;
    const auto rgb = dir.path / "normal.png";
    REQUIRE(saveImagePng(rgb, FloatImage{1, 1, 3, {u8f(200), u8f(60), u8f(230)}}, err));
    checkPixel(load(rgb, 1), {u8f(200)});
    checkPixel(load(rgb, 2), {u8f(200), u8f(60)});
    checkPixel(load(rgb, 3), {u8f(200), u8f(60), u8f(230)});
    checkPixel(load(rgb, 4), {u8f(200), u8f(60), u8f(230), 1.0f});

    const auto rgba = dir.path / "rgba.png";
    REQUIRE(saveImagePng(rgba, FloatImage{1, 1, 4, {u8f(200), u8f(60), u8f(230), u8f(17)}}, err));
    checkPixel(load(rgba, 1), {u8f(200)});
    checkPixel(load(rgba, 2), {u8f(200), u8f(60)});
    checkPixel(load(rgba, 3), {u8f(200), u8f(60), u8f(230)});

    const auto png = write("rgb16.png", png16(2, {51400, 15420, 59110}));
    checkPixel(load(png, 1), {51400 / 65535.0f});
    checkPixel(load(png, 2), {51400 / 65535.0f, 15420 / 65535.0f});

    const auto tga24 = write("normal.tga", tga({230, 60, 200}));
    checkPixel(load(tga24, 1), {u8f(200)});
    checkPixel(load(tga24, 2), {u8f(200), u8f(60)});

    const auto hdr = write("sky.hdr", radiance());
    checkPixel(load(hdr, 1), {4.015625f});
    checkPixel(load(hdr, 2), {4.015625f, 1.015625f});
    checkPixel(load(hdr, 3), {4.015625f, 1.015625f, 0.515625f});
    checkPixel(load(hdr, 4), {4.015625f, 1.015625f, 0.515625f, 1.0f});
}

TEST_CASE("Grey images fill the colour channels asked for, alpha comes last") {
    const test::ScratchDir dir;
    std::string err;
    const auto grey = dir.path / "grey.png";
    REQUIRE(saveImagePng(grey, FloatImage{1, 1, 1, {u8f(90)}}, err));
    checkPixel(load(grey, 1), {u8f(90)});
    checkPixel(load(grey, 2), {u8f(90), 1.0f});
    checkPixel(load(grey, 3), {u8f(90), u8f(90), u8f(90)});
    checkPixel(load(grey, 4), {u8f(90), u8f(90), u8f(90), 1.0f});

    const auto grey_alpha = dir.path / "grey_alpha.png";
    REQUIRE(saveImagePng(grey_alpha, FloatImage{1, 1, 2, {u8f(90), u8f(33)}}, err));
    checkPixel(load(grey_alpha, 1), {u8f(90)});
    checkPixel(load(grey_alpha, 2), {u8f(90), u8f(33)});
    checkPixel(load(grey_alpha, 3), {u8f(90), u8f(90), u8f(90)});
    checkPixel(load(grey_alpha, 4), {u8f(90), u8f(90), u8f(90), u8f(33)});
}

TEST_CASE("Swizzle names the channels of the file, from C++, JSON and encodeFromFiles") {
    const test::ScratchDir dir;
    std::string err;
    const auto rgba = dir.path / "orm.png";
    REQUIRE(saveImagePng(rgba, FloatImage{1, 1, 4, {u8f(10), u8f(20), u8f(30), u8f(40)}}, err));
    auto loadSwizzle = [&](std::string_view swizzle) {
        FloatImage img{};
        REQUIRE_MESSAGE(loadImageFile(rgba, static_cast<uint32_t>(swizzle.size()), swizzle, img, err), err);
        return img.pixels;
    };
    checkPixel(loadSwizzle("rg"), {u8f(10), u8f(20)});
    checkPixel(loadSwizzle("b"), {u8f(30)});
    checkPixel(loadSwizzle("ag"), {u8f(40), u8f(20)}); // DXT5nm style normal map
    checkPixel(loadSwizzle("bgra"), {u8f(30), u8f(20), u8f(10), u8f(40)});
    const auto grey = dir.path / "grey.png";
    REQUIRE(saveImagePng(grey, FloatImage{1, 1, 1, {u8f(90)}}, err));
    FloatImage img{};
    REQUIRE(loadImageFile(grey, 2, "ga", img, err));
    checkPixel(img.pixels, {u8f(90), 1.0f});
    for (const std::string_view bad : {"r", "rgb", "rx", "RG"}) {
        CAPTURE(std::string(bad));
        CHECK_FALSE(loadImageFile(rgba, 2, bad, img, err));
        CHECK(err.find("Swizzle") != std::string::npos);
    }

    auto config = [&](const std::string& texture_fields, EncodeConfig& cfg) {
        const std::string json = "{\"textures\": [{" + texture_fields + "}]}";
        const auto path = dir.path / "config.json";
        REQUIRE(writeFileBytes(path, json.data(), json.size()).ok);
        return loadEncodeConfigJson(path, cfg, err);
    };
    EncodeConfig cfg{};
    REQUIRE_MESSAGE(config("\"swizzle\": \"gb\"", cfg), err);
    CHECK_FALSE((cfg.wrap_x || cfg.wrap_y));
    CHECK(cfg.textures[0].swizzle == "gb");
    CHECK(cfg.textures[0].channel_count == 2u);
    CHECK_FALSE(config("\"swizzle\": \"gb\", \"channels\": 3", cfg));
    CHECK_FALSE(config("\"swizzle\": \"\"", cfg));
    CHECK_FALSE(config("\"swizzle\": \"rgbar\"", cfg));

    // encodeFromFiles: the bias of an HDR_Log channel is the smallest log2(1 + v), so it names the channel
    // of a constant image.
    const auto flat = dir.path / "flat.png";
    FloatImage big{16, 16, 3, {}};
    for (int i = 0; i < 16 * 16; ++i) big.pixels.insert(big.pixels.end(), {u8f(200), u8f(60), u8f(230)});
    REQUIRE(saveImagePng(flat, big, err));
    EncodeConfig enc{};
    enc.backend = EncodeBackend::Cpu;
    enc.num_steps = 2;
    enc.batch_size = 64;
    enc.textures = {{"n", flat, 2, ColorSpace::HDR_Log, DesktopFormat::BC6H, ArmFormat::None}};
    CntcAsset asset{};
    REQUIRE_MESSAGE(encodeFromFiles(enc, asset, {}).ok, "first channels");
    CHECK(asset.textures[0].channel_bias[0] == doctest::Approx(hdrToLog(u8f(200))));
    CHECK(asset.textures[0].channel_bias[1] == doctest::Approx(hdrToLog(u8f(60))));
    enc.textures[0].swizzle = "bg";
    REQUIRE_MESSAGE(encodeFromFiles(enc, asset, {}).ok, "swizzle");
    CHECK(asset.textures[0].channel_bias[0] == doctest::Approx(hdrToLog(u8f(230))));
}
