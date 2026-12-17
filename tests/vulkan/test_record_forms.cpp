#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/shader_source.hpp>
#include <cyntc/runtime/svt_cache.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <cmath>
#include <cstring>
#include <vector>

// The forms an engine uses (CyNNL 0.4 rules): SPIR-V given by the host, uploads and decodes
// recorded into the host's command buffers with host-owned staging, no queue wait inside CyNTC,
// and every host allocation made through the host's callbacks given back at shutdown.

namespace {

using cyntc::runtime::ModeABackend;

cyntc::CntcAsset encodeSmall(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = 0.5f + 0.4f * std::sin(6.28318f * u);
            img.pixels[i + 1] = 0.5f + 0.4f * std::cos(6.28318f * v);
            img.pixels[i + 2] = 0.2f + 0.6f * u * v;
            img.pixels[i + 3] = 1.0f;
        }
    }
    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.num_steps = 150;
    cfg.batch_size = 1024;
    cfg.max_mips = 1;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    return asset;
}

// Records a copy of mip 0 of `img` (SHADER_READ_ONLY_OPTIMAL, left so) into `dst`, then host-visible.
void recordImageReadback(VkCommandBuffer cmd, VkImage image, uint32_t width, uint32_t height, VkBuffer dst) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &region);
    b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);
    VkMemoryBarrier2 hb{};
    hb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    hb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    hb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    hb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    hb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &hb;
    vkCmdPipelineBarrier2(cmd, &di);
}

std::vector<uint8_t> readHostBuffer(cyntc::test::VkTestContext& ctx, const cyntc::runtime::GpuBuffer& buf,
                                    VkDeviceSize size) {
    std::vector<uint8_t> out(static_cast<size_t>(size));
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, buf.memory, 0, size, 0, &mapped) == VK_SUCCESS);
    std::memcpy(out.data(), mapped, out.size());
    vkUnmapMemory(ctx.device, buf.memory);
    return out;
}

constexpr VkMemoryPropertyFlags kHostMemory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
// The weight conversion of recordAssetUpload (vkCmdConvertCooperativeVectorMatrixNV) is neither a
// transfer nor a compute shader: it runs in a pipeline stage of its own. The test gives CyNNL a
// vkGetInstanceProcAddr that wraps vkCmdPipelineBarrier2 and the conversion, records the upload,
// and checks the barrier just before the conversion (copies -> conversion) and the one just after
// it (conversion -> any later use) name that stage, or every stage. Validation layers are not
// needed: the stage masks are read as CyNTC recorded them.
namespace barrier_spy {

struct Event {
    enum Kind : uint32_t { Barrier, Convert } kind = Barrier;
    VkPipelineStageFlags2 src_stages = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stages = 0;
    VkAccessFlags2 dst_access = 0;
};

// Plain storage: nothing allocated, nothing kept at shutdown.
constexpr uint32_t kMaxEvents = 64;
Event g_events[kMaxEvents];
uint32_t g_count = 0;
bool g_overflow = false;
bool g_recording = false;

PFN_vkGetInstanceProcAddr g_real_gipa = nullptr;
PFN_vkGetDeviceProcAddr g_real_gdpa = nullptr;
PFN_vkCmdPipelineBarrier2 g_real_barrier2 = nullptr;
PFN_vkCmdPipelineBarrier2 g_real_barrier2_khr = nullptr;
PFN_vkCmdConvertCooperativeVectorMatrixNV g_real_convert = nullptr;

void push(const Event& e) {
    if (!g_recording) return;
    if (g_count == kMaxEvents) {
        g_overflow = true;
        return;
    }
    g_events[g_count++] = e;
}

void logDependency(const VkDependencyInfo* info) {
    if (info == nullptr) return;
    // Every barrier of the dependency, folded: CyNNL's memoryBarrier records one global barrier.
    Event e{};
    for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
        const auto& b = info->pMemoryBarriers[i];
        e.src_stages |= b.srcStageMask;
        e.src_access |= b.srcAccessMask;
        e.dst_stages |= b.dstStageMask;
        e.dst_access |= b.dstAccessMask;
    }
    for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
        const auto& b = info->pBufferMemoryBarriers[i];
        e.src_stages |= b.srcStageMask;
        e.src_access |= b.srcAccessMask;
        e.dst_stages |= b.dstStageMask;
        e.dst_access |= b.dstAccessMask;
    }
    push(e);
}

void VKAPI_PTR barrier2(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    logDependency(info);
    g_real_barrier2(cmd, info);
}

void VKAPI_PTR barrier2Khr(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    logDependency(info);
    g_real_barrier2_khr(cmd, info);
}

void VKAPI_PTR convert(VkCommandBuffer cmd, uint32_t count, const VkConvertCooperativeVectorMatrixInfoNV* infos) {
    Event e{};
    e.kind = Event::Convert;
    push(e);
    g_real_convert(cmd, count, infos);
}

PFN_vkVoidFunction VKAPI_PTR getDeviceProcAddr(VkDevice device, const char* name) {
    const PFN_vkVoidFunction real = g_real_gdpa(device, name);
    if (real == nullptr || name == nullptr) return real;
    if (std::strcmp(name, "vkCmdPipelineBarrier2") == 0) {
        g_real_barrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(real);
        return reinterpret_cast<PFN_vkVoidFunction>(&barrier2);
    }
    if (std::strcmp(name, "vkCmdPipelineBarrier2KHR") == 0) {
        g_real_barrier2_khr = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(real);
        return reinterpret_cast<PFN_vkVoidFunction>(&barrier2Khr);
    }
    if (std::strcmp(name, "vkCmdConvertCooperativeVectorMatrixNV") == 0) {
        g_real_convert = reinterpret_cast<PFN_vkCmdConvertCooperativeVectorMatrixNV>(real);
        return reinterpret_cast<PFN_vkVoidFunction>(&convert);
    }
    return real;
}

PFN_vkVoidFunction VKAPI_PTR getInstanceProcAddr(VkInstance instance, const char* name) {
    if (name != nullptr && std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        g_real_gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(g_real_gipa(instance, name));
        return g_real_gdpa != nullptr ? reinterpret_cast<PFN_vkVoidFunction>(&getDeviceProcAddr) : nullptr;
    }
    return g_real_gipa(instance, name);
}

bool covers(VkPipelineStageFlags2 mask, VkPipelineStageFlags2 stage) {
    return (mask & (stage | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) != 0;
}

bool coversCopy(VkPipelineStageFlags2 mask) {
    return covers(mask, VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
}

bool hasWrite(VkAccessFlags2 access) {
    return (access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)) != 0;
}

bool hasRead(VkAccessFlags2 access) {
    return (access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT)) != 0;
}

} // namespace barrier_spy
#endif // VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME

} // namespace

TEST_CASE("ShaderLibrary: SPIR-V read from a directory, given by the host, checked by name and content") {
    using cyntc::runtime::ShaderLibrary;
    const auto programs = cyntc::runtime::spirvPrograms();
    REQUIRE(programs.size() == 9u);
    CHECK(cyntc::runtime::findSpirvProgram("mode_a_fp16") != nullptr);
    CHECK(cyntc::runtime::findSpirvProgram("encode_forward") == nullptr); // a CyNNL program

    ShaderLibrary lib;
    // Unknown name / not SPIR-V.
    const uint32_t junk[5] = {0x01020304u, 0, 0, 0, 0};
    CHECK_FALSE(lib.add("not_a_program", cyntc::runtime::embeddedSpirv("mode_a_fp16")).ok());
    CHECK_FALSE(lib.add("mode_a_fp16", junk).ok());
    const std::byte odd[3]{};
    CHECK_FALSE(lib.addBytes("mode_a_fp16", odd).ok());
    CHECK(lib.size() == 0u);

#ifdef CYNTC_TEST_SPIRV_DIR
    auto n = lib.loadDirectory(CYNTC_TEST_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE_MESSAGE(n.ok(), n.status().message);
    CHECK(n.value() == programs.size());
    CHECK(lib.size() == programs.size());
    for (const auto& p : programs) {
        const auto words = lib.spirv(p.name);
        CHECK(words.size() > 5u);
        CHECK(words[0] == 0x07230203u); // SPIR-V magic
        if (cyntc::runtime::hasEmbeddedSpirv()) {
            const auto emb = cyntc::runtime::embeddedSpirv(p.name);
            REQUIRE(emb.size() == words.size());
            CHECK(std::memcmp(emb.data(), words.data(), words.size_bytes()) == 0);
        }
    }
    // A missing directory: an error with requireAll, nothing read without.
    CHECK_FALSE(lib.loadDirectory("does/not/exist", true).ok());
    auto none = lib.loadDirectory("does/not/exist", false);
    REQUIRE(none.ok());
    CHECK(none.value() == 0u);
#endif
    lib.clear();
    CHECK(lib.size() == 0u);
    CHECK(lib.spirv("mode_a_fp16").empty());
}

TEST_CASE("Recorded asset upload + Mode C decode in one host command buffer match the synchronous helpers") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    auto& rt = ctx.runtime;

    constexpr uint32_t W = 64, H = 64;
    const auto asset = encodeSmall(W, H);
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(rt, &err), err);

    // Reference: synchronous upload.
    cyntc::runtime::GpuAsset ref_asset{};
    REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ref_asset, true, &err), err);

    // Record form: createAsset (no GPU work) + host staging + recordAssetUpload.
    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(rt.createAsset(asset, gpu_asset, true, &err), err);
    REQUIRE(gpu_asset.upload_staging_bytes > 0u);
    cyntc::runtime::GpuBuffer staging{};
    REQUIRE_MESSAGE(rt.createBuffer(gpu_asset.upload_staging_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory,
                                    staging, &err), err);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
    cynnl::vk::StagingRange range{};
    range.buffer = {staging.buffer, 0, staging.size};
    range.mapped = mapped;

    // A staging range that is too small is refused before anything is recorded.
    {
        cynnl::vk::StagingRange small = range;
        small.buffer.size = gpu_asset.upload_staging_bytes - 1u;
        std::string e;
        CHECK_FALSE(rt.recordAssetUpload(VK_NULL_HANDLE, asset, gpu_asset, small, &e));
        CHECK_FALSE(e.empty());
    }

    const bool bc = rt.capabilities().supports_bc_textures;
    cyntc::runtime::FullMultiDecompressOptions opts{};
    opts.backend = ModeABackend::Fp16;
    opts.use_bc7_hints = false;
    cyntc::runtime::TileOutputTarget ot{};
    ot.format_override = cyntc::DesktopFormat::BC7;
    ot.use_bc7_hints = false;
    opts.outputs = {ot};

    cyntc::runtime::FullDecodeJob job{};
    cyntc::runtime::GpuBuffer rb{};
    const VkDeviceSize image_bytes = static_cast<VkDeviceSize>(W / 4) * (H / 4) * 16u;
    if (bc) {
        REQUIRE_MESSAGE(decomp.prepareFullPack(gpu_asset, opts, job, &err), err);
        REQUIRE(job.images.size() == 1u);
        REQUIRE_MESSAGE(rt.createBuffer(image_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostMemory, rb, &err), err);
    }
    // One frame: upload, decode, readback; CyNTC submits nothing.
    REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        if (!rt.recordAssetUpload(cmd, asset, gpu_asset, range, &err)) return false;
        if (bc) {
            if (!decomp.recordFullPack(cmd, gpu_asset, job, &err)) return false;
            recordImageReadback(cmd, job.images[0].image, W, H, rb.buffer);
        }
        return true;
    }));
    vkUnmapMemory(ctx.device, staging.memory);
    rt.destroyBuffer(staging);

    // The uploaded asset decodes to the same blocks as the synchronously uploaded one.
    cyntc::runtime::TileDecompressParams p{};
    p.tile_blocks_x = W / 4;
    p.tile_blocks_y = H / 4;
    p.format_override = cyntc::DesktopFormat::BC7;
    p.backend = ModeABackend::Fp16;
    p.use_bc7_hints = false;
    std::vector<uint8_t> blocks_ref, blocks_rec;
    REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(ref_asset, p, ctx.compute_queue, ctx.command_pool, blocks_ref,
                                                      nullptr, &err), err);
    REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(gpu_asset, p, ctx.compute_queue, ctx.command_pool, blocks_rec,
                                                      nullptr, &err), err);
    REQUIRE(blocks_ref.size() == blocks_rec.size());
    CHECK(std::memcmp(blocks_ref.data(), blocks_rec.data(), blocks_ref.size()) == 0);

    if (bc) {
        // The recorded Mode C image holds the same blocks as the synchronous helper's image.
        const auto rec_img = readHostBuffer(ctx, rb, image_bytes);
        std::vector<cyntc::runtime::GpuCompressedImage> sync_images;
        REQUIRE_MESSAGE(decomp.decompressFullPackToImages(ref_asset, opts, ctx.compute_queue, ctx.command_pool,
                                                          sync_images, nullptr, &err), err);
        REQUIRE(sync_images.size() == 1u);
        cyntc::runtime::GpuBuffer rb2{};
        REQUIRE_MESSAGE(rt.createBuffer(image_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostMemory, rb2, &err), err);
        REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            recordImageReadback(cmd, sync_images[0].image, W, H, rb2.buffer);
            return true;
        }));
        const auto sync_img = readHostBuffer(ctx, rb2, image_bytes);
        CHECK(std::memcmp(rec_img.data(), sync_img.data(), rec_img.size()) == 0);
        CHECK(std::memcmp(rec_img.data(), blocks_rec.data(), rec_img.size()) == 0);
        for (auto& img : sync_images) rt.destroyCompressedImage(img);
        rt.destroyBuffer(rb2);
        rt.destroyBuffer(rb);
        decomp.releaseJob(job); // the frame completed (fence above)
        CHECK(job.images.empty());
        CHECK(job.set == VK_NULL_HANDLE);
    } else {
        MESSAGE("textureCompressionBC not enabled: Mode C image part skipped");
    }

    decomp.shutdown();
    rt.destroyAsset(gpu_asset);
    rt.destroyAsset(ref_asset);
}

#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
TEST_CASE("Recorded asset upload: the barriers around the weight conversion cover its pipeline stage") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    if (!ctx.runtime.capabilities().supports_coop_vec_optimal_layout) {
        MESSAGE("no cooperative-vector optimal layout on this device / path: no weight conversion to check");
        return;
    }
    namespace spy = barrier_spy;
    spy::g_real_gipa = vkGetInstanceProcAddr; // volk's, as the test context gives it to CyNNL
    spy::g_count = 0;
    spy::g_overflow = false;
    spy::g_recording = false;
    // A CyNNL context whose device table goes through the spy (volkLoadDeviceTable).
    auto spy_ctx = ctx.createCynnlContext(ctx.requirements.featureChain(), ctx.force_common, ctx.force_common,
                                          &spy::getInstanceProcAddr);
    // CyNNL left volk's loader pointers on the spy: give them back before anything else.
    volkInitializeCustom(spy::g_real_gipa);
    volkLoadInstanceOnly(ctx.instance);
    REQUIRE_MESSAGE(spy_ctx.ok(), spy_ctx.status().message);
    REQUIRE(spy::g_real_convert != nullptr);
    REQUIRE((spy::g_real_barrier2 != nullptr || spy::g_real_barrier2_khr != nullptr));

    {
        cyntc::runtime::VulkanRuntime rt;
        REQUIRE_MESSAGE(rt.init(ctx.runtimeInfo(spy_ctx.value()), &err), err);
        const auto asset = encodeSmall(32, 32);
        cyntc::runtime::GpuAsset gpu_asset{};
        REQUIRE_MESSAGE(rt.createAsset(asset, gpu_asset, true, &err), err);
        REQUIRE(gpu_asset.coopvec_optimal_layout);
        cyntc::runtime::GpuBuffer staging{};
        REQUIRE_MESSAGE(rt.createBuffer(gpu_asset.upload_staging_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory,
                                        staging, &err), err);
        void* mapped = nullptr;
        REQUIRE(vkMapMemory(ctx.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
        cynnl::vk::StagingRange range{};
        range.buffer = {staging.buffer, 0, staging.size};
        range.mapped = mapped;

        spy::g_recording = true;
        const bool submitted = ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            return rt.recordAssetUpload(cmd, asset, gpu_asset, range, &err);
        });
        spy::g_recording = false;
        vkUnmapMemory(ctx.device, staging.memory);
        rt.destroyBuffer(staging);
        CHECK_MESSAGE(submitted, err);
        REQUIRE_FALSE(spy::g_overflow);

        // Exactly one conversion, with a barrier on each side.
        uint32_t convert_at = spy::kMaxEvents;
        uint32_t converts = 0;
        for (uint32_t i = 0; i < spy::g_count; ++i) {
            if (spy::g_events[i].kind == spy::Event::Convert) {
                convert_at = i;
                ++converts;
            }
        }
        REQUIRE(converts == 1u);
        REQUIRE(convert_at > 0u);
        REQUIRE(convert_at + 1u < spy::g_count);
        const spy::Event& before = spy::g_events[convert_at - 1u];
        const spy::Event& after = spy::g_events[convert_at + 1u];
        REQUIRE(before.kind == spy::Event::Barrier);
        REQUIRE(after.kind == spy::Event::Barrier);
        // Copies into the row-major weights -> the conversion that reads them.
        CHECK(spy::coversCopy(before.src_stages));
        CHECK(spy::hasWrite(before.src_access));
        CHECK(spy::covers(before.dst_stages, VK_PIPELINE_STAGE_2_CONVERT_COOPERATIVE_VECTOR_MATRIX_BIT_NV));
        CHECK(spy::hasRead(before.dst_access));
        // The conversion's writes (weights in the device's layout) -> any later use.
        CHECK(spy::covers(after.src_stages, VK_PIPELINE_STAGE_2_CONVERT_COOPERATIVE_VECTOR_MATRIX_BIT_NV));
        CHECK(spy::coversCopy(after.src_stages));
        CHECK(spy::hasWrite(after.src_access));
        CHECK((after.dst_stages & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0);

        rt.destroyAsset(gpu_asset);
        rt.shutdown();
    }
}
#endif // VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME

TEST_CASE("Mode B SVT record form: tiles recorded into the host's frame, per-frame scratch regions") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    if (!ctx.runtime.capabilities().supports_bc_textures) {
        MESSAGE("textureCompressionBC not enabled: SVT atlas unavailable, skipping");
        return;
    }
    auto& rt = ctx.runtime;
    const auto asset = encodeSmall(256, 256);
    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(rt, &err), err);

    cyntc::runtime::SvtCacheCreateInfo cci{};
    cci.slots_x = 4;
    cci.slots_y = 4;
    cci.max_in_flight = 1;
    {
        // Without frames_in_flight the record form is refused.
        cyntc::runtime::SvtPageCache c;
        REQUIRE_MESSAGE(c.init(rt, cci, &err), err);
        VkDescriptorSet s = decomp.allocateAndUpdateSet(gpu_asset, c.scratchBuffer(), false, &err);
        REQUIRE(s != VK_NULL_HANDLE);
        cyntc::runtime::SvtPageSlot slot{};
        std::string e;
        c.beginFrame(0);
        CHECK_FALSE(c.recordStreamTile(reinterpret_cast<VkCommandBuffer>(1), decomp, gpu_asset, s, {}, slot, &e));
        CHECK_FALSE(e.empty());
        decomp.freeSet(s);
        // One of the two set without the other.
        cyntc::runtime::SvtCacheCreateInfo bad = cci;
        bad.frames_in_flight = 2;
        cyntc::runtime::SvtPageCache c2;
        CHECK_FALSE(c2.init(rt, bad, &e));
    }
    cci.frames_in_flight = 2;
    cci.max_tiles_per_frame = 2;
    cyntc::runtime::SvtPageCache cache;
    REQUIRE_MESSAGE(cache.init(rt, cci, &err), err);
    // The host's descriptor set (Fp16 backend: regular layout).
    VkDescriptorSet set = decomp.allocateAndUpdateSet(gpu_asset, cache.scratchBuffer(), false, &err);
    REQUIRE_MESSAGE(set != VK_NULL_HANDLE, err);

    const uint32_t tile_blocks = cache.physicalTileSize() / 4;
    std::vector<cyntc::runtime::SvtPageSlot> slots;
    std::vector<cyntc::runtime::SvtTileRequest> reqs;
    for (uint32_t frame = 0; frame < 2; ++frame) {
        cache.beginFrame(frame);
        REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            for (uint32_t t = 0; t < 2; ++t) {
                cyntc::runtime::SvtTileRequest req{};
                req.virtual_tile_x = t;
                req.virtual_tile_y = frame;
                req.backend = ModeABackend::Fp16;
                req.use_bc7_hints = false;
                cyntc::runtime::SvtPageSlot slot{};
                if (!cache.recordStreamTile(cmd, decomp, gpu_asset, set, req, slot, &err)) return false;
                CHECK(slot.ticket.value == 0u); // the host's submission writes it
                slots.push_back(slot);
                reqs.push_back(req);
            }
            // A third tile exceeds max_tiles_per_frame (nothing recorded).
            cyntc::runtime::SvtPageSlot extra{};
            std::string e;
            CHECK_FALSE(cache.recordStreamTile(cmd, decomp, gpu_asset, set, reqs.back(), extra, &e));
            CHECK_FALSE(e.empty());
            return true;
        }));
    }
    CHECK(cache.lastSubmitted().value == 0u); // the cache submitted nothing

    // Read the atlas back and compare every slot with the block decoder.
    const auto& atlas = cache.physicalCacheImage();
    const uint32_t atlas_bx = atlas.width / 4, atlas_by = atlas.height / 4;
    const VkDeviceSize atlas_bytes = static_cast<VkDeviceSize>(atlas_bx) * atlas_by * 16u;
    cyntc::runtime::GpuBuffer rb{};
    REQUIRE_MESSAGE(rt.createBuffer(atlas_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostMemory, rb, &err), err);
    REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        recordImageReadback(cmd, atlas.image, atlas.width, atlas.height, rb.buffer);
        return true;
    }));
    const auto atlas_blocks = readHostBuffer(ctx, rb, atlas_bytes);
    for (size_t i = 0; i < slots.size(); ++i) {
        cyntc::runtime::TileDecompressParams p{};
        p.tile_origin_px_x = static_cast<int32_t>(reqs[i].virtual_tile_x * cci.logical_tile_size) - 4;
        p.tile_origin_px_y = static_cast<int32_t>(reqs[i].virtual_tile_y * cci.logical_tile_size) - 4;
        p.tile_blocks_x = tile_blocks;
        p.tile_blocks_y = tile_blocks;
        p.format_override = cyntc::DesktopFormat::BC7;
        p.backend = ModeABackend::Fp16;
        p.use_bc7_hints = false;
        std::vector<uint8_t> ref;
        REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(gpu_asset, p, ctx.compute_queue, ctx.command_pool, ref,
                                                          nullptr, &err), err);
        size_t bad_rows = 0;
        const uint32_t sbx = slots[i].physical_px_x / 4, sby = slots[i].physical_px_y / 4;
        for (uint32_t y = 0; y < tile_blocks; ++y) {
            const uint8_t* a = atlas_blocks.data() + (static_cast<size_t>(sby + y) * atlas_bx + sbx) * 16;
            const uint8_t* r = ref.data() + static_cast<size_t>(y) * tile_blocks * 16;
            if (std::memcmp(a, r, static_cast<size_t>(tile_blocks) * 16) != 0) ++bad_rows;
        }
        INFO("tile " << i);
        CHECK(bad_rows == 0);
    }
    rt.destroyBuffer(rb);
    decomp.freeSet(set);
    cache.shutdown();
    decomp.shutdown();
    rt.destroyAsset(gpu_asset);
}

TEST_CASE("Device-address buffers: inlineAddresses of an asset") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    const auto& caps = ctx.cynnl.capabilities();
    auto rci = ctx.runtimeInfo();
    rci.device_address_buffers = true;
    cyntc::runtime::VulkanRuntime rt;
    if (!caps.supportsBufferDeviceAddress || !caps.supportsInt64) {
        CHECK_FALSE(rt.init(rci, &err));
        MESSAGE("bufferDeviceAddress / shaderInt64 not enabled: " << err);
        return;
    }
    REQUIRE_MESSAGE(rt.init(rci, &err), err);
    CHECK(rt.capabilities().supports_device_addresses);
    CHECK_FALSE(ctx.runtime.capabilities().supports_device_addresses);

    const auto asset = encodeSmall(32, 32);
    cyntc::runtime::GpuAsset ga{};
    REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
    const auto a = rt.inlineAddresses(ga);
    CHECK(a.asset_info != 0u);
    CHECK(a.mip_grids != 0u);
    CHECK(a.latents != 0u);
    CHECK(a.channel_norms != 0u);
    CHECK(a.layers != 0u);
    CHECK(a.fp16_params != 0u);
    CHECK(a.latents == ga.latent_ssbo.device_address);
    // Without the option: all zero.
    cyntc::runtime::GpuAsset gb{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gb, true, &err), err);
    const auto z = ctx.runtime.inlineAddresses(gb);
    CHECK(z.latents == 0u);
    CHECK(z.asset_info == 0u);
    ctx.runtime.destroyAsset(gb);
    rt.destroyAsset(ga);
    rt.shutdown();
}

TEST_CASE("Shutdown gives back every host allocation and all device memory (host callbacks, CyNNL stats)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    const auto asset = encodeSmall(64, 64);

    // One run of the whole life cycle: runtime, pipelines, asset, decode, SVT, then shutdown. The work
    // goes through a command pool of its own, destroyed at the end: a pool keeps the memory of the
    // command buffers freed into it (the host's memory, not the runtime's).
    const auto run_once = [&](uint64_t total_before, const cynnl::vk::DeviceMemoryStats& dev_before) {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = ctx.compute_queue_family;
        VkCommandPool pool = VK_NULL_HANDLE;
        REQUIRE(vkCreateCommandPool(ctx.device, &cpci, ctx.allocator.callbacks(), &pool) == VK_SUCCESS);
        {
            cyntc::runtime::VulkanRuntime rt;
            REQUIRE_MESSAGE(rt.init(ctx.runtimeInfo(), &err), err);
            cyntc::runtime::ModeAPipeline mode_a;
            REQUIRE_MESSAGE(mode_a.init(rt, &err), err);
            cyntc::runtime::TileDecompressor decomp;
            REQUIRE_MESSAGE(decomp.init(rt, &err), err);
            cyntc::runtime::GpuAsset ga{};
            REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, pool, ga, true, &err), err);
            cyntc::runtime::TileDecompressParams p{};
            p.tile_blocks_x = 16;
            p.tile_blocks_y = 16;
            p.format_override = cyntc::DesktopFormat::BC7;
            std::vector<uint8_t> blocks;
            REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(ga, p, ctx.compute_queue, pool, blocks, nullptr, &err), err);
            if (rt.capabilities().supports_bc_textures) {
                cyntc::runtime::SvtCacheCreateInfo cci{};
                cci.slots_x = 2;
                cci.slots_y = 2;
                cci.frames_in_flight = 1;
                cci.max_tiles_per_frame = 1;
                cyntc::runtime::SvtPageCache cache;
                REQUIRE_MESSAGE(cache.init(rt, cci, &err), err);
                cyntc::runtime::SvtPageSlot slot{};
                REQUIRE_MESSAGE(cache.streamTileAsync(decomp, ga, {}, ctx.compute_queue, pool, slot, nullptr, &err), err);
                REQUIRE_MESSAGE(cache.waitIdle(&err), err);
            }
            CHECK(ctx.allocator.totalAllocations() > total_before); // the runtime used the host's callbacks
            CHECK(ctx.cynnl.deviceMemoryStats().allocatedBytes > dev_before.allocatedBytes);
            rt.destroyAsset(ga);
            decomp.shutdown();
            mode_a.shutdown();
            rt.shutdown();
        }
        vkDestroyCommandPool(ctx.device, pool, ctx.allocator.callbacks());
        REQUIRE(vkDeviceWaitIdle(ctx.device) == VK_SUCCESS);
    };

    REQUIRE(vkDeviceWaitIdle(ctx.device) == VK_SUCCESS);
    // A first run warms the driver up: some drivers (lavapipe) keep device-lifetime state created on
    // first use (shader compiler, queue submission objects). A leak of the runtime would come back with
    // every run; such state does not, so the second run must give back everything it took.
    run_once(ctx.allocator.totalAllocations(), ctx.cynnl.deviceMemoryStats());

    const int64_t live_before = ctx.allocator.liveAllocations();
    int64_t scope_before[5];
    for (uint32_t i = 0; i < 5; ++i) scope_before[i] = ctx.allocator.liveAllocations(static_cast<VkSystemAllocationScope>(i));
    const int64_t bytes_before = ctx.allocator.liveBytes();
    const auto dev_before = ctx.cynnl.deviceMemoryStats();
    run_once(ctx.allocator.totalAllocations(), dev_before);
    for (uint32_t i = 0; i < 5; ++i) {
        INFO("VkSystemAllocationScope " << i);
        CHECK(ctx.allocator.liveAllocations(static_cast<VkSystemAllocationScope>(i)) == scope_before[i]);
    }
    CHECK(ctx.allocator.liveAllocations() == live_before);
    CHECK(ctx.allocator.liveBytes() == bytes_before);
    const auto dev_after = ctx.cynnl.deviceMemoryStats();
    CHECK(dev_after.allocatedBytes == dev_before.allocatedBytes);
    CHECK(dev_after.allocationCount == dev_before.allocationCount);
}

