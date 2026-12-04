#include <cyntc/encode/encoder.hpp>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include "trainer_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <new>
#include <string>

namespace cyntc {

ClusterEncodeReport encodeTextureCluster(
    const EncodeConfig& raw_config,
    const std::vector<std::vector<FloatImage>>& cluster_materials,
    std::vector<CntcAsset>& out_assets) {
    ClusterEncodeReport crep{};
    const auto t_start = std::chrono::steady_clock::now();

    // Each material is trained as one entry of prep.mips (private latent grids, lod_norm = 0),
    // so a cluster holds at most kMaxMips materials, each encoded without mipmaps.
    const size_t M = cluster_materials.size();
    if (M == 0 || M > kMaxMips) {
        crep.error = "Cluster size must be in [1..16]";
        return crep;
    }
    const auto& first_mat = cluster_materials[0];
    if (first_mat.empty()) {
        crep.error = "Empty material in cluster";
        return crep;
    }
    uint32_t total_channels = 0;
    for (const auto& img : first_mat) total_channels += img.channels;
    if (total_channels == 0 || total_channels > kMaxChannels) {
        crep.error = "Cluster total channels out of range [1..16]";
        return crep;
    }

    EncodeConfig cfg = raw_config;
    resolveEncodeConfigDefaults(cfg, total_channels);
    if (!detail::validateEncodeConfig(cfg, crep.error) || !detail::chooseBackend(cfg, crep.error)) {
        return crep;
    }

    try {
        detail::PreparedTrainingData prep{};
        prep.config = cfg;
        prep.width = first_mat[0].width;
        prep.height = first_mat[0].height;
        prep.num_channels = total_channels;
        prep.is_cluster_mode = true;
        prep.channel_weights.assign(total_channels, 1.0f);

        // Per-material texture descriptors: same channel layout, own normalization (HDR ranges).
        std::vector<std::vector<CntcTextureDesc>> descs(M);
        for (size_t m = 0; m < M; ++m) {
            const auto& mat = cluster_materials[m];
            if (mat.size() != first_mat.size()) {
                crep.error = "All materials in cluster must have identical texture counts";
                return crep;
            }
            for (size_t ti = 0; ti < mat.size(); ++ti) {
                if (mat[ti].channels != first_mat[ti].channels) {
                    crep.error = "Material channel layout mismatch inside cluster";
                    return crep;
                }
            }
            if (!detail::appendMaterial(cfg, mat, 1u, prep, descs[m], crep.error)) {
                crep.error = "Material " + std::to_string(m) + ": " + crep.error;
                return crep;
            }
        }
        prep.texture_descs = descs[0];
        if (!detail::finalizePreparedData(prep, crep.error)) {
            return crep;
        }

        // Jointly train the shared MLP + M private latent grid sets.
        detail::TrainedParams trained = detail::trainPrepared(prep);
        if (!trained.ok) {
            crep.error = trained.error;
            return crep;
        }

        // Pack once to get the canonical quantized shared MLP payload, then split per material.
        CntcAsset full_packed{};
        detail::packTrainedAsset(prep, trained, full_packed);

        std::vector<CntcAsset> assets(M);
        crep.asset_reports.resize(M);
        for (size_t m = 0; m < M; ++m) {
            auto& a = assets[m];
            const auto& tm = prep.mips[m];
            const auto& full_mg = full_packed.mip_grids[m];

            a.header.width = tm.width;
            a.header.height = tm.height;
            a.header.num_channels = static_cast<uint16_t>(total_channels);
            a.header.num_textures = static_cast<uint16_t>(descs[m].size());
            a.header.num_mips = 1;
            a.header.num_mlps = 1;
            a.header.flags = kFileFlagSharedMlpBank | (cfg.compress_chunks ? kFileFlagCompressedChunks : 0u);
            a.textures = descs[m];

            a.grid_header = full_packed.grid_header;
            a.grid_header.num_mips = 1;
            a.grid_header.mlp_id = cfg.mlp_id;

            // Material m's private G0 & G1 latents only
            const uint32_t g0_sz = full_mg.g0_byte_size;
            const uint32_t g1_off = alignUp(g0_sz, kSectionAlign);
            const uint32_t g1_sz = full_mg.g1_byte_size;
            a.latent_data.assign(alignUp(g1_off + g1_sz, kSectionAlign), 0u);
            std::memcpy(a.latent_data.data(), full_packed.latent_data.data() + full_mg.g0_byte_offset, g0_sz);
            std::memcpy(a.latent_data.data() + g1_off, full_packed.latent_data.data() + full_mg.g1_byte_offset, g1_sz);

            CntcMipGridDesc mg = full_mg;
            mg.g0_byte_offset = 0;
            mg.g1_byte_offset = g1_off;
            a.mip_grids = {mg};

            // Bit-identical shared MLP header & payload
            a.mlp_headers = full_packed.mlp_headers;
            a.mlp_payload = full_packed.mlp_payload;

            if (cfg.generate_bc7_hints) {
                Bc7HintsTable hints{};
                detail::appendBc7HintsCpu(prep, descs[m], static_cast<uint32_t>(m), static_cast<uint32_t>(m) + 1u, hints);
                if (!hints.entries.empty()) {
                    attachBc7HintsChunk(a, hints);
                }
            }

            std::vector<uint8_t> bytes;
            if (auto sres = serializeAsset(a, bytes); !sres) {
                crep.error = "Material " + std::to_string(m) + ": " + sres.error;
                return crep;
            }

            auto& ar = crep.asset_reports[m];
            ar.ok = true;
            ar.backend_used = cfg.backend;
            ar.device_name = trained.device_name;
            ar.width = tm.width;
            ar.height = tm.height;
            ar.num_channels = total_channels;
            ar.num_mips = 1;
            ar.steps_executed = cfg.num_steps;
            ar.final_loss = trained.final_loss;
            detail::fillSizeReport(ar, a, bytes.size());
            // Training used lod_norm = 0 for every material, exactly like a 1-mip asset decode.
            detail::fillQualityReport(ar, a, prep.target_pixels.data() + tm.target_float_offset);
        }

        out_assets = std::move(assets);
        crep.ok = true;
        crep.backend_used = cfg.backend;
        crep.device_name = trained.device_name;
        crep.shared_mlp_id = cfg.mlp_id;
    } catch (const std::bad_alloc&) {
        crep = {};
        crep.error = "Out of memory while encoding the cluster";
        return crep;
    }
    const auto t_end = std::chrono::steady_clock::now();
    crep.total_encode_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return crep;
}

} // namespace cyntc
