// SPDX-License-Identifier: MIT
// LG200 (2K3000) ggml backend backed by the shared lggpu-rt C/C++ runtime.

#include "ggml-lg200.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include "lggpu_blas.h"
#include "lggpu_rt.h"

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int64_t kLg200KMax = 18944;

size_t env_bytes_mb(const char * name, size_t def_mb) {
    const char * s = std::getenv(name);
    if (s && *s) {
        char * end = nullptr;
        long mb = std::strtol(s, &end, 10);
        if (end && *end == '\0' && mb >= 16) {
            return static_cast<size_t>(mb) << 20;
        }
    }
    return def_mb << 20;
}

bool env_flag(const char * name, bool def_val) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return def_val;
    }
    return s[0] != '0';
}

int64_t env_i64(const char * name, int64_t def_val) {
    const char * s = std::getenv(name);
    if (s && *s) {
        char * end = nullptr;
        long long v = std::strtoll(s, &end, 10);
        if (end && *end == '\0') {
            return static_cast<int64_t>(v);
        }
    }
    return def_val;
}

ggml_guid_t lg200_guid() {
    static const ggml_guid guid = {
        0x6c, 0x67, 0x32, 0x30, 0x30, 0x6b, 0x63, 0x64,
        0x2d, 0x72, 0x74, 0x00, 0x00, 0x00, 0x00, 0x01
    };
    return const_cast<ggml_guid_t>(&guid);
}

bool lg200_op_is_view_like(enum ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool lg200_type_is_w4(enum ggml_type t, int64_t k) {
    if (!env_flag("LG200_NATIVE_W4", false)) {
        return false;
    }
    if ((k % 128) != 0) {
        return false;
    }
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K ||
           t == GGML_TYPE_Q4_1 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS;
}

// ---------------------------------------------------------------------------
// Weight conversion cache (GGUF quant -> contiguous row-wise i8 or q4+scales)

enum class PackKind {
    NONE = 0,
    I8,
    Q4,
};

struct ProfStats {
    std::atomic<uint64_t> conv_ns{0}, conv_cnt{0};
    std::atomic<uint64_t> gemv_i8_ns{0}, gemv_i8_cnt{0};
    std::atomic<uint64_t> gemv_merged_ns{0}, gemv_merged_cnt{0}, gemv_merged_nodes{0};
    std::atomic<uint64_t> gemm_w8_ns{0}, gemm_w8_cnt{0};
    std::atomic<uint64_t> fb_w8_ns{0}, fb_w8_cnt{0};
    std::atomic<uint64_t> gc_ns{0}, gc_cnt{0};
} g_prof;

uint64_t prof_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

void prof_dump_atexit() {
    if (!env_flag("LG200_PROFILE", false)) return;
    std::fprintf(stderr,
        "LG200_PROF: gc=%llu (%.1f ms) conv=%llu (%.1f ms) gemv_i8=%llu (%.1f ms) gemv_merged=%llu/%llu (%.1f ms) gemm_w8=%llu (%.1f ms) fb_w8=%llu (%.1f ms)\n",
        (unsigned long long)g_prof.gc_cnt.load(), g_prof.gc_ns.load() / 1e6,
        (unsigned long long)g_prof.conv_cnt.load(), g_prof.conv_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_i8_cnt.load(), g_prof.gemv_i8_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_merged_cnt.load(),
        (unsigned long long)g_prof.gemv_merged_nodes.load(),
        g_prof.gemv_merged_ns.load() / 1e6,
        (unsigned long long)g_prof.gemm_w8_cnt.load(), g_prof.gemm_w8_ns.load() / 1e6,
        (unsigned long long)g_prof.fb_w8_cnt.load(), g_prof.fb_w8_ns.load() / 1e6);
}

void invalidate_merged_for_i8(const int8_t * ptr);

struct CachedWeight {
    const void * src = nullptr;
    enum ggml_type type = GGML_TYPE_COUNT;
    int64_t n = 0;
    int64_t k = 0;
    PackKind kind = PackKind::NONE;
    std::vector<int8_t> w_i8;
    std::vector<float> scale;
    std::vector<uint8_t> w_q4;
    size_t bytes = 0;
};

struct WeightCache {
    std::mutex mu;
    std::list<CachedWeight> lru;
    std::unordered_map<const void *, std::list<CachedWeight>::iterator> index;
    size_t total_bytes = 0;

    static void forget_cached_weight(const CachedWeight & cw) {
        if (cw.kind == PackKind::I8 && !cw.w_i8.empty()) {
            invalidate_merged_for_i8(cw.w_i8.data());
            lggpu_blas_forget_weight(cw.w_i8.data());
        } else if (cw.kind == PackKind::Q4 && !cw.w_q4.empty()) {
            lggpu_blas_forget_weight(cw.w_q4.data());
        }
    }

    void invalidate_range(uintptr_t lo, uintptr_t hi) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lru.begin(); it != lru.end();) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(it->src);
            if (p >= lo && p < hi) {
                forget_cached_weight(*it);
                total_bytes -= it->bytes;
                index.erase(it->src);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
    }

    const CachedWeight * get_or_build(const struct ggml_tensor * src0) {
        const void * src = src0->data;
        const int64_t k = src0->ne[0];
        const int64_t n = src0->ne[1];
        const enum ggml_type type = src0->type;
        if (!src || k <= 0 || n <= 0) {
            return nullptr;
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = index.find(src);
            if (it != index.end()) {
                auto lit = it->second;
                if (lit->type == type && lit->n == n && lit->k == k) {
                    lru.splice(lru.begin(), lru, lit);
                    return &(*lit);
                }
                forget_cached_weight(*lit);
                total_bytes -= lit->bytes;
                index.erase(it);
                lru.erase(lit);
            }
        }

        const struct ggml_type_traits * tr = ggml_get_type_traits(type);
        if (!tr || !tr->to_float || tr->blck_size <= 0 || (k % tr->blck_size) != 0) {
            return nullptr;
        }
        const uint64_t ct0 = prof_now_ns();
        const size_t row_bytes = src0->nb[1];
        const uint8_t * raw = static_cast<const uint8_t *>(src);

        CachedWeight entry;
        entry.src = src;
        entry.type = type;
        entry.n = n;
        entry.k = k;

        if (lg200_type_is_w4(type, k)) {
            entry.kind = PackKind::Q4;
            const int64_t groups = k / 128;
            entry.w_q4.resize(static_cast<size_t>(n) * static_cast<size_t>(k / 2));
            entry.scale.resize(static_cast<size_t>(n) * static_cast<size_t>(groups));
#ifdef _OPENMP
#pragma omp parallel if (n >= 64)
#endif
            {
                std::vector<float> tmp(static_cast<size_t>(k));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < n; ++r) {
                    tr->to_float(raw + static_cast<size_t>(r) * row_bytes, tmp.data(), k);
                    uint8_t * dst_q = entry.w_q4.data() + static_cast<size_t>(r) * static_cast<size_t>(k / 2);
                    float * dst_s = entry.scale.data() + static_cast<size_t>(r) * static_cast<size_t>(groups);
                    for (int64_t g = 0; g < groups; ++g) {
                        const float * xg = tmp.data() + g * 128;
                        float max_pos = 0.0f;
                        float min_neg = 0.0f;
#if defined(__loongarch_sx)
                        using v4f = float __attribute__((vector_size(16)));
                        using v4i = int32_t __attribute__((vector_size(16)));
                        v4f vmax = {0.f, 0.f, 0.f, 0.f};
                        v4f vmin = {0.f, 0.f, 0.f, 0.f};
                        for (int64_t j = 0; j < 128; j += 8) {
                            v4f v0, v1;
                            std::memcpy(&v0, xg + j, 16);
                            std::memcpy(&v1, xg + j + 4, 16);
                            vmax = reinterpret_cast<v4f>(__lsx_vfmax_s(
                                reinterpret_cast<__m128>(vmax),
                                __lsx_vfmax_s(reinterpret_cast<__m128>(v0), reinterpret_cast<__m128>(v1))));
                            vmin = reinterpret_cast<v4f>(__lsx_vfmin_s(
                                reinterpret_cast<__m128>(vmin),
                                __lsx_vfmin_s(reinterpret_cast<__m128>(v0), reinterpret_cast<__m128>(v1))));
                        }
                        max_pos = std::max(std::max(vmax[0], vmax[1]), std::max(vmax[2], vmax[3]));
                        min_neg = std::min(std::min(vmin[0], vmin[1]), std::min(vmin[2], vmin[3]));
#else
                        for (int64_t j = 0; j < 128; ++j) {
                            const float v = xg[j];
                            if (v > max_pos) max_pos = v;
                            if (v < min_neg) min_neg = v;
                        }
#endif
                        const float sc_req = std::max(max_pos / 7.0f, -min_neg / 8.0f);
                        const float sc = (sc_req > 1e-8f) ? sc_req : 1e-8f;
                        const float inv = 1.0f / sc;
                        dst_s[g] = sc;
                        uint8_t * qout = dst_q + g * 64;
#if defined(__loongarch_sx)
                        const v4f inv_v = {inv, inv, inv, inv};
                        constexpr v4i kMin8 = {-8, -8, -8, -8};
                        constexpr v4i kMax7 = {7, 7, 7, 7};
                        const __m128i kMask0f = __lsx_vreplgr2vr_w(0x0f);
                        for (int64_t j = 0; j < 128; j += 8) {
                            v4f v0, v1;
                            std::memcpy(&v0, xg + j, 16);
                            std::memcpy(&v1, xg + j + 4, 16);
                            __m128i i0 = __lsx_vmax_w(
                                reinterpret_cast<__m128i>(kMin8),
                                __lsx_vmin_w(reinterpret_cast<__m128i>(kMax7),
                                             __lsx_vftint_w_s(reinterpret_cast<__m128>(v0 * inv_v))));
                            __m128i i1 = __lsx_vmax_w(
                                reinterpret_cast<__m128i>(kMin8),
                                __lsx_vmin_w(reinterpret_cast<__m128i>(kMax7),
                                             __lsx_vftint_w_s(reinterpret_cast<__m128>(v1 * inv_v))));
                            i0 = __lsx_vand_v(i0, kMask0f);
                            i1 = __lsx_vand_v(i1, kMask0f);
                            __m128i ev = __lsx_vpackev_w(i1, i0);
                            __m128i od = __lsx_vpackod_w(i1, i0);
                            __m128i packed_w = __lsx_vor_v(ev, __lsx_vslli_w(od, 4));
                            __m128i packed_b = __lsx_vpickev_b(
                                __lsx_vpickev_h(packed_w, packed_w),
                                __lsx_vpickev_h(packed_w, packed_w));
                            uint32_t w4 = static_cast<uint32_t>(__lsx_vpickve2gr_w(packed_b, 0));
                            std::memcpy(qout + j / 2, &w4, 4);
                        }
#else
                        for (int64_t j = 0; j < 128; j += 2) {
                            int q0 = static_cast<int>(std::lrintf(xg[j] * inv));
                            int q1 = static_cast<int>(std::lrintf(xg[j + 1] * inv));
                            q0 = std::max(-8, std::min(7, q0));
                            q1 = std::max(-8, std::min(7, q1));
                            qout[j / 2] = static_cast<uint8_t>((q0 & 0x0f) | ((q1 & 0x0f) << 4));
                        }
#endif
                    }
                }
            }
            entry.bytes = entry.w_q4.size() + entry.scale.size() * sizeof(float);
        } else {
            entry.kind = PackKind::I8;
            entry.w_i8.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
            entry.scale.resize(static_cast<size_t>(n));
#ifdef _OPENMP
#pragma omp parallel if (n >= 64)
#endif
            {
                std::vector<float> tmp(static_cast<size_t>(k));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < n; ++r) {
                    tr->to_float(raw + static_cast<size_t>(r) * row_bytes, tmp.data(), k);
                    lggpu_quant_rowwise_f32_i8(
                        tmp.data(),
                        entry.w_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(k),
                        entry.scale.data() + r,
                        1,
                        k);
                }
            }
            entry.bytes = entry.w_i8.size() + entry.scale.size() * sizeof(float);
        }

        const size_t cap = env_bytes_mb("LG200_WCACHE_MB", 2048);
        std::lock_guard<std::mutex> lk(mu);
        auto it = index.find(src);
        if (it != index.end()) {
            return &(*it->second);
        }
        while (!lru.empty() && total_bytes + entry.bytes > cap) {
            auto & victim = lru.back();
            forget_cached_weight(victim);
            total_bytes -= victim.bytes;
            index.erase(victim.src);
            lru.pop_back();
        }
        total_bytes += entry.bytes;
        lru.push_front(std::move(entry));
        index.emplace(src, lru.begin());
        g_prof.conv_ns += prof_now_ns() - ct0;
        g_prof.conv_cnt++;
        return &lru.front();
    }
} g_wcache;

struct MergedKey {
    int64_t k = 0;
    std::vector<const int8_t *> weights;

    bool operator==(const MergedKey & other) const {
        return k == other.k && weights == other.weights;
    }
};

struct MergedKeyHash {
    size_t operator()(const MergedKey & key) const {
        size_t h = std::hash<int64_t>{}(key.k);
        for (const int8_t * p : key.weights) {
            const size_t ph = std::hash<const void *>{}(p);
            h ^= ph + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct MergedWeight {
    MergedKey key;
    int64_t n_sum = 0;
    std::vector<int8_t> w_i8;
    std::vector<float> scale;
    size_t bytes = 0;
};

struct MergedGemvCache {
    std::mutex mu;
    std::list<std::shared_ptr<MergedWeight>> lru;
    std::unordered_map<MergedKey, std::list<std::shared_ptr<MergedWeight>>::iterator, MergedKeyHash> index;
    size_t total_bytes = 0;

    static void release_doomed(std::vector<std::shared_ptr<MergedWeight>> & doomed) {
        for (auto & entry : doomed) {
            if (entry && !entry->w_i8.empty()) {
                lggpu_blas_forget_weight(entry->w_i8.data());
            }
        }
        doomed.clear();
    }

    void invalidate_for_i8(const int8_t * ptr) {
        if (!ptr) {
            return;
        }
        std::vector<std::shared_ptr<MergedWeight>> doomed;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                const auto & ws = (*it)->key.weights;
                if (std::find(ws.begin(), ws.end(), ptr) != ws.end()) {
                    total_bytes -= (*it)->bytes;
                    index.erase((*it)->key);
                    doomed.push_back(std::move(*it));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
        }
        release_doomed(doomed);
    }

    std::shared_ptr<const MergedWeight> get_or_build(
        int64_t k,
        const std::vector<const CachedWeight *> & parts) {
        MergedKey key;
        key.k = k;
        key.weights.reserve(parts.size());
        int64_t n_sum = 0;
        for (const CachedWeight * cw : parts) {
            if (!cw || cw->kind != PackKind::I8 || cw->k != k || cw->n <= 0) {
                return nullptr;
            }
            key.weights.push_back(cw->w_i8.data());
            n_sum += cw->n;
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = index.find(key);
            if (it != index.end()) {
                lru.splice(lru.begin(), lru, it->second);
                return *(it->second);
            }
        }

        auto built = std::make_shared<MergedWeight>();
        built->key = key;
        built->n_sum = n_sum;
        built->w_i8.resize(static_cast<size_t>(n_sum) * static_cast<size_t>(k));
        built->scale.resize(static_cast<size_t>(n_sum));
        int64_t row_off = 0;
        for (const CachedWeight * cw : parts) {
            std::memcpy(
                built->w_i8.data() + static_cast<size_t>(row_off) * static_cast<size_t>(k),
                cw->w_i8.data(),
                cw->w_i8.size());
            std::memcpy(
                built->scale.data() + static_cast<size_t>(row_off),
                cw->scale.data(),
                cw->scale.size() * sizeof(float));
            row_off += cw->n;
        }
        built->bytes = built->w_i8.size() + built->scale.size() * sizeof(float);

        const size_t cap = env_bytes_mb("LG200_MCACHE_MB", 256);
        std::vector<std::shared_ptr<MergedWeight>> doomed;
        std::shared_ptr<const MergedWeight> ret;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = index.find(built->key);
            if (it != index.end()) {
                lru.splice(lru.begin(), lru, it->second);
                return *(it->second);
            }
            while (!lru.empty() && total_bytes + built->bytes > cap) {
                auto & victim = lru.back();
                total_bytes -= victim->bytes;
                index.erase(victim->key);
                doomed.push_back(std::move(victim));
                lru.pop_back();
            }
            total_bytes += built->bytes;
            lru.push_front(built);
            index.emplace(built->key, lru.begin());
            ret = built;
        }
        release_doomed(doomed);
        return ret;
    }
} g_mcache;

void invalidate_merged_for_i8(const int8_t * ptr) {
    g_mcache.invalidate_for_i8(ptr);
}

// ---------------------------------------------------------------------------
// Host fallback matmul over UMA buffers (for small shapes / M < 16 fallback)

void dequant_w8_to_f32(
    int64_t n,
    int64_t k,
    const int8_t * w_nk,
    const float * w_scale,
    float * dst_nk) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 64)
#endif
    for (int64_t c = 0; c < n; ++c) {
        const int8_t * wr = w_nk + c * k;
        float * dr = dst_nk + c * k;
        const float sc = w_scale[c];
        int64_t j = 0;
#if defined(__loongarch_sx)
        using v4f = float __attribute__((vector_size(16)));
        const v4f vsc = {sc, sc, sc, sc};
        for (; j + 16 <= k; j += 16) {
            __m128i b = __lsx_vld(wr + j, 0);
            __m128i h0 = __lsx_vsllwil_h_b(b, 0);
            __m128i h1 = __lsx_vexth_h_b(b);
            v4f f0 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h0, 0))) * vsc;
            v4f f1 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h0))) * vsc;
            v4f f2 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h1, 0))) * vsc;
            v4f f3 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h1))) * vsc;
            std::memcpy(dr + j + 0, &f0, 16);
            std::memcpy(dr + j + 4, &f1, 16);
            std::memcpy(dr + j + 8, &f2, 16);
            std::memcpy(dr + j + 12, &f3, 16);
        }
#endif
        for (; j < k; ++j) {
            dr[j] = static_cast<float>(wr[j]) * sc;
        }
    }
}

void host_mul_mat_f32_from_w8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float * a,
    const int8_t * w_nk,
    const float * w_scale,
    float * dst) {
    /* Tile over columns outer (c) and 4 rows inner (r) so W is streamed ONCE per 4 rows. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 64)
#endif
    for (int64_t c = 0; c < n; ++c) {
        const int8_t * wr = w_nk + c * k;
        const float sc = w_scale[c];
        int64_t r = 0;
        for (; r + 4 <= m; r += 4) {
            const float * a0 = a + (r + 0) * k;
            const float * a1 = a + (r + 1) * k;
            const float * a2 = a + (r + 2) * k;
            const float * a3 = a + (r + 3) * k;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int64_t j = 0;
#if defined(__loongarch_sx)
            using v4f = float __attribute__((vector_size(16)));
            v4f vs0 = {0.f, 0.f, 0.f, 0.f};
            v4f vs1 = {0.f, 0.f, 0.f, 0.f};
            v4f vs2 = {0.f, 0.f, 0.f, 0.f};
            v4f vs3 = {0.f, 0.f, 0.f, 0.f};
            for (; j + 16 <= k; j += 16) {
                __m128i b = __lsx_vld(wr + j, 0);
                __m128i h0 = __lsx_vsllwil_h_b(b, 0);
                __m128i h1 = __lsx_vexth_h_b(b);
                v4f f0 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h0, 0)));
                v4f f1 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h0)));
                v4f f2 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h1, 0)));
                v4f f3 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h1)));
                auto accum_row = [&](const float * ax, v4f & vs) {
                    v4f x0, x1, x2, x3;
                    std::memcpy(&x0, ax + j + 0, 16);
                    std::memcpy(&x1, ax + j + 4, 16);
                    std::memcpy(&x2, ax + j + 8, 16);
                    std::memcpy(&x3, ax + j + 12, 16);
                    vs += f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
                };
                accum_row(a0, vs0);
                accum_row(a1, vs1);
                accum_row(a2, vs2);
                accum_row(a3, vs3);
            }
            s0 = (vs0[0] + vs0[1]) + (vs0[2] + vs0[3]);
            s1 = (vs1[0] + vs1[1]) + (vs1[2] + vs1[3]);
            s2 = (vs2[0] + vs2[1]) + (vs2[2] + vs2[3]);
            s3 = (vs3[0] + vs3[1]) + (vs3[2] + vs3[3]);
#endif
            for (; j < k; ++j) {
                const float wv = static_cast<float>(wr[j]);
                s0 += wv * a0[j];
                s1 += wv * a1[j];
                s2 += wv * a2[j];
                s3 += wv * a3[j];
            }
            dst[(r + 0) * n + c] = s0 * sc;
            dst[(r + 1) * n + c] = s1 * sc;
            dst[(r + 2) * n + c] = s2 * sc;
            dst[(r + 3) * n + c] = s3 * sc;
        }
        for (; r < m; ++r) {
            const float * ar = a + r * k;
            float acc = 0.0f;
            int64_t j = 0;
#if defined(__loongarch_sx)
            using v4f = float __attribute__((vector_size(16)));
            v4f vsum = {0.f, 0.f, 0.f, 0.f};
            for (; j + 16 <= k; j += 16) {
                __m128i b = __lsx_vld(wr + j, 0);
                __m128i h0 = __lsx_vsllwil_h_b(b, 0);
                __m128i h1 = __lsx_vexth_h_b(b);
                v4f f0 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h0, 0)));
                v4f f1 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h0)));
                v4f f2 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vsllwil_w_h(h1, 0)));
                v4f f3 = reinterpret_cast<v4f>(__lsx_vffint_s_w(__lsx_vexth_w_h(h1)));
                v4f x0, x1, x2, x3;
                std::memcpy(&x0, ar + j + 0, 16);
                std::memcpy(&x1, ar + j + 4, 16);
                std::memcpy(&x2, ar + j + 8, 16);
                std::memcpy(&x3, ar + j + 12, 16);
                vsum += f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
            }
            acc = (vsum[0] + vsum[1]) + (vsum[2] + vsum[3]);
#endif
            for (; j < k; ++j) {
                acc += static_cast<float>(wr[j]) * ar[j];
            }
            dst[r * n + c] = acc * sc;
        }
    }
}

void host_mul_mat_f32_from_w4(
    int64_t m,
    int64_t n,
    int64_t k,
    const float * a,
    const uint8_t * w_q4,
    const float * scales,
    float * dst) {
    const int64_t groups = k / 128;
    const int64_t row_bytes = k / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 256)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const float * ar = a + r * k;
        float * yr = dst + r * n;
        for (int64_t c = 0; c < n; ++c) {
            const uint8_t * wr = w_q4 + c * row_bytes;
            const float * sr = scales + c * groups;
            float total = 0.0f;
            for (int64_t g = 0; g < groups; ++g) {
                float gsum = 0.0f;
                const uint8_t * wb = wr + g * 64;
                const float * ag = ar + g * 128;
                for (int64_t j = 0; j < 64; ++j) {
                    const uint8_t b = wb[j];
                    const int8_t q0 = static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4;
                    const int8_t q1 = static_cast<int8_t>(b) >> 4;
                    gsum += static_cast<float>(q0) * ag[j * 2] +
                            static_cast<float>(q1) * ag[j * 2 + 1];
                }
                total += gsum * sr[g];
            }
            yr[c] = total;
        }
    }
}

void host_mul_mat_f32_raw(
    int64_t m,
    int64_t n,
    int64_t k,
    const float * a,
    const struct ggml_tensor * src0,
    float * dst) {
    const struct ggml_type_traits * tr = ggml_get_type_traits(src0->type);
    if (!tr || !tr->to_float) {
        return;
    }
    const uint8_t * wraw = static_cast<const uint8_t *>(src0->data);
    const size_t wstride = src0->nb[1];
#ifdef _OPENMP
#pragma omp parallel if (n >= 64)
#endif
    {
        std::vector<float> wrow(static_cast<size_t>(k));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t c = 0; c < n; ++c) {
            tr->to_float(wraw + static_cast<size_t>(c) * wstride, wrow.data(), k);
            for (int64_t r = 0; r < m; ++r) {
                const float * ar = a + r * k;
                float acc = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    acc += wrow[static_cast<size_t>(j)] * ar[j];
                }
                dst[r * n + c] = acc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Buffer & BufferType over lggpu-rt

struct lg200_buffer_ctx {
    lggpu_bo * bo = nullptr;
    void * host_mem = nullptr;
    uint8_t * base = nullptr;
    size_t size = 0;
    bool is_bo = false;

    uint64_t va_of(const void * ptr) const {
        if (!is_bo || !bo || !ptr) {
            return 0;
        }
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        if (p < b || p >= b + size) {
            return 0;
        }
        return bo->va + static_cast<uint64_t>(p - b);
    }
};

static ggml_backend_dev_t lg200_device_obj();
static ggml_backend_buffer_type_t lg200_buft();

static void lg200_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<lg200_buffer_ctx *>(buffer->context);
    if (ctx) {
        lggpu_rt_sync();
        if (ctx->base && ctx->size) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(ctx->base);
            g_wcache.invalidate_range(lo, lo + ctx->size);
            lggpu_blas_invalidate_range(ctx->base, ctx->size);
        }
        if (ctx->is_bo && ctx->bo) {
            lggpu_rt_free(ctx->bo);
        } else if (ctx->host_mem) {
            std::free(ctx->host_mem);
        }
        delete ctx;
    }
    buffer->context = nullptr;
}

static void * lg200_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<lg200_buffer_ctx *>(buffer->context);
    return ctx ? ctx->base : nullptr;
}

static enum ggml_status lg200_init_tensor(ggml_backend_buffer_t, struct ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}

static void lg200_memset_tensor(ggml_backend_buffer_t, struct ggml_tensor * tensor,
                                uint8_t value, size_t offset, size_t size) {
    if (!tensor || !tensor->data || size == 0) {
        return;
    }
    lggpu_rt_sync();
    void * dst = static_cast<uint8_t *>(tensor->data) + offset;
    std::memset(dst, value, size);
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data);
    g_wcache.invalidate_range(lo, lo + ggml_nbytes(tensor));
}

static void lg200_set_tensor(ggml_backend_buffer_t, struct ggml_tensor * tensor,
                             const void * data, size_t offset, size_t size) {
    if (!tensor || !tensor->data || !data || size == 0) {
        return;
    }
    lggpu_rt_sync();
    void * dst = static_cast<uint8_t *>(tensor->data) + offset;
    std::memcpy(dst, data, size);
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data);
    g_wcache.invalidate_range(lo, lo + ggml_nbytes(tensor));
}

static void lg200_get_tensor(ggml_backend_buffer_t, const struct ggml_tensor * tensor,
                             void * data, size_t offset, size_t size) {
    if (!tensor || !tensor->data || !data || size == 0) {
        return;
    }
    lggpu_rt_sync();
    const void * src = static_cast<const uint8_t *>(tensor->data) + offset;
    std::memcpy(data, src, size);
}

static void lg200_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<lg200_buffer_ctx *>(buffer->context);
    if (!ctx || !ctx->base || ctx->size == 0) {
        return;
    }
    lggpu_rt_sync();
    std::memset(ctx->base, value, ctx->size);
    const uintptr_t lo = reinterpret_cast<uintptr_t>(ctx->base);
    g_wcache.invalidate_range(lo, lo + ctx->size);
}

static const struct ggml_backend_buffer_i lg200_buffer_iface = {
    /* .free_buffer   = */ lg200_free_buffer,
    /* .get_base      = */ lg200_get_base,
    /* .init_tensor   = */ lg200_init_tensor,
    /* .memset_tensor = */ lg200_memset_tensor,
    /* .set_tensor    = */ lg200_set_tensor,
    /* .get_tensor    = */ lg200_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ lg200_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const char * lg200_buft_name(ggml_backend_buffer_type_t) {
    return "LG200";
}

static ggml_backend_buffer_t lg200_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    if (lggpu_rt_init() != 0) {
        return nullptr;
    }
    auto * ctx = new lg200_buffer_ctx();
    ctx->size = std::max<size_t>(size, 64);

    /* Prefer KCD GTT BO for compute/medium buffers (<= 256 MiB) so direct GPU VA
     * writes work; large raw GGUF weight buffers use aligned host memory because
     * lggpu-rt repacks weights into its VRAM/GTT pool instead of reading raw GGUF. */
    const size_t kMaxRawBo = env_bytes_mb("LG200_MAX_RAW_BO_MB", 256);
    if (ctx->size <= kMaxRawBo) {
        lggpu_bo * bo = lggpu_rt_alloc_gtt(ctx->size, false);
        if (bo) {
            ctx->bo = bo;
            ctx->base = static_cast<uint8_t *>(bo->cpu);
            ctx->is_bo = true;
            return ggml_backend_buffer_init(buft, lg200_buffer_iface, ctx, size);
        }
    }

    const size_t aligned_sz = (ctx->size + 63u) & ~size_t(63);
    void * mem = std::aligned_alloc(64, aligned_sz);
    if (!mem) {
        delete ctx;
        return nullptr;
    }
    ctx->host_mem = mem;
    ctx->base = static_cast<uint8_t *>(mem);
    ctx->is_bo = false;
    return ggml_backend_buffer_init(buft, lg200_buffer_iface, ctx, size);
}

static size_t lg200_get_alignment(ggml_backend_buffer_type_t) {
    return 64;
}

static bool lg200_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static ggml_backend_buffer_type_t lg200_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ lg200_buft_name,
            /* .alloc_buffer     = */ lg200_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ lg200_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ lg200_is_host,
        },
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    static std::once_flag once;
    std::call_once(once, []() { buft.device = lg200_device_obj(); });
    return &buft;
}

// ---------------------------------------------------------------------------
// Backend compute (MUL_MAT via lggpu-rt)

struct lg200_backend_ctx {
    int n_threads = 4;
};

static bool g_lg200_backend_inited = false;

static uint64_t buffer_va_of(const struct ggml_tensor * t) {
    if (!t || !t->buffer || t->buffer->buft != lg200_buft()) {
        return 0;
    }
    auto * ctx = static_cast<const lg200_buffer_ctx *>(t->buffer->context);
    return ctx ? ctx->va_of(t->data) : 0;
}

static bool lg200_compute_mul_mat(struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = ggml_nrows(src1);
    const float * a = static_cast<const float *>(src1->data);
    float * dst = static_cast<float *>(node->data);
    const uint64_t dst_va = buffer_va_of(node);

    if (src0->type == GGML_TYPE_F32 && M >= 32 && N >= 32) {
        const float * b = static_cast<const float *>(src0->data);
        if (lggpu_gemm_f32_preferred(M, K, N) &&
            lggpu_gemm_f32(M, N, K, a, K, b, true, dst, nullptr)) {
            return true;
        }
    }

    const CachedWeight * cw = g_wcache.get_or_build(src0);
    if (!cw) {
        host_mul_mat_f32_raw(M, N, K, a, src0, dst);
        return true;
    }

    if (cw->kind == PackKind::Q4) {
        if (M == 1) {
            const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
            if ((force_gpu || lggpu_gemv_i4_preferred(N, K)) &&
                lggpu_gemv_i4(N, K, cw->w_q4.data(), cw->scale.data(), a, dst, nullptr, dst_va)) {
                return true;
            }
            host_mul_mat_f32_from_w4(M, N, K, a, cw->w_q4.data(), cw->scale.data(), dst);
            return true;
        }
        const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
        if (M >= min_m &&
            lggpu_gemm_w4a8(M, N, K, 128, a, cw->w_q4.data(), cw->scale.data(),
                            dst, nullptr, dst_va, true)) {
            return true;
        }
        host_mul_mat_f32_from_w4(M, N, K, a, cw->w_q4.data(), cw->scale.data(), dst);
        return true;
    }

    if (cw->kind == PackKind::I8) {
        if (M == 1) {
            const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
            if (force_gpu || lggpu_gemv_i8_preferred(N, K)) {
                const uint64_t t0 = prof_now_ns();
                if (lggpu_gemv_i8(N, K, cw->w_i8.data(), cw->scale.data(), a, dst,
                                  nullptr, 0, dst_va)) {
                    g_prof.gemv_i8_ns += prof_now_ns() - t0;
                    g_prof.gemv_i8_cnt++;
                    return true;
                }
            }
            const uint64_t t0 = prof_now_ns();
            host_mul_mat_f32_from_w8(M, N, K, a, cw->w_i8.data(), cw->scale.data(), dst);
            g_prof.fb_w8_ns += prof_now_ns() - t0;
            g_prof.fb_w8_cnt++;
            return true;
        }
        const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
        if (M >= min_m) {
            const uint64_t t0 = prof_now_ns();
            if (lggpu_gemm_w8a8(M, N, K, a, cw->w_i8.data(), cw->scale.data(),
                                dst, nullptr, dst_va, true)) {
                g_prof.gemm_w8_ns += prof_now_ns() - t0;
                g_prof.gemm_w8_cnt++;
                return true;
            }
            if (M >= 32 && N >= 32 && lggpu_gemm_f32_preferred(M, K, N)) {
                thread_local std::vector<float> tmp_b_f32;
                tmp_b_f32.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                dequant_w8_to_f32(N, K, cw->w_i8.data(), cw->scale.data(), tmp_b_f32.data());
                if (lggpu_gemm_f32(M, N, K, a, K, tmp_b_f32.data(), true, dst, nullptr)) {
                    g_prof.gemm_w8_ns += prof_now_ns() - t0;
                    g_prof.gemm_w8_cnt++;
                    return true;
                }
            }
        }
        const uint64_t t0 = prof_now_ns();
        if (env_flag("LG200_PROFILE", false)) {
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1) < 20) {
                std::fprintf(stderr, "LG200_FB: M=%lld N=%lld K=%lld name=%s\n",
                             (long long)M, (long long)N, (long long)K, src0->name);
            }
        }
        host_mul_mat_f32_from_w8(M, N, K, a, cw->w_i8.data(), cw->scale.data(), dst);
        g_prof.fb_w8_ns += prof_now_ns() - t0;
        g_prof.fb_w8_cnt++;
        return true;
    }

    host_mul_mat_f32_raw(M, N, K, a, src0, dst);
    return true;
}

static const char * lg200_backend_name(ggml_backend_t) {
    return "LG200";
}

static void lg200_backend_free(ggml_backend_t backend) {
    lggpu_rt_sync();
    auto * ctx = static_cast<lg200_backend_ctx *>(backend->context);
    delete ctx;
    delete backend;
}

static void lg200_backend_synchronize(ggml_backend_t) {
    lggpu_rt_sync();
}

static bool ranges_overlap(const void * p0, size_t s0, const void * p1, size_t s1) {
    if (!p0 || !p1 || s0 == 0 || s1 == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(p1);
    return (a0 < b0 + s1) && (b0 < a0 + s0);
}

static bool lg200_try_compute_merged_mul_mat(struct ggml_cgraph * cgraph, int start_idx, int * out_last_idx) {
    if (!env_flag("LG200_MERGE_GEMV", true) || !cgraph || start_idx >= cgraph->n_nodes) {
        return false;
    }
    struct ggml_tensor * first = cgraph->nodes[start_idx];
    if (!first || first->op != GGML_OP_MUL_MAT || !first->src[0] || !first->src[1]) {
        return false;
    }
    const int64_t M = ggml_nrows(first->src[1]);
    const int64_t K = first->src[0]->ne[0];
    if (M != 1 || K < 256 || K > kLg200KMax) {
        return false;
    }
    const void * src1_ptr = first->src[1]->data;
    const size_t src1_bytes = ggml_nbytes(first->src[1]);
    if (!src1_ptr || src1_bytes == 0) {
        return false;
    }

    const int64_t max_merged_n = env_i64("LG200_MERGE_MAX_N", 163840);
    const int64_t max_part_macs = env_i64("LG200_MERGE_MAX_PART_MACS", 4194304);
    const int64_t first_n = first->src[0]->ne[1];
    if (first_n <= 0 || first_n * K > max_part_macs || first_n >= max_merged_n) {
        return false;
    }
    struct ggml_tensor * next_mm = nullptr;
    for (int j = start_idx + 1; j < cgraph->n_nodes; ++j) {
        struct ggml_tensor * cand = cgraph->nodes[j];
        if (!cand) break;
        if (lg200_op_is_view_like(cand->op)) continue;
        if (cand->op == GGML_OP_MUL_MAT && cand->src[0] && cand->src[1] &&
            cand->src[0]->ne[0] == K && ggml_nrows(cand->src[1]) == 1 &&
            cand->src[1]->data == src1_ptr) {
            const int64_t nk = cand->src[0]->ne[1];
            if (nk > 0 && nk * K <= max_part_macs && first_n + nk <= max_merged_n) {
                next_mm = cand;
            }
        }
        break;
    }
    if (!next_mm) {
        return false;
    }

    std::vector<struct ggml_tensor *> batch;
    std::vector<const CachedWeight *> parts;
    int64_t n_sum = 0;
    int last_mm_idx = start_idx;

    for (int j = start_idx; j < cgraph->n_nodes; ++j) {
        struct ggml_tensor * cand = cgraph->nodes[j];
        if (!cand) {
            break;
        }
        if (lg200_op_is_view_like(cand->op)) {
            continue;
        }
        if (cand->op != GGML_OP_MUL_MAT || !cand->src[0] || !cand->src[1]) {
            break;
        }
        if (cand->src[0]->ne[0] != K || ggml_nrows(cand->src[1]) != 1 || cand->src[1]->data != src1_ptr) {
            break;
        }
        const int64_t nk = cand->src[0]->ne[1];
        if (nk <= 0 || nk * K > max_part_macs || n_sum + nk > max_merged_n) {
            break;
        }
        const size_t dst_bytes = ggml_nbytes(cand);
        const size_t src0_bytes = ggml_nbytes(cand->src[0]);
        if (ranges_overlap(cand->data, dst_bytes, src1_ptr, src1_bytes)) {
            break;
        }
        bool aliases_prior = false;
        for (const struct ggml_tensor * prev : batch) {
            if (ranges_overlap(cand->data, dst_bytes, prev->data, ggml_nbytes(prev)) ||
                ranges_overlap(cand->data, dst_bytes, prev->src[0]->data, ggml_nbytes(prev->src[0])) ||
                ranges_overlap(cand->src[0]->data, src0_bytes, prev->data, ggml_nbytes(prev))) {
                aliases_prior = true;
                break;
            }
        }
        if (aliases_prior) {
            break;
        }
        const CachedWeight * cw = g_wcache.get_or_build(cand->src[0]);
        if (!cw || cw->kind != PackKind::I8) {
            break;
        }
        int64_t k_tier = 0;
        int64_t n_pad = 0;
        if (!lggpu_gemv_i8_geometry(n_sum + nk, K, &k_tier, &n_pad)) {
            break;
        }
        batch.push_back(cand);
        parts.push_back(cw);
        n_sum += nk;
        last_mm_idx = j;
    }

    if (batch.size() < 2) {
        return false;
    }

    const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
    if (!force_gpu && !lggpu_gemv_i8_preferred(n_sum, K)) {
        return false;
    }

    int64_t k_tier = 0;
    int64_t n_pad = 0;
    if (!lggpu_gemv_i8_geometry(n_sum, K, &k_tier, &n_pad)) {
        return false;
    }

    std::shared_ptr<const MergedWeight> mw = g_mcache.get_or_build(K, parts);
    if (!mw) {
        return false;
    }

    const uint64_t t0 = prof_now_ns();
    thread_local std::vector<float> y_buf;
    const size_t y_cap = static_cast<size_t>(std::max(n_sum, n_pad));
    if (y_buf.size() < y_cap) {
        y_buf.resize(y_cap);
    }

    if (!lggpu_gemv_i8(n_sum, K, mw->w_i8.data(), mw->scale.data(),
                       static_cast<const float *>(src1_ptr), y_buf.data(),
                       nullptr, 0, 0)) {
        return false;
    }

    int64_t off = 0;
    for (struct ggml_tensor * node : batch) {
        const int64_t nj = node->src[0]->ne[1];
        std::memcpy(node->data, y_buf.data() + off, static_cast<size_t>(nj) * sizeof(float));
        off += nj;
    }
    g_prof.gemv_merged_ns += prof_now_ns() - t0;
    g_prof.gemv_merged_cnt++;
    g_prof.gemv_merged_nodes += static_cast<uint64_t>(batch.size());
    *out_last_idx = last_mm_idx;
    return true;
}

static enum ggml_status lg200_graph_compute(ggml_backend_t, struct ggml_cgraph * cgraph) {
    const uint64_t gt0 = prof_now_ns();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (lg200_op_is_view_like(node->op)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            int last_idx = i;
            if (lg200_try_compute_merged_mul_mat(cgraph, i, &last_idx)) {
                i = last_idx;
                continue;
            }
            if (!lg200_compute_mul_mat(node)) {
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        GGML_LOG_ERROR("lg200: unsupported op %s (%d)\n", ggml_op_name(node->op), static_cast<int>(node->op));
        return GGML_STATUS_FAILED;
    }
    g_prof.gc_ns += prof_now_ns() - gt0;
    g_prof.gc_cnt++;
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_t lg200_init_backend(ggml_backend_dev_t dev, const char *) {
    if (lggpu_rt_init() != 0) {
        GGML_LOG_ERROR("lg200: lggpu_rt_init failed: %s\n", lggpu_rt_last_error());
        return nullptr;
    }
    lggpu_rt_prime();
    static std::once_flag prof_once;
    std::call_once(prof_once, []() { std::atexit(prof_dump_atexit); });
    g_lg200_backend_inited = true;
    auto * ctx = new lg200_backend_ctx();
    auto * backend = new ggml_backend();
    backend->guid = lg200_guid();
    backend->device = dev;
    backend->context = ctx;
    ggml_backend_i iface = {};
    iface.get_name = lg200_backend_name;
    iface.free = lg200_backend_free;
    iface.synchronize = lg200_backend_synchronize;
    iface.graph_compute = lg200_graph_compute;
    backend->iface = iface;
    return backend;
}

// ---------------------------------------------------------------------------
// Device & Registry

static const char * lg200_dev_name(ggml_backend_dev_t) {
    return "LG200";
}

static const char * lg200_dev_desc(ggml_backend_dev_t) {
    return "Loongson LG200 (2K3000) via lggpu-rt KCD";
}

static bool lg200_hw_present() {
    static const bool ok = []() -> bool {
        if (env_flag("LG200_DISABLE", false)) return false;
        return ::access("/dev/kcd", R_OK | W_OK) == 0 &&
               ::access("/dev/dri/renderD128", R_OK | W_OK) == 0;
    }();
    return ok;
}

static void lg200_dev_memory(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
    const size_t total = static_cast<size_t>(3072ull << 20);
    size_t used = 0;
    if (g_lg200_backend_inited) {
        lggpu_rt_info info{};
        lggpu_rt_get_info(&info);
        used = static_cast<size_t>(info.gtt_bytes);
    }
    *total_mem = total;
    *free_mem = (total > used) ? (total - used) : 0;
}

static enum ggml_backend_dev_type lg200_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void lg200_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    size_t free_mem = 0, total_mem = 0;
    lg200_dev_memory(dev, &free_mem, &total_mem);
    props->name = "LG200";
    props->description = lg200_dev_desc(dev);
    props->memory_free = free_mem;
    props->memory_total = total_mem;
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id = "0000:00:06.0";
    props->caps = {};
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static ggml_backend_buffer_type_t lg200_dev_buffer_type(ggml_backend_dev_t) {
    return lg200_buft();
}

static bool lg200_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == lg200_buft() || ggml_backend_buft_is_host(buft);
}

static bool lg200_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (lg200_op_is_view_like(op->op)) {
        return true;
    }
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    if (!src0 || !src1 || op->src[2] != nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (op->ne[0] != src0->ne[1]) {
        return false;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(src0->type);
    if (!tr || !tr->to_float || tr->blck_size <= 0) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K < 256 || K > kLg200KMax || (K % 16) != 0 || (K % tr->blck_size) != 0 || N <= 0) {
        return false;
    }
    if (ggml_nrows(src1) == 1 && !env_flag("LG200_FORCE_GPU", false)) {
        const int64_t min_decode_macs = env_i64("LG200_DECODE_MIN_MACS", 524288);
        if (N < 32 || N * K < min_decode_macs) {
            return false;
        }
    }
    if (!ggml_is_contiguous(src0)) {
        return false;
    }
    if (!src0->buffer) {
        return true;
    }
    if (!lg200_supports_buft(dev, src0->buffer->buft)) {
        return false;
    }
    return true;
}

static bool lg200_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    return lg200_supports_op(dev, op);
}

static struct ggml_backend_device lg200_dev_obj;

static ggml_backend_dev_t lg200_device_obj() {
    static std::once_flag once;
    std::call_once(once, []() {
        ggml_backend_device_i iface = {};
        iface.get_name = lg200_dev_name;
        iface.get_description = lg200_dev_desc;
        iface.get_memory = lg200_dev_memory;
        iface.get_type = lg200_dev_type;
        iface.get_props = lg200_dev_props;
        iface.init_backend = lg200_init_backend;
        iface.get_buffer_type = lg200_dev_buffer_type;
        iface.supports_op = lg200_supports_op;
        iface.supports_buft = lg200_supports_buft;
        iface.offload_op = lg200_offload_op;
        lg200_dev_obj.iface = iface;
    });
    return &lg200_dev_obj;
}

static const char * lg200_reg_name(ggml_backend_reg_t) {
    return "LG200";
}

static size_t lg200_reg_device_count(ggml_backend_reg_t) {
    return lg200_hw_present() ? 1u : 0u;
}

static ggml_backend_dev_t lg200_reg_device(ggml_backend_reg_t, size_t index) {
    return (index == 0 && lg200_hw_present()) ? lg200_device_obj() : nullptr;
}

static void * lg200_reg_proc_address(ggml_backend_reg_t, const char * name) {
    if (name && std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return reinterpret_cast<void *>(+[](ggml_backend_t backend, int n_threads) {
            if (backend && backend->context && n_threads > 0) {
                static_cast<lg200_backend_ctx *>(backend->context)->n_threads = n_threads;
#ifdef _OPENMP
                omp_set_num_threads(n_threads);
#endif
            }
        });
    }
    return nullptr;
}

} // namespace

GGML_API ggml_backend_reg_t ggml_backend_lg200_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ {
            /* .get_name         = */ lg200_reg_name,
            /* .get_device_count = */ lg200_reg_device_count,
            /* .get_device       = */ lg200_reg_device,
            /* .get_proc_address = */ lg200_reg_proc_address,
        },
        /* .context = */ nullptr,
    };
    lg200_dev_obj.reg = &reg;
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_lg200_reg)
