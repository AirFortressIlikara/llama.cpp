// SPDX-License-Identifier: MIT
// LG200 (2K3000) ggml backend backed by the shared lggpu-rt C/C++ runtime.

#include "ggml-lg200.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include "lggpu_blas.h"
#include "lggpu_rt.h"
#include "lggpu_rt_cache.h"
#include "lggpu_rt_host.h"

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

inline size_t env_bytes_mb(const char * name, size_t def_mb) {
    return lggpu_rt_env_mb_bytes(name, 10, 16, 1ll << 20, def_mb << 20);
}

inline bool env_flag(const char * name, bool def_val) {
    return lggpu_rt_env_on_unless_zero(name, def_val);
}

inline int64_t env_i64(const char * name, int64_t def_val) {
    return lggpu_rt_env_i64(name, 10, INT64_MIN, INT64_MAX, def_val);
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
    Q4K,
    Q6K,
};

struct I8Lazy {
    std::atomic<bool> ready{false};
    std::vector<int8_t> w_i8;
    std::vector<float> scale;
};

struct ProfStats {
    std::atomic<uint64_t> conv_ns{0}, conv_cnt{0};
    std::atomic<uint64_t> gemv_i8_ns{0}, gemv_i8_cnt{0};
    std::atomic<uint64_t> gemv_q4k_ns{0}, gemv_q4k_cnt{0};
    std::atomic<uint64_t> gemv_q6k_ns{0}, gemv_q6k_cnt{0};
    std::atomic<uint64_t> gemv_merged_ns{0}, gemv_merged_cnt{0}, gemv_merged_nodes{0};
    std::atomic<uint64_t> gemm_w8_ns{0}, gemm_w8_cnt{0};
    std::atomic<uint64_t> fb_w8_ns{0}, fb_w8_cnt{0};
    std::atomic<uint64_t> gc_ns{0}, gc_cnt{0};
    std::atomic<uint64_t> gc_mm_total{0}, gc_adjacent_total{0}, gc_with_mm{0};
    std::atomic<uint64_t> host_ns{0}, host_cnt{0};
} g_prof;

uint64_t prof_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

void prof_dump_atexit() {
    if (!env_flag("LG200_PROFILE", false) && !env_flag("LG200_GCHIST", false)) return;
    std::fprintf(stderr,
        "LG200_PROF: gc=%llu (%.1f ms) conv=%llu (%.1f ms) gemv_i8=%llu (%.1f ms) gemv_q4k=%llu (%.1f ms) gemv_q6k=%llu (%.1f ms) gemv_merged=%llu/%llu (%.1f ms) gemm_w8=%llu (%.1f ms) fb_w8=%llu (%.1f ms)\n",
        (unsigned long long)g_prof.gc_cnt.load(), g_prof.gc_ns.load() / 1e6,
        (unsigned long long)g_prof.conv_cnt.load(), g_prof.conv_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_i8_cnt.load(), g_prof.gemv_i8_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_q4k_cnt.load(), g_prof.gemv_q4k_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_q6k_cnt.load(), g_prof.gemv_q6k_ns.load() / 1e6,
        (unsigned long long)g_prof.gemv_merged_cnt.load(),
        (unsigned long long)g_prof.gemv_merged_nodes.load(),
        g_prof.gemv_merged_ns.load() / 1e6,
        (unsigned long long)g_prof.gemm_w8_cnt.load(), g_prof.gemm_w8_ns.load() / 1e6,
        (unsigned long long)g_prof.fb_w8_cnt.load(), g_prof.fb_w8_ns.load() / 1e6);
    std::fprintf(stderr,
        "LG200_GCHIST: gc=%llu with_mm=%llu mm_dispatches=%llu adjacent_pairs=%llu\n",
        (unsigned long long)g_prof.gc_cnt.load(),
        (unsigned long long)g_prof.gc_with_mm.load(),
        (unsigned long long)g_prof.gc_mm_total.load(),
        (unsigned long long)g_prof.gc_adjacent_total.load());
    std::fprintf(stderr,
        "LG200_HOSTOPS: host_ops=%llu host_ms=%.3f gc_ms=%.3f\n",
        (unsigned long long)g_prof.host_cnt.load(),
        g_prof.host_ns.load() / 1e6,
        g_prof.gc_ns.load() / 1e6);
}

void invalidate_merged_for_i8(const int8_t * ptr);

struct CachedWeight {
    const void * src = nullptr;
    enum ggml_type type = GGML_TYPE_COUNT;
    int64_t n = 0;
    int64_t k = 0;
    size_t row_bytes = 0;
    PackKind kind = PackKind::NONE;
    std::vector<int8_t> w_i8;
    std::vector<float> scale;
    std::vector<uint8_t> w_q4;
    std::shared_ptr<I8Lazy> i8_lazy;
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
        } else if (cw.kind == PackKind::Q4K || cw.kind == PackKind::Q6K) {
            if (cw.src) {
                lggpu_blas_forget_weight(cw.src);
            }
            if (cw.i8_lazy && cw.i8_lazy->ready.load(std::memory_order_acquire) && !cw.i8_lazy->w_i8.empty()) {
                lggpu_blas_forget_weight(cw.i8_lazy->w_i8.data());
            }
        }
    }

    void invalidate_range(uintptr_t lo, uintptr_t hi) {
        std::vector<CachedWeight> dropped;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(it->src);
                if (p >= lo && p < hi) {
                    total_bytes -= it->bytes;
                    index.erase(it->src);
                    dropped.push_back(std::move(*it));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const auto & cw : dropped) {
            forget_cached_weight(cw);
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

        std::vector<CachedWeight> stale;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = index.find(src);
            if (it != index.end()) {
                auto lit = it->second;
                if (lit->type == type && lit->n == n && lit->k == k) {
                    lru.splice(lru.begin(), lru, lit);
                    return &(*lit);
                }
                total_bytes -= lit->bytes;
                index.erase(it);
                stale.push_back(std::move(*lit));
                lru.erase(lit);
            }
        }
        for (const auto & cw : stale) {
            forget_cached_weight(cw);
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
        entry.row_bytes = row_bytes;

        if (type == GGML_TYPE_Q4_K && (k % 256) == 0 && env_flag("LG200_NATIVE_Q4K", true)) {
            entry.kind = PackKind::Q4K;
            entry.i8_lazy = std::make_shared<I8Lazy>();
            entry.bytes = 0;
        } else if (type == GGML_TYPE_Q6_K && (k % 256) == 0 && env_flag("LG200_NATIVE_Q6K", true)) {
            entry.kind = PackKind::Q6K;
            entry.i8_lazy = std::make_shared<I8Lazy>();
            entry.bytes = 0;
        } else if (lg200_type_is_w4(type, k)) {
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
        std::vector<CachedWeight> evicted;
        const CachedWeight * result = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = index.find(src);
            if (it != index.end()) {
                return &(*it->second);
            }
            while (!lru.empty() && total_bytes + entry.bytes > cap) {
                auto & victim = lru.back();
                total_bytes -= victim.bytes;
                index.erase(victim.src);
                evicted.push_back(std::move(victim));
                lru.pop_back();
            }
            total_bytes += entry.bytes;
            lru.push_front(std::move(entry));
            index.emplace(src, lru.begin());
            g_prof.conv_ns += prof_now_ns() - ct0;
            g_prof.conv_cnt++;
            result = &lru.front();
        }
        for (const auto & cw : evicted) {
            forget_cached_weight(cw);
        }
        return result;
    }

    bool ensure_lazy_i8(const CachedWeight * cw, const struct ggml_tensor * src0) {
        if (!src0 || !cw) return false;
        std::lock_guard<std::mutex> cache_lock(mu);
        auto pos = index.find(src0->data);
        if (pos == index.end() || &*pos->second != cw || !cw->i8_lazy) {
            return false;
        }
        I8Lazy & lz = *cw->i8_lazy;
        if (lz.ready.load(std::memory_order_acquire)) {
            return !lz.w_i8.empty();
        }
        const struct ggml_type_traits * tr = ggml_get_type_traits(cw->type);
        if (!tr || !tr->to_float || tr->blck_size <= 0 || (cw->k % tr->blck_size) != 0) {
            return false;
        }
        const uint64_t ct0 = prof_now_ns();
        const int64_t n = cw->n;
        const int64_t k = cw->k;
        const size_t row_bytes = src0 ? src0->nb[1] : cw->row_bytes;
        const uint8_t * raw = static_cast<const uint8_t *>(cw->src);
        const size_t cap = env_bytes_mb("LG200_WCACHE_MB", 2048);
        const size_t row_cost = static_cast<size_t>(k) + sizeof(float);
        if (total_bytes > cap || static_cast<size_t>(n) > (cap - total_bytes) / row_cost) {
            return false;
        }
        lz.w_i8.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
        lz.scale.resize(static_cast<size_t>(n));
        pos->second->bytes = static_cast<size_t>(n) * row_cost;
        total_bytes += pos->second->bytes;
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
                    lz.w_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(k),
                    lz.scale.data() + r,
                    1,
                    k);
            }
        }
        lz.ready.store(true, std::memory_order_release);
        g_prof.conv_ns += prof_now_ns() - ct0;
        g_prof.conv_cnt++;
        return true;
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

    size_t trim_idle(size_t target_bytes) {
        std::vector<std::shared_ptr<MergedWeight>> doomed;
        size_t freed = 0;
        {
            std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
            if (!lk.owns_lock()) {
                return 0;
            }
            for (auto it = lru.end(); it != lru.begin() && freed < target_bytes;) {
                auto cur = std::prev(it);
                if (cur->use_count() == 1) {
                    freed += (*cur)->bytes;
                    total_bytes -= (*cur)->bytes;
                    index.erase((*cur)->key);
                    doomed.push_back(std::move(*cur));
                    it = lru.erase(cur);
                } else {
                    it = cur;
                }
            }
        }
        release_doomed(doomed);
        return freed;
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

static void lg200_wcache_invalidate_cb(const void * cpu_lo, size_t size, void *) {
    if (!cpu_lo || size == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    g_wcache.invalidate_range(lo, lo + static_cast<uintptr_t>(size));
}

static size_t lg200_mcache_trim_cb(size_t target_bytes, void *) {
    return g_mcache.trim_idle(target_bytes);
}

static void ensure_lg200_cache_hook() {
    static std::once_flag once;
    std::call_once(once, []() {
        lggpu_rt_cache_register(&lg200_wcache_invalidate_cb, nullptr);
        lggpu_rt_cache_register_trim(&lg200_mcache_trim_cb, nullptr);
    });
}

static void lg200_invalidate_range(const void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return;
    }
    lggpu_rt_cache_notify(ptr, size);
}

static void lg200_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<lg200_buffer_ctx *>(buffer->context);
    if (ctx) {
        lggpu_rt_sync();
        if (ctx->is_bo && ctx->bo) {
            /* lggpu_rt_free notifies registered caches and lggpu_blas via lggpu_notify_bo_free. */
            lggpu_rt_free(ctx->bo);
        } else {
            if (ctx->base && ctx->size) {
                lg200_invalidate_range(ctx->base, ctx->size);
            }
            if (ctx->host_mem) {
                lggpu_rt_host_free(ctx->host_mem);
            }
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
    lg200_invalidate_range(tensor->data, ggml_nbytes(tensor));
}

static void lg200_set_tensor(ggml_backend_buffer_t, struct ggml_tensor * tensor,
                             const void * data, size_t offset, size_t size) {
    if (!tensor || !tensor->data || !data || size == 0) {
        return;
    }
    lggpu_rt_sync();
    void * dst = static_cast<uint8_t *>(tensor->data) + offset;
    std::memcpy(dst, data, size);
    lg200_invalidate_range(tensor->data, ggml_nbytes(tensor));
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
    lg200_invalidate_range(ctx->base, ctx->size);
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
    ensure_lg200_cache_hook();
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

    void * mem = lggpu_rt_host_alloc(ctx->size, LGGPU_RT_HOST_DEFAULT_ALIGNMENT);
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

    if (cw->kind == PackKind::Q4K) {
        const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
        const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
        const bool batch_cont = (M > 1) && (M < min_m) && env_flag("LG200_Q_BATCH", true) &&
                                src1->ne[2] == 1 && src1->ne[3] == 1 &&
                                ggml_is_contiguous(src1) && ggml_is_contiguous(node) &&
                                src1->nb[1] == static_cast<size_t>(K) * sizeof(float) &&
                                node->nb[1] == static_cast<size_t>(N) * sizeof(float);
        if (M == 1 || batch_cont) {
            if (force_gpu || lggpu_gemv_q4k_preferred(N, K)) {
                const uint64_t t0 = prof_now_ns();
                const bool ok = (M == 1)
                                    ? lggpu_gemv_q4k(N, K, cw->src, a, dst, nullptr, dst_va)
                                    : lggpu_gemv_q4k_batch(M, N, K, cw->src, a, K, dst, N, nullptr);
                if (ok) {
                    g_prof.gemv_q4k_ns += prof_now_ns() - t0;
                    g_prof.gemv_q4k_cnt++;
                    return true;
                }
            }
            if (M == 1) {
                host_mul_mat_f32_raw(M, N, K, a, src0, dst);
                return true;
            }
        }
        if (M >= min_m && g_wcache.ensure_lazy_i8(cw, src0)) {
            const uint64_t t0 = prof_now_ns();
            if (lggpu_gemm_w8a8(M, N, K, a, cw->i8_lazy->w_i8.data(), cw->i8_lazy->scale.data(),
                                dst, nullptr, dst_va, true)) {
                g_prof.gemm_w8_ns += prof_now_ns() - t0;
                g_prof.gemm_w8_cnt++;
                return true;
            }
            if (M >= 32 && N >= 32 && lggpu_gemm_f32_preferred(M, K, N)) {
                thread_local std::vector<float> tmp_b_f32;
                tmp_b_f32.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                dequant_w8_to_f32(N, K, cw->i8_lazy->w_i8.data(), cw->i8_lazy->scale.data(), tmp_b_f32.data());
                if (lggpu_gemm_f32(M, N, K, a, K, tmp_b_f32.data(), true, dst, nullptr)) {
                    g_prof.gemm_w8_ns += prof_now_ns() - t0;
                    g_prof.gemm_w8_cnt++;
                    return true;
                }
            }
        }
        host_mul_mat_f32_raw(M, N, K, a, src0, dst);
        return true;
    }

    if (cw->kind == PackKind::Q6K) {
        const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
        const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
        const bool batch_cont = (M > 1) && (M < min_m) && env_flag("LG200_Q_BATCH", true) &&
                                src1->ne[2] == 1 && src1->ne[3] == 1 &&
                                ggml_is_contiguous(src1) && ggml_is_contiguous(node) &&
                                src1->nb[1] == static_cast<size_t>(K) * sizeof(float) &&
                                node->nb[1] == static_cast<size_t>(N) * sizeof(float);
        if (M == 1 || batch_cont) {
            if (force_gpu || lggpu_gemv_q6k_preferred(N, K)) {
                const uint64_t t0 = prof_now_ns();
                const bool ok = (M == 1)
                                    ? lggpu_gemv_q6k(N, K, cw->src, a, dst, nullptr, dst_va)
                                    : lggpu_gemv_q6k_batch(M, N, K, cw->src, a, K, dst, N, nullptr);
                if (ok) {
                    g_prof.gemv_q6k_ns += prof_now_ns() - t0;
                    g_prof.gemv_q6k_cnt++;
                    return true;
                }
            }
            if (M == 1) {
                host_mul_mat_f32_raw(M, N, K, a, src0, dst);
                return true;
            }
        }
        if (M >= min_m && g_wcache.ensure_lazy_i8(cw, src0)) {
            const uint64_t t0 = prof_now_ns();
            if (lggpu_gemm_w8a8(M, N, K, a, cw->i8_lazy->w_i8.data(), cw->i8_lazy->scale.data(),
                                dst, nullptr, dst_va, true)) {
                g_prof.gemm_w8_ns += prof_now_ns() - t0;
                g_prof.gemm_w8_cnt++;
                return true;
            }
            if (M >= 32 && N >= 32 && lggpu_gemm_f32_preferred(M, K, N)) {
                thread_local std::vector<float> tmp_b_f32;
                tmp_b_f32.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                dequant_w8_to_f32(N, K, cw->i8_lazy->w_i8.data(), cw->i8_lazy->scale.data(), tmp_b_f32.data());
                if (lggpu_gemm_f32(M, N, K, a, K, tmp_b_f32.data(), true, dst, nullptr)) {
                    g_prof.gemm_w8_ns += prof_now_ns() - t0;
                    g_prof.gemm_w8_cnt++;
                    return true;
                }
            }
        }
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
        const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
        const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
        const bool batch_cont = (M > 1) && (M < min_m) && env_flag("LG200_Q_BATCH", true) &&
                                src1->ne[2] == 1 && src1->ne[3] == 1 &&
                                ggml_is_contiguous(src1) && ggml_is_contiguous(node) &&
                                src1->nb[1] == static_cast<size_t>(K) * sizeof(float) &&
                                node->nb[1] == static_cast<size_t>(N) * sizeof(float);
        if (M == 1 || batch_cont) {
            if (force_gpu || lggpu_gemv_i8_preferred(N, K)) {
                const uint64_t t0 = prof_now_ns();
                const bool ok = (M == 1)
                                    ? lggpu_gemv_i8(N, K, cw->w_i8.data(), cw->scale.data(), a, dst,
                                                    nullptr, 0, dst_va)
                                    : lggpu_gemv_i8_batch(M, N, K, cw->w_i8.data(), cw->scale.data(),
                                                          a, K, dst, N, nullptr);
                if (ok) {
                    g_prof.gemv_i8_ns += prof_now_ns() - t0;
                    g_prof.gemv_i8_cnt++;
                    return true;
                }
            }
            if (M == 1) {
                const uint64_t t0 = prof_now_ns();
                host_mul_mat_f32_from_w8(M, N, K, a, cw->w_i8.data(), cw->scale.data(), dst);
                g_prof.fb_w8_ns += prof_now_ns() - t0;
                g_prof.fb_w8_cnt++;
                return true;
            }
        }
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

static bool lg200_is_1d_f32_elem(const struct ggml_tensor * op, int64_t min_ne0, int64_t max_ne0);
static bool lg200_compute_1d_binop(struct ggml_tensor * node, bool is_mul);
static bool lg200_is_supported_rope(ggml_backend_dev_t dev, const struct ggml_tensor * op);
static bool lg200_compute_rope_f32(struct ggml_tensor * node);

static bool lg200_tensor_overlaps_ptr(const struct ggml_tensor * t, const void * p, size_t bytes) {
    return t && t->data && ranges_overlap(t->data, ggml_nbytes(t), p, bytes);
}

static bool lg200_try_compute_merged_mul_mat(struct ggml_cgraph * cgraph, int start_idx, int * out_last_idx) {
    if (!env_flag("LG200_MERGE_GEMV", true) || !cgraph || start_idx >= cgraph->n_nodes) {
        return false;
    }
    struct ggml_tensor * first = cgraph->nodes[start_idx];
    if (!first || first->op != GGML_OP_MUL_MAT || !first->src[0] || !first->src[1]) {
        return false;
    }
    // Merged Q8 weights can evict the previous layers on every decode step.
    const bool merge_q8 = env_flag("LG200_MERGE_Q8_0", false);
    if (!merge_q8 && first->src[0]->type == GGML_TYPE_Q8_0) {
        return false;
    }
    const int64_t M = ggml_nrows(first->src[1]);
    const int64_t K = first->src[0]->ne[0];
    const int64_t min_m = env_i64("LG200_MMA_MIN_M", 16);
    const int64_t q_batch_max_m = env_i64("LG200_Q_BATCH_MAX_M", 15);
    if (M <= 0 || K < 256 || K > kLg200KMax) {
        return false;
    }
    if (M > 1) {
        if (!env_flag("LG200_Q_BATCH", true) || M >= min_m || M > q_batch_max_m ||
            first->src[1]->ne[2] != 1 || first->src[1]->ne[3] != 1 ||
            !ggml_is_contiguous(first->src[1]) || !ggml_is_contiguous(first) ||
            first->src[1]->nb[1] != static_cast<size_t>(K) * sizeof(float) ||
            first->nb[1] != static_cast<size_t>(first->src[0]->ne[1]) * sizeof(float)) {
            return false;
        }
    }
    const void * src1_ptr = first->src[1]->data;
    const size_t src1_bytes = ggml_nbytes(first->src[1]);
    if (!src1_ptr || src1_bytes == 0) {
        return false;
    }

    const int64_t max_merged_n = env_i64("LG200_MERGE_MAX_N", 163840);
    const int64_t max_part_macs = env_i64("LG200_MERGE_MAX_PART_MACS", 16777216);
    const int64_t first_n = first->src[0]->ne[1];
    if (first_n <= 0 || first_n * K > max_part_macs || first_n >= max_merged_n) {
        return false;
    }
    if (ranges_overlap(first->data, ggml_nbytes(first), src1_ptr, src1_bytes)) {
        return false;
    }
    const CachedWeight * first_cw = g_wcache.get_or_build(first->src[0]);
    if (!first_cw || (first_cw->kind != PackKind::I8 && first_cw->kind != PackKind::Q4K &&
                      first_cw->kind != PackKind::Q6K)) {
        return false;
    }
    const PackKind batch_kind = first_cw->kind;
    if (batch_kind == PackKind::I8) {
        int64_t k_tier = 0;
        int64_t n_pad = 0;
        if (!lggpu_gemv_i8_geometry(first_n, K, &k_tier, &n_pad)) {
            return false;
        }
    } else if ((K % 256) != 0 || ((first_n + 31) / 32) > 16384) {
        return false;
    }

    std::vector<struct ggml_tensor *> batch = {first};
    std::vector<const CachedWeight *> parts = {first_cw};
    std::vector<struct ggml_tensor *> skipped_ops;
    std::vector<struct ggml_tensor *> pending_ops;
    int64_t n_sum = first_n;
    int last_mm_idx = start_idx;
    const bool allow_ffn_lookahead =
        (M == 1) && env_flag("LG200_FUSE_FFN", true) && env_flag("LG200_MERGE_ACROSS_ROPE", true);
    int pending_non_view = 0;
    int pending_deferred_mm = 0;

    for (int j = start_idx + 1; j < cgraph->n_nodes; ++j) {
        struct ggml_tensor * cand = cgraph->nodes[j];
        if (!cand) {
            break;
        }
        if (lg200_op_is_view_like(cand->op)) {
            if (pending_ops.size() >= 16) {
                break;
            }
            pending_ops.push_back(cand);
            continue;
        }
        if (!merge_q8 && cand->op == GGML_OP_MUL_MAT && cand->src[0] && cand->src[0]->type == GGML_TYPE_Q8_0) {
            break;
        }
        if (cand->op == GGML_OP_MUL_MAT && cand->src[0] && cand->src[1] &&
            cand->src[0]->ne[0] == K && ggml_nrows(cand->src[1]) == M &&
            cand->src[1]->data == src1_ptr) {
            const int64_t nk = cand->src[0]->ne[1];
            if (nk <= 0 || nk * K > max_part_macs) {
                break;
            }
            if (M > 1 && (!ggml_is_contiguous(cand) || cand->nb[1] != static_cast<size_t>(nk) * sizeof(float))) {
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
            if (!aliases_prior) {
                auto conflicts_deferred = [&](const struct ggml_tensor * op) -> bool {
                    if (lg200_tensor_overlaps_ptr(op, cand->data, dst_bytes) ||
                        lg200_tensor_overlaps_ptr(op->src[0], cand->data, dst_bytes) ||
                        lg200_tensor_overlaps_ptr(op->src[1], cand->data, dst_bytes) ||
                        lg200_tensor_overlaps_ptr(op->src[2], cand->data, dst_bytes) ||
                        lg200_tensor_overlaps_ptr(op, cand->src[0]->data, src0_bytes)) {
                        return true;
                    }
                    return false;
                };
                for (const struct ggml_tensor * op : skipped_ops) {
                    if (conflicts_deferred(op)) {
                        aliases_prior = true;
                        break;
                    }
                }
                if (!aliases_prior) {
                    for (const struct ggml_tensor * op : pending_ops) {
                        if (conflicts_deferred(op)) {
                            aliases_prior = true;
                            break;
                        }
                    }
                }
            }
            if (aliases_prior) {
                break;
            }
            const CachedWeight * cw = g_wcache.get_or_build(cand->src[0]);
            if (!cw) {
                break;
            }
            if (cw->kind != batch_kind) {
                if (allow_ffn_lookahead && pending_deferred_mm == 0 &&
                    pending_non_view < 6 && pending_ops.size() < 16) {
                    pending_ops.push_back(cand);
                    ++pending_non_view;
                    ++pending_deferred_mm;
                    continue;
                }
                break;
            }
            if (n_sum + nk > max_merged_n) {
                break;
            }
            if (batch_kind == PackKind::I8) {
                int64_t k_tier = 0;
                int64_t n_pad = 0;
                if (!lggpu_gemv_i8_geometry(n_sum + nk, K, &k_tier, &n_pad)) {
                    break;
                }
            } else {
                if (batch.size() >= 4 || (K % 256) != 0 || ((n_sum + nk + 31) / 32) > 16384) {
                    break;
                }
            }
            batch.push_back(cand);
            parts.push_back(cw);
            n_sum += nk;
            last_mm_idx = j;
            skipped_ops.insert(skipped_ops.end(), pending_ops.begin(), pending_ops.end());
            pending_ops.clear();
            pending_non_view = 0;
            pending_deferred_mm = 0;
            continue;
        }
        if (allow_ffn_lookahead && pending_non_view < 6 && pending_ops.size() < 16) {
            bool can_defer = false;
            if (cand->op == GGML_OP_ADD && cand->src[0] && cand->src[1] && cand->src[2] == nullptr &&
                lg200_is_1d_f32_elem(cand, 256, 16384) &&
                ggml_are_same_shape(cand->src[0], cand->src[1]) &&
                ggml_are_same_shape(cand->src[0], cand) &&
                ggml_is_contiguous(cand->src[0]) && ggml_is_contiguous(cand->src[1]) &&
                cand->src[0]->type == GGML_TYPE_F32 && cand->src[1]->type == GGML_TYPE_F32) {
                can_defer = true;
            } else if (lg200_is_supported_rope(nullptr, cand)) {
                can_defer = true;
            }
            if (can_defer && cand->data) {
                const size_t dst_bytes = ggml_nbytes(cand);
                if (!ranges_overlap(cand->data, dst_bytes, src1_ptr, src1_bytes)) {
                    bool writes_weight = false;
                    for (const struct ggml_tensor * prev : batch) {
                        if (ranges_overlap(cand->data, dst_bytes, prev->src[0]->data, ggml_nbytes(prev->src[0]))) {
                            writes_weight = true;
                            break;
                        }
                    }
                    if (!writes_weight) {
                        pending_ops.push_back(cand);
                        ++pending_non_view;
                        continue;
                    }
                }
            }
        }
        break;
    }

    if (batch.size() < 2) {
        return false;
    }

    const bool force_gpu = env_flag("LG200_FORCE_GPU", false);
    if (batch_kind == PackKind::Q4K || batch_kind == PackKind::Q6K) {
        const bool pref = (batch_kind == PackKind::Q4K)
                              ? lggpu_gemv_q4k_preferred(n_sum, K)
                              : lggpu_gemv_q6k_preferred(n_sum, K);
        if (!force_gpu && !pref) {
            return false;
        }
        int64_t n_list[4] = {};
        int64_t y_stride_list[4] = {};
        const void * w_list[4] = {};
        float * y_list[4] = {};
        for (size_t idx = 0; idx < batch.size(); ++idx) {
            n_list[idx] = parts[idx]->n;
            y_stride_list[idx] = parts[idx]->n;
            w_list[idx] = parts[idx]->src;
            y_list[idx] = static_cast<float *>(batch[idx]->data);
        }
        const uint64_t t0 = prof_now_ns();
        bool ok = false;
        if (M == 1) {
            ok = (batch_kind == PackKind::Q4K)
                     ? lggpu_gemv_q4k_multi(static_cast<int>(batch.size()), n_list, K, w_list,
                                            static_cast<const float *>(src1_ptr), y_list, nullptr)
                     : lggpu_gemv_q6k_multi(static_cast<int>(batch.size()), n_list, K, w_list,
                                            static_cast<const float *>(src1_ptr), y_list, nullptr);
        } else {
            ok = (batch_kind == PackKind::Q4K)
                     ? lggpu_gemv_q4k_multi_batch(static_cast<int>(batch.size()), M, n_list, K, w_list,
                                                  static_cast<const float *>(src1_ptr), K,
                                                  y_list, y_stride_list, nullptr)
                     : lggpu_gemv_q6k_multi_batch(static_cast<int>(batch.size()), M, n_list, K, w_list,
                                                  static_cast<const float *>(src1_ptr), K,
                                                  y_list, y_stride_list, nullptr);
        }
        if (!ok) {
            return false;
        }
        for (struct ggml_tensor * op : skipped_ops) {
            if (lg200_op_is_view_like(op->op)) continue;
            if (op->op == GGML_OP_ADD) {
                if (!lg200_compute_1d_binop(op, false)) return false;
            } else if (op->op == GGML_OP_ROPE) {
                if (!lg200_compute_rope_f32(op)) return false;
            } else if (op->op == GGML_OP_MUL_MAT) {
                if (!lg200_compute_mul_mat(op)) return false;
            }
        }
        g_prof.gemv_merged_ns += prof_now_ns() - t0;
        g_prof.gemv_merged_cnt++;
        g_prof.gemv_merged_nodes += static_cast<uint64_t>(batch.size());
        *out_last_idx = last_mm_idx;
        return true;
    }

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
    const size_t y_cap = static_cast<size_t>(M) * static_cast<size_t>(std::max(n_sum, n_pad));
    if (y_buf.size() < y_cap) {
        y_buf.resize(y_cap);
    }

    if (M == 1) {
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
    } else {
        if (!lggpu_gemv_i8_batch(M, n_sum, K, mw->w_i8.data(), mw->scale.data(),
                                 static_cast<const float *>(src1_ptr), K,
                                 y_buf.data(), n_sum, nullptr)) {
            return false;
        }
        int64_t off = 0;
        for (struct ggml_tensor * node : batch) {
            const int64_t nj = node->src[0]->ne[1];
            float * ndst = static_cast<float *>(node->data);
            for (int64_t r = 0; r < M; ++r) {
                std::memcpy(ndst + r * nj, y_buf.data() + r * n_sum + off,
                            static_cast<size_t>(nj) * sizeof(float));
            }
            off += nj;
        }
    }
    for (struct ggml_tensor * op : skipped_ops) {
        if (lg200_op_is_view_like(op->op)) continue;
        if (op->op == GGML_OP_ADD) {
            if (!lg200_compute_1d_binop(op, false)) return false;
        } else if (op->op == GGML_OP_ROPE) {
            if (!lg200_compute_rope_f32(op)) return false;
        } else if (op->op == GGML_OP_MUL_MAT) {
            if (!lg200_compute_mul_mat(op)) return false;
        }
    }
    g_prof.gemv_merged_ns += prof_now_ns() - t0;
    g_prof.gemv_merged_cnt++;
    g_prof.gemv_merged_nodes += static_cast<uint64_t>(batch.size());
    *out_last_idx = last_mm_idx;
    return true;
}

static bool lg200_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft);

static bool lg200_is_1d_f32_elem(const struct ggml_tensor * op, int64_t min_ne0, int64_t max_ne0) {
    if (!op || op->type != GGML_TYPE_F32 || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return op->ne[0] >= min_ne0 && op->ne[0] <= max_ne0 && ggml_is_contiguous(op);
}

static bool lg200_is_supported_rope(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto buft_ok = [&](const struct ggml_tensor * t) -> bool {
        return !dev || !t || !t->buffer || lg200_supports_buft(dev, t->buffer->buft);
    };
    if (!op || op->op != GGML_OP_ROPE || !op->src[0] || !op->src[1]) return false;
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    if (op->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->ne[2] != 1 || op->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (op->nb[0] != sizeof(float) || src0->nb[0] != sizeof(float) || !ggml_are_same_shape(src0, op)) {
        return false;
    }
    if (src1->ne[0] < 1 || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int32_t n_dims = ggml_get_op_params_i32(op, 1);
    const int32_t mode   = ggml_get_op_params_i32(op, 2);
    const int32_t n_offs = ggml_get_op_params_i32(op, 15);
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }
    if (n_dims <= 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 || n_offs + n_dims > op->ne[0]) {
        return false;
    }
    if (op->ne[0] * op->ne[1] > 8192) {
        return false;
    }
    if (src2 && (src2->type != GGML_TYPE_F32 || src2->ne[0] < n_dims / 2 || !ggml_is_contiguous(src2))) {
        return false;
    }
    return buft_ok(src0) && buft_ok(src1) && buft_ok(src2);
}

static bool lg200_compute_rope_f32(struct ggml_tensor * node) {
    if (!node || !node->data || !node->src[0] || !node->src[0]->data ||
        !node->src[1] || !node->src[1]->data) {
        return false;
    }
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    const struct ggml_tensor * src2 = node->src[2];
    const int32_t n_dims     = ggml_get_op_params_i32(node, 1);
    const int32_t mode       = ggml_get_op_params_i32(node, 2);
    const int32_t n_ctx_orig = ggml_get_op_params_i32(node, 4);
    float freq_base = 0.0f, freq_scale = 0.0f, ext_factor = 0.0f;
    float attn_factor = 0.0f, beta_fast = 0.0f, beta_slow = 0.0f;
    std::memcpy(&freq_base,   node->op_params +  5, sizeof(float));
    std::memcpy(&freq_scale,  node->op_params +  6, sizeof(float));
    std::memcpy(&ext_factor,  node->op_params +  7, sizeof(float));
    std::memcpy(&attn_factor, node->op_params +  8, sizeof(float));
    std::memcpy(&beta_fast,   node->op_params +  9, sizeof(float));
    std::memcpy(&beta_slow,   node->op_params + 10, sizeof(float));
    const int32_t n_offs     = ggml_get_op_params_i32(node, 15);
    const bool truncate      = ggml_rope_get_truncate(node);

    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
    float corr_dims[2] = {};
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
    const float * freq_factors = src2 ? static_cast<const float *>(src2->data) : nullptr;
    const int32_t pos0 = static_cast<const int32_t *>(src1->data)[0];

    thread_local std::vector<float> cache_buf;
    if (static_cast<int64_t>(cache_buf.size()) < n_dims) {
        cache_buf.resize(static_cast<size_t>(n_dims));
    }
    float * cache = cache_buf.data();
    float theta = static_cast<float>(pos0);
    for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        const float theta_extrap = theta / ff;
        const float theta_interp = freq_scale * theta_extrap;
        float th = theta_interp;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const float low = corr_dims[0];
            const float high = corr_dims[1];
            const float ramp = 1.0f - std::min(1.0f, std::max(0.0f,
                (static_cast<float>(i0 / 2) - low) / std::max(0.001f, high - low)));
            const float ramp_mix = ramp * ext_factor;
            th = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
        }
        cache[i0 + 0] = std::cos(th) * mscale;
        cache[i0 + 1] = std::sin(th) * mscale;
        theta *= theta_scale;
    }

    const int64_t ne0 = node->ne[0];
    const int64_t ne1 = node->ne[1];
    const char * src0_base = static_cast<const char *>(src0->data);
    char * dst_base = static_cast<char *>(node->data);
    const size_t nb01 = src0->nb[1];
    const size_t nb1  = node->nb[1];
    const int scale = (mode == GGML_ROPE_TYPE_NORMAL) ? 1 : 2;
    const int64_t n_offset = (mode == GGML_ROPE_TYPE_NORMAL) ? 1 : (n_dims / 2);

    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        const float * srow = reinterpret_cast<const float *>(src0_base + static_cast<size_t>(i1) * nb01);
        float * drow       = reinterpret_cast<float *>(dst_base + static_cast<size_t>(i1) * nb1);
        const float * srot = srow + n_offs;
        float * drot       = drow + n_offs;
        for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
            const int64_t ic = (scale == 1) ? i0 : (i0 / 2);
            const float c = cache[i0 + 0];
            const float s = cache[i0 + 1];
            const float x0 = srot[ic];
            const float x1 = srot[ic + n_offset];
            drot[ic]            = x0 * c - x1 * s;
            drot[ic + n_offset] = x0 * s + x1 * c;
        }
        if (drow != srow) {
            if (n_offs > 0) {
                std::memcpy(drow, srow, static_cast<size_t>(n_offs) * sizeof(float));
            }
            const int64_t tail = n_offs + n_dims;
            if (tail < ne0) {
                std::memcpy(drow + tail, srow + tail, static_cast<size_t>(ne0 - tail) * sizeof(float));
            }
        }
    }
    return true;
}

static bool lg200_is_supported_ffn_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto buft_ok = [&](const struct ggml_tensor * t) -> bool {
        return !t || !t->buffer || lg200_supports_buft(dev, t->buffer->buft);
    };
    if (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) {
        if (!op->src[0] || !op->src[1] || op->src[2] != nullptr) return false;
        const int64_t min_ne0 = (op->op == GGML_OP_ADD) ? 256 : 1536;
        if (!lg200_is_1d_f32_elem(op, min_ne0, 16384)) return false;
        if (!ggml_are_same_shape(op->src[0], op->src[1]) || !ggml_are_same_shape(op->src[0], op)) return false;
        if (!ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1])) return false;
        return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
               buft_ok(op->src[0]) && buft_ok(op->src[1]);
    }
    if (op->op == GGML_OP_ROPE) {
        return lg200_is_supported_rope(dev, op);
    }
    if (op->op == GGML_OP_RMS_NORM) {
        if (!op->src[0] || op->src[1] != nullptr) return false;
        if (!lg200_is_1d_f32_elem(op, 1536, 16384)) return false;
        if (!ggml_are_same_shape(op->src[0], op) || !ggml_is_contiguous(op->src[0])) return false;
        return op->src[0]->type == GGML_TYPE_F32 && buft_ok(op->src[0]);
    }
    if (op->op == GGML_OP_GLU) {
        if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || !op->src[0] || op->src[2] != nullptr) return false;
        if (!lg200_is_1d_f32_elem(op, 1024, 16384)) return false;
        const struct ggml_tensor * s0 = op->src[0];
        const struct ggml_tensor * s1 = op->src[1];
        if (s0->type != GGML_TYPE_F32 || s0->ne[1] != 1 || s0->ne[2] != 1 || s0->ne[3] != 1 || !ggml_is_contiguous(s0)) {
            return false;
        }
        if (s1) {
            if (s1->type != GGML_TYPE_F32 || !ggml_are_same_shape(s0, s1) || !ggml_is_contiguous(s1) ||
                s0->ne[0] != op->ne[0]) {
                return false;
            }
        } else if (s0->ne[0] != op->ne[0] * 2) {
            return false;
        }
        return buft_ok(s0) && buft_ok(s1);
    }
    return false;
}

static bool lg200_compute_1d_binop(struct ggml_tensor * node, bool is_mul) {
    if (!node || !node->data || !node->src[0]->data || !node->src[1]->data) return false;
    const float * a = static_cast<const float *>(node->src[0]->data);
    const float * b = static_cast<const float *>(node->src[1]->data);
    float * dst = static_cast<float *>(node->data);
    const int64_t n = node->ne[0];
    int64_t i = 0;
#if defined(__loongarch_sx)
    for (; i + 4 <= n; i += 4) {
        __m128 va, vb;
        std::memcpy(&va, a + i, 16);
        std::memcpy(&vb, b + i, 16);
        __m128 vc = is_mul ? __lsx_vfmul_s(va, vb) : __lsx_vfadd_s(va, vb);
        std::memcpy(dst + i, &vc, 16);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = is_mul ? (a[i] * b[i]) : (a[i] + b[i]);
    }
    return true;
}

static bool lg200_compute_1d_rms_norm(struct ggml_tensor * node) {
    if (!node || !node->data || !node->src[0]->data) return false;
    const float * x = static_cast<const float *>(node->src[0]->data);
    float * y = static_cast<float *>(node->data);
    const int64_t n = node->ne[0];
    float eps = 0.0f;
    std::memcpy(&eps, node->op_params, sizeof(float));
    double sum = 0.0;
#if defined(__loongarch_sx)
    __m128 vsum0 = (__m128)__lsx_vldi(0);
    __m128 vsum1 = (__m128)__lsx_vldi(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128 x0, x1;
        std::memcpy(&x0, x + i, 16);
        std::memcpy(&x1, x + i + 4, 16);
        vsum0 = __lsx_vfmadd_s(x0, x0, vsum0);
        vsum1 = __lsx_vfmadd_s(x1, x1, vsum1);
    }
    __m128 vsum = __lsx_vfadd_s(vsum0, vsum1);
    float tmp[4];
    std::memcpy(tmp, &vsum, 16);
    sum = static_cast<double>(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
    for (; i < n; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
#else
    for (int64_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
#endif
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n)) + eps);
    int64_t j = 0;
#if defined(__loongarch_sx)
    using v4f_lsx = float __attribute__((vector_size(16)));
    const v4f_lsx vscale_v = {scale, scale, scale, scale};
    const __m128 vscale = (__m128)vscale_v;
    for (; j + 4 <= n; j += 4) {
        __m128 vx;
        std::memcpy(&vx, x + j, 16);
        __m128 vy = __lsx_vfmul_s(vx, vscale);
        std::memcpy(y + j, &vy, 16);
    }
#endif
    for (; j < n; ++j) {
        y[j] = x[j] * scale;
    }
    return true;
}

static bool lg200_compute_1d_swiglu(struct ggml_tensor * node) {
    if (!node || !node->data || !node->src[0]->data) return false;
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    const int64_t nc = node->ne[0];
    const float * g = static_cast<const float *>(src0->data);
    const float * u = src1 ? static_cast<const float *>(src1->data) : g;
    if (!src1) {
        const int32_t swapped = ggml_get_op_params_i32(node, 1);
        g += swapped ? nc : 0;
        u += swapped ? 0 : nc;
    }
    float * dst = static_cast<float *>(node->data);
    int64_t i = 0;
#if defined(__loongarch_sx)
    using v4f_lsx = float __attribute__((vector_size(16)));
    const __m128 v_one   = (__m128)v4f_lsx{1.0f, 1.0f, 1.0f, 1.0f};
    const __m128 v_minz  = (__m128)v4f_lsx{-87.3f, -87.3f, -87.3f, -87.3f};
    const __m128 v_maxz  = (__m128)v4f_lsx{88.0f, 88.0f, 88.0f, 88.0f};
    const __m128 v_log2e = (__m128)v4f_lsx{1.4426950408889634f, 1.4426950408889634f, 1.4426950408889634f, 1.4426950408889634f};
    const __m128 v_ln2hi = (__m128)v4f_lsx{-0.693359375f, -0.693359375f, -0.693359375f, -0.693359375f};
    const __m128 v_ln2lo = (__m128)v4f_lsx{2.12194440e-4f, 2.12194440e-4f, 2.12194440e-4f, 2.12194440e-4f};
    const __m128 v_c5    = (__m128)v4f_lsx{0.008333334f, 0.008333334f, 0.008333334f, 0.008333334f};
    const __m128 v_c4    = (__m128)v4f_lsx{0.041666668f, 0.041666668f, 0.041666668f, 0.041666668f};
    const __m128 v_c3    = (__m128)v4f_lsx{0.16666667f, 0.16666667f, 0.16666667f, 0.16666667f};
    const __m128 v_c2    = (__m128)v4f_lsx{0.5f, 0.5f, 0.5f, 0.5f};
    const __m128i v_127  = __lsx_vreplgr2vr_w(127);
    const __m128 v_zero  = (__m128)__lsx_vldi(0);
    for (; i + 4 <= nc; i += 4) {
        __m128 vx, vu;
        std::memcpy(&vx, g + i, 16);
        std::memcpy(&vu, u + i, 16);
        __m128 vz = __lsx_vfsub_s(v_zero, vx);
        vz = __lsx_vfmax_s(v_minz, __lsx_vfmin_s(v_maxz, vz));
        __m128 vn = __lsx_vfrint_s(__lsx_vfmul_s(vz, v_log2e));
        __m128 vf = __lsx_vfmadd_s(vn, v_ln2hi, vz);
        vf = __lsx_vfmadd_s(vn, v_ln2lo, vf);
        __m128 vp = __lsx_vfmadd_s(vf, v_c5, v_c4);
        vp = __lsx_vfmadd_s(vf, vp, v_c3);
        vp = __lsx_vfmadd_s(vf, vp, v_c2);
        vp = __lsx_vfmadd_s(vf, vp, v_one);
        vp = __lsx_vfmadd_s(vf, vp, v_one);
        __m128i ni = __lsx_vadd_w(__lsx_vftint_w_s(vn), v_127);
        __m128 pow2 = (__m128)__lsx_vslli_w(ni, 23);
        __m128 exp_neg = __lsx_vfmul_s(vp, pow2);
        __m128 silu = __lsx_vfdiv_s(vx, __lsx_vfadd_s(v_one, exp_neg));
        __m128 vy = __lsx_vfmul_s(silu, vu);
        std::memcpy(dst + i, &vy, 16);
    }
#endif
    for (; i < nc; ++i) {
        const float xi = g[i];
        dst[i] = (xi / (1.0f + std::exp(-xi))) * u[i];
    }
    return true;
}

static enum ggml_status lg200_graph_compute(ggml_backend_t, struct ggml_cgraph * cgraph) {
    const uint64_t gt0 = prof_now_ns();
    // Instrumentation only: count MUL_MAT dispatches per graph and how many of
    // them directly follow another dispatch with no host-side op in between.
    // That adjacency count bounds what a two-slot async submit could overlap.
    int mm_dispatches = 0;
    int adjacent_pairs = 0;
    bool prev_was_mm = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (lg200_op_is_view_like(node->op)) {
            continue;
        }
        if (node->op == GGML_OP_ADD) {
            const uint64_t ht0 = prof_now_ns();
            const bool ok = lg200_compute_1d_binop(node, false);
            g_prof.host_ns += prof_now_ns() - ht0;
            g_prof.host_cnt++;
            if (!ok) return GGML_STATUS_FAILED;
            prev_was_mm = false;
            continue;
        }
        if (node->op == GGML_OP_MUL) {
            const uint64_t ht0 = prof_now_ns();
            const bool ok = lg200_compute_1d_binop(node, true);
            g_prof.host_ns += prof_now_ns() - ht0;
            g_prof.host_cnt++;
            if (!ok) return GGML_STATUS_FAILED;
            prev_was_mm = false;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM) {
            const uint64_t ht0 = prof_now_ns();
            const bool ok = lg200_compute_1d_rms_norm(node);
            g_prof.host_ns += prof_now_ns() - ht0;
            g_prof.host_cnt++;
            if (!ok) return GGML_STATUS_FAILED;
            prev_was_mm = false;
            continue;
        }
        if (node->op == GGML_OP_GLU) {
            const uint64_t ht0 = prof_now_ns();
            const bool ok = lg200_compute_1d_swiglu(node);
            g_prof.host_ns += prof_now_ns() - ht0;
            g_prof.host_cnt++;
            if (!ok) return GGML_STATUS_FAILED;
            prev_was_mm = false;
            continue;
        }
        if (node->op == GGML_OP_ROPE) {
            const uint64_t ht0 = prof_now_ns();
            const bool ok = lg200_compute_rope_f32(node);
            g_prof.host_ns += prof_now_ns() - ht0;
            g_prof.host_cnt++;
            if (!ok) return GGML_STATUS_FAILED;
            prev_was_mm = false;
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            int last_idx = i;
            if (lg200_try_compute_merged_mul_mat(cgraph, i, &last_idx)) {
                i = last_idx;
                if (prev_was_mm) ++adjacent_pairs;
                prev_was_mm = true;
                ++mm_dispatches;
                continue;
            }
            if (!lg200_compute_mul_mat(node)) {
                return GGML_STATUS_FAILED;
            }
            if (prev_was_mm) ++adjacent_pairs;
            prev_was_mm = true;
            ++mm_dispatches;
            continue;
        }
        GGML_LOG_ERROR("lg200: unsupported op %s (%d)\n", ggml_op_name(node->op), static_cast<int>(node->op));
        return GGML_STATUS_FAILED;
    }
    g_prof.gc_ns += prof_now_ns() - gt0;
    g_prof.gc_cnt++;
    g_prof.gc_mm_total += static_cast<uint64_t>(mm_dispatches);
    g_prof.gc_adjacent_total += static_cast<uint64_t>(adjacent_pairs);
    if (mm_dispatches > 0) g_prof.gc_with_mm++;
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_t lg200_init_backend(ggml_backend_dev_t dev, const char *) {
    if (lggpu_rt_init() != 0) {
        GGML_LOG_ERROR("lg200: lggpu_rt_init failed: %s\n", lggpu_rt_last_error());
        return nullptr;
    }
    ensure_lg200_cache_hook();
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
    if (env_flag("LG200_FUSE_FFN", true) && lg200_is_supported_ffn_op(dev, op)) {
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
        const int64_t def_min_macs =
            (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) ? 393216 : 524288;
        const int64_t min_decode_macs = env_i64("LG200_DECODE_MIN_MACS", def_min_macs);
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
