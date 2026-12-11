#if defined(__loongarch_asx)
#    include <lasxintrin.h>
#elif defined(__loongarch_sx)
#    include <lsxintrin.h>
#endif

#include <cstdint>
#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-backend-impl.h"
#include "ggml-common.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "simd-mappings.h"
#include "traits.h"

#include <cassert>
#include <cmath>
#include <cstdio>   // for GGML_ASSERT
#include <cstdlib>  // for qsort
#include <cstring>

#define GGML_CPU_CLANG_WORKAROUND
#include "../../repack.h"

#if defined(__GNUC__)
#    pragma GCC diagnostic ignored "-Woverlength-strings"
#endif

#define UNUSED GGML_UNUSED

#if defined(__loongarch_asx)
static inline __m128 lasx_extract_128_lo_s(__m256 a) {
    __m128 r;
    __asm__("" : "=f"(r) : "0"(a));
    return r;
}

static inline __m128 lasx_extract_128_hi_s(__m256 a) {
    __m256i t = __lasx_xvpermi_d((__m256i) a, 0x0e);
    __m128  r;
    __asm__("" : "=f"(r) : "0"(t));
    return r;
}

static inline void lasx_decode_q4_K_scales(const uint8_t * scales, uint32_t * out) {
    const int     perm[8]      = { 0, 1, 2, 2, 3, 4, 5, 5 };
    const int     last_perm[8] = { 2, 3, 4, 4, 5, 6, 7, 7 };
    const int     shifts[8]    = { 0, 4, 0, 4, 0, 4, 0, 4 };
    const __m256i shift        = __lasx_xvld(shifts, 0);
    for (int i = 0; i < 4; i++) {
        const int     offset  = i < 3 ? i * 24 : 64;
        const __m256i indices = __lasx_xvld(i < 3 ? perm : last_perm, 0);
        const __m256i raw     = __lasx_xvperm_w(__lasx_xvld(scales + offset, 0), indices);
        const __m256i low     = __lasx_xvandi_b(raw, 0x3f);
        __m256i       high    = __lasx_xvslli_b(__lasx_xvsrli_b(raw, 6), 4);
        __m256i       nibble  = __lasx_xvsrl_w(__lasx_xvshuf4i_w(raw, 0xaa), shift);
        high                  = __lasx_xvor_v(high, __lasx_xvandi_b(nibble, 0x0f));
        __lasx_xvst(__lasx_xvilvl_w(high, low), out + i * 8, 0);
    }
}
#elif defined(__loongarch_sx)
static inline void lsx_decode_q4_K_scales_pair(const uint8_t * scales, __m128i & sc_b, __m128i & mn_b) {
    const __m128i r0   = __lsx_vld(scales, 0);
    const __m128i r1   = __lsx_vld(scales, 8);
    const __m128i s0   = __lsx_vshuf4i_w(r0, 0x9c);
    const __m128i hi   = __lsx_vilvh_w(r1, s0);
    const __m128i a    = __lsx_vilvl_d(hi, s0);
    const __m128i b    = __lsx_vilvh_d(hi, hi);
    const __m128i lo03 = __lsx_vandi_b(a, 0x3f);
    const __m128i top2 = __lsx_vandi_b(__lsx_vsrli_b(a, 2), 0x30);
    const __m128i nib  = __lsx_vilvl_d(__lsx_vsrli_b(b, 4), __lsx_vandi_b(b, 0x0f));
    const __m128i hi47 = __lsx_vor_v(nib, top2);
    sc_b               = __lsx_vilvl_w(hi47, lo03);
    mn_b               = __lsx_vilvh_w(hi47, lo03);
}

template <typename DecodeScalesFn>
static inline void lsx_gemm_q4_K_half(const int8_t *    a_base,
                                      const uint8_t *   b_base,
                                      DecodeScalesFn && decode_scales,
                                      __m128i           sumv[4]) {
    __m128i slo01[4], slo23[4], shi01[4], shi23[4];
#    pragma GCC unroll 4
    for (int ik = 0; ik < 4; ik++) {
        const uint8_t * b_k    = b_base + ik * 64;
        const __m128i   vx01   = __lsx_vld(b_k, 0);
        const __m128i   vx23   = __lsx_vld(b_k, 16);
        const __m128i   vx01_l = __lsx_vandi_b(vx01, 0x0f);
        const __m128i   vx01_h = __lsx_vsrli_b(vx01, 4);
        const __m128i   vx23_l = __lsx_vandi_b(vx23, 0x0f);
        const __m128i   vx23_h = __lsx_vsrli_b(vx23, 4);
        const int8_t *  a_k    = a_base + ik * 32;
        auto            dot_acc = [&](__m128i & acc, __m128i b, __m128i a) {
            if (ik == 0) {
                acc = __lsx_vmulwev_h_b(b, a);
                acc = __lsx_vmaddwod_h_b(acc, b, a);
            } else {
                acc = __lsx_vmaddwev_h_b(acc, b, a);
                acc = __lsx_vmaddwod_h_b(acc, b, a);
            }
        };
        {
            const __m128i a_lo01 = __lsx_vld(a_k, 0);
            const __m128i av0    = __lsx_vreplvei_d(a_lo01, 0);
            const __m128i av1    = __lsx_vreplvei_d(a_lo01, 1);
            dot_acc(slo01[0], vx01_l, av0);
            dot_acc(slo23[0], vx23_l, av0);
            dot_acc(slo01[1], vx01_l, av1);
            dot_acc(slo23[1], vx23_l, av1);
        }
        {
            const __m128i a_lo23 = __lsx_vld(a_k, 16);
            const __m128i av2    = __lsx_vreplvei_d(a_lo23, 0);
            const __m128i av3    = __lsx_vreplvei_d(a_lo23, 1);
            dot_acc(slo01[2], vx01_l, av2);
            dot_acc(slo23[2], vx23_l, av2);
            dot_acc(slo01[3], vx01_l, av3);
            dot_acc(slo23[3], vx23_l, av3);
        }
        {
            const __m128i a_hi01 = __lsx_vld(a_k, 128);
            const __m128i av0    = __lsx_vreplvei_d(a_hi01, 0);
            const __m128i av1    = __lsx_vreplvei_d(a_hi01, 1);
            dot_acc(shi01[0], vx01_h, av0);
            dot_acc(shi23[0], vx23_h, av0);
            dot_acc(shi01[1], vx01_h, av1);
            dot_acc(shi23[1], vx23_h, av1);
        }
        {
            const __m128i a_hi23 = __lsx_vld(a_k, 144);
            const __m128i av2    = __lsx_vreplvei_d(a_hi23, 0);
            const __m128i av3    = __lsx_vreplvei_d(a_hi23, 1);
            dot_acc(shi01[2], vx01_h, av2);
            dot_acc(shi23[2], vx23_h, av2);
            dot_acc(shi01[3], vx01_h, av3);
            dot_acc(shi23[3], vx23_h, av3);
        }
    }
    __m128i sc_ev, sc_od;
    decode_scales(sc_ev, sc_od);
    for (int m = 0; m < 4; m++) {
        const __m128i c_lo01 = __lsx_vhaddw_w_h(slo01[m], slo01[m]);
        const __m128i c_lo23 = __lsx_vhaddw_w_h(slo23[m], slo23[m]);
        const __m128i s_lo   = __lsx_vadd_w(__lsx_vpickev_w(c_lo23, c_lo01), __lsx_vpickod_w(c_lo23, c_lo01));
        const __m128i c_hi01 = __lsx_vhaddw_w_h(shi01[m], shi01[m]);
        const __m128i c_hi23 = __lsx_vhaddw_w_h(shi23[m], shi23[m]);
        const __m128i s_hi   = __lsx_vadd_w(__lsx_vpickev_w(c_hi23, c_hi01), __lsx_vpickod_w(c_hi23, c_hi01));
        sumv[m]              = __lsx_vmadd_w(sumv[m], s_lo, sc_ev);
        sumv[m]              = __lsx_vmadd_w(sumv[m], s_hi, sc_od);
    }
}

static inline __m128i lsx_q4_dot(__m128i dot, __m128i b_lo, __m128i b_hi, __m128i a_lo, __m128i a_hi) {
    dot = __lsx_vmaddwev_h_b(dot, b_lo, a_lo);
    dot = __lsx_vmaddwod_h_b(dot, b_lo, a_lo);
    dot = __lsx_vmaddwev_h_b(dot, b_hi, a_hi);
    return __lsx_vmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m128i lsx_q4_dot16(__m128i b_lo, __m128i b_hi, __m128i a_lo, __m128i a_hi) {
    __m128i dot = __lsx_vmulwev_h_b(b_lo, a_lo);
    dot         = __lsx_vmaddwod_h_b(dot, b_lo, a_lo);
    dot         = __lsx_vmaddwev_h_b(dot, b_hi, a_hi);
    return __lsx_vmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m128i lsx_q4_sum(__m128i cols_0_1, __m128i cols_2_3) {
    cols_0_1 = __lsx_vhaddw_w_h(cols_0_1, cols_0_1);
    cols_2_3 = __lsx_vhaddw_w_h(cols_2_3, cols_2_3);
    return __lsx_vadd_w(__lsx_vpickev_w(cols_2_3, cols_0_1), __lsx_vpickod_w(cols_2_3, cols_0_1));
}
#endif

void ggml_quantize_mat_q8_0_4x8(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

#if defined(__loongarch_asx)
    float  id[4];
    __m256 srcv[4][4];
    __m256 idvec[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            __m256 v0 = (__m256) __lasx_xvld(x + row_iter * k + i * 32, 0);
            __m256 v1 = (__m256) __lasx_xvld(x + row_iter * k + i * 32, 32);
            __m256 v2 = (__m256) __lasx_xvld(x + row_iter * k + i * 32, 64);
            __m256 v3 = (__m256) __lasx_xvld(x + row_iter * k + i * 32, 96);

            const __m256 sign_bit = (__m256) __lasx_xvreplgr2vr_w(0x80000000);
            __m256       max_abs  = (__m256) __lasx_xvandn_v((__m256i) sign_bit, (__m256i) v0);
            max_abs = __lasx_xvfmax_s(max_abs, (__m256) __lasx_xvandn_v((__m256i) sign_bit, (__m256i) v1));
            max_abs = __lasx_xvfmax_s(max_abs, (__m256) __lasx_xvandn_v((__m256i) sign_bit, (__m256i) v2));
            max_abs = __lasx_xvfmax_s(max_abs, (__m256) __lasx_xvandn_v((__m256i) sign_bit, (__m256i) v3));

            __m128 max4 = __lsx_vfmax_s(lasx_extract_128_hi_s(max_abs), lasx_extract_128_lo_s(max_abs));
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0x4e));
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0xb1));
            float max_scalar;
            __asm__("" : "=f"(max_scalar) : "0"(max4));

            // Divided by 127.f to mirror results in quantize_row_q8_0
            const float d = max_scalar / 127.f;
            id[row_iter]  = (max_scalar != 0.0f) ? 127.f / max_scalar : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);

            srcv[row_iter][0] = v0;
            srcv[row_iter][1] = v1;
            srcv[row_iter][2] = v2;
            srcv[row_iter][3] = v3;
            idvec[row_iter]   = (__m256) __lasx_xvldrepl_w(id + row_iter, 0);
        }

        for (int j = 0; j < 4; j++) {
            __m256 v0 = __lasx_xvfmul_s(srcv[0][j], idvec[0]);
            __m256 v1 = __lasx_xvfmul_s(srcv[1][j], idvec[1]);
            __m256 v2 = __lasx_xvfmul_s(srcv[2][j], idvec[2]);
            __m256 v3 = __lasx_xvfmul_s(srcv[3][j], idvec[3]);

            __m256i i0 = __lasx_xvftintrne_w_s(v0);
            __m256i i1 = __lasx_xvftintrne_w_s(v1);
            __m256i i2 = __lasx_xvftintrne_w_s(v2);
            __m256i i3 = __lasx_xvftintrne_w_s(v3);

            i0 = __lasx_xvssrani_h_w(i1, i0, 0);
            i2 = __lasx_xvssrani_h_w(i3, i2, 0);
            i0 = __lasx_xvssrani_b_h(i2, i0, 0);

            const int     perm_mask[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
            const __m256i perm         = __lasx_xvld(perm_mask, 0);
            i0                         = __lasx_xvperm_w(i0, perm);

            __lasx_xvst(i0, y[i].qs + 32 * j, 0);
        }
    }

#elif defined(__loongarch_sx)
    __m128        idvec[4];
    const __m128i sign_bit = __lsx_vreplgr2vr_w(0x80000000);

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            const float * row_ptr = x + row_iter * k + i * 32;
            __m128        max_abs = (__m128) __lsx_vldi(0);
            for (int j = 0; j < 8; j++) {
                const __m128 v = (__m128) __lsx_vld(row_ptr + j * 4, 0);
                max_abs        = __lsx_vfmax_s(max_abs, (__m128) __lsx_vandn_v(sign_bit, (__m128i) v));
            }
            max_abs = __lsx_vfmax_s(max_abs, (__m128) __lsx_vshuf4i_w((__m128i) max_abs, 0x4e));
            max_abs = __lsx_vfmax_s(max_abs, (__m128) __lsx_vshuf4i_w((__m128i) max_abs, 0xb1));
            const float max_scalar = ((v4f32) max_abs)[0];

            const float d    = max_scalar / 127.f;
            const float id_s = (max_scalar != 0.0f) ? 127.f / max_scalar : 0.0f;
            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
            idvec[row_iter]  = (__m128) __lsx_vreplfr2vr_s(id_s);
        }

        for (int j = 0; j < 4; j++) {
            const float * base = x + i * 32 + j * 8;
            __m128i       h[4];
            for (int r = 0; r < 4; r++) {
                const __m128i i_lo = __lsx_vftintrne_w_s(__lsx_vfmul_s((__m128) __lsx_vld(base + r * k + 0, 0), idvec[r]));
                const __m128i i_hi = __lsx_vftintrne_w_s(__lsx_vfmul_s((__m128) __lsx_vld(base + r * k + 4, 0), idvec[r]));
                h[r]               = __lsx_vssrani_h_w(i_hi, i_lo, 0);
            }
            const __m128i p01 = __lsx_vssrani_b_h(h[1], h[0], 0);
            const __m128i p23 = __lsx_vssrani_b_h(h[3], h[2], 0);
            __lsx_vst(p01, y[i].qs + 32 * j + 0, 0);
            __lsx_vst(p23, y[i].qs + 32 * j + 16, 0);
        }
    }

#else
    UNUSED(nb);
    UNUSED(y);
    ggml_quantize_mat_q8_0_4x8_generic(x, vy, k);
#endif
}

#if defined(__loongarch_asx)
static inline __m256i lasx_q4_0_dot(__m256i dot, __m256i b_lo, __m256i b_hi, __m256i a_lo, __m256i a_hi) {
    dot = __lasx_xvmaddwev_h_b(dot, b_lo, a_lo);
    dot = __lasx_xvmaddwod_h_b(dot, b_lo, a_lo);
    dot = __lasx_xvmaddwev_h_b(dot, b_hi, a_hi);
    return __lasx_xvmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m256i lasx_q4_0_sum(__m256i cols_0_3, __m256i cols_4_7) {
    // Eight products of signed 4-bit and 8-bit values fit in int16.
    cols_0_3 = __lasx_xvhaddw_w_h(cols_0_3, cols_0_3);
    cols_4_7 = __lasx_xvhaddw_w_h(cols_4_7, cols_4_7);
    return __lasx_xvpermi_d(
        __lasx_xvadd_w(__lasx_xvpickev_w(cols_4_7, cols_0_3), __lasx_xvpickod_w(cols_4_7, cols_0_3)), 0xd8);
}
#endif

void ggml_gemv_q4_0_8x8_q8_0(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_0 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb    = n / QK4_0;
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + x * nb;
        __m256               sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            __m256i sum0 = __lasx_xvldi(0);
            __m256i sum1 = __lasx_xvldi(0);
            for (int k = 0; k < 2; k++) {
                const __m256i a_lo  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m256i a_hi  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m256i b0    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                const __m256i b1    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                const __m256i b0_lo = __lasx_xvsrai_b(__lasx_xvslli_b(b0, 4), 4);
                const __m256i b0_hi = __lasx_xvsrai_b(b0, 4);
                const __m256i b1_lo = __lasx_xvsrai_b(__lasx_xvslli_b(b1, 4), 4);
                const __m256i b1_hi = __lasx_xvsrai_b(b1, 4);
                sum0                = lasx_q4_0_dot(sum0, b0_lo, b0_hi, a_lo, a_hi);
                sum1                = lasx_q4_0_dot(sum1, b1_lo, b1_hi, a_lo, a_hi);
            }
            const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a_ptr[l].d, 0));
            const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
            const __m256 dot = __lasx_xvffint_s_w(lasx_q4_0_sum(sum0, sum1));
            sumf             = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_0 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb    = n / QK4_0;
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_q4_0x8 * b_ptr   = (const block_q4_0x8 *) vx + x * nb;
        __m128               sumf_lo = (__m128) __lsx_vldi(0);
        __m128               sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            __m128i sum01 = __lsx_vldi(0);
            __m128i sum23 = __lsx_vldi(0);
            __m128i sum45 = __lsx_vldi(0);
            __m128i sum67 = __lsx_vldi(0);
            for (int k = 0; k < 2; k++) {
                const __m128i a_lo   = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m128i a_hi   = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m128i b01    = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                const __m128i b23    = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                const __m128i b45    = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                const __m128i b67    = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                sum01 = lsx_q4_dot(sum01, __lsx_vsrai_b(__lsx_vslli_b(b01, 4), 4), __lsx_vsrai_b(b01, 4), a_lo, a_hi);
                sum23 = lsx_q4_dot(sum23, __lsx_vsrai_b(__lsx_vslli_b(b23, 4), 4), __lsx_vsrai_b(b23, 4), a_lo, a_hi);
                sum45 = lsx_q4_dot(sum45, __lsx_vsrai_b(__lsx_vslli_b(b45, 4), 4), __lsx_vsrai_b(b45, 4), a_lo, a_hi);
                sum67 = lsx_q4_dot(sum67, __lsx_vsrai_b(__lsx_vslli_b(b67, 4), 4), __lsx_vsrai_b(b67, 4), a_lo, a_hi);
            }
            const __m128  a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a_ptr[l].d, 0));
            const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
            const __m128  b_d_lo = __lsx_vfcvtl_s_h(b_d);
            const __m128  b_d_hi = __lsx_vfcvth_s_h(b_d);
            const __m128  dot_lo = __lsx_vffint_s_w(lsx_q4_sum(sum01, sum23));
            const __m128  dot_hi = __lsx_vffint_s_w(lsx_q4_sum(sum45, sum67));
            sumf_lo              = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo);
            sumf_hi              = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi);
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_q4_0_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_q4_0_8x8_q8_0(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_0 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int nb = n / QK4_0;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + x * nb;
            __m256               sumf[4];
            for (int m = 0; m < 4; m++) {
                sumf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m256i sum0_0 = __lasx_xvldi(0);
                __m256i sum0_1 = __lasx_xvldi(0);
                __m256i sum0_2 = __lasx_xvldi(0);
                __m256i sum0_3 = __lasx_xvldi(0);
                __m256i sum1_0 = __lasx_xvldi(0);
                __m256i sum1_1 = __lasx_xvldi(0);
                __m256i sum1_2 = __lasx_xvldi(0);
                __m256i sum1_3 = __lasx_xvldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                    const __m256i b_lo = __lasx_xvsrai_b(__lasx_xvslli_b(b, 4), 4);
                    const __m256i b_hi = __lasx_xvsrai_b(b, 4);
                    sum0_0 = lasx_q4_0_dot(sum0_0, b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi));
                    sum0_1 =
                        lasx_q4_0_dot(sum0_1, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55));
                    sum0_2 =
                        lasx_q4_0_dot(sum0_2, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa));
                    sum0_3 =
                        lasx_q4_0_dot(sum0_3, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff));
                }
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                    const __m256i b_lo = __lasx_xvsrai_b(__lasx_xvslli_b(b, 4), 4);
                    const __m256i b_hi = __lasx_xvsrai_b(b, 4);
                    sum1_0 = lasx_q4_0_dot(sum1_0, b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi));
                    sum1_1 =
                        lasx_q4_0_dot(sum1_1, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55));
                    sum1_2 =
                        lasx_q4_0_dot(sum1_2, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa));
                    sum1_3 =
                        lasx_q4_0_dot(sum1_3, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff));
                }
                const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 0, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_0_sum(sum0_0, sum1_0));
                    sumf[0]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[0]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 1, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_0_sum(sum0_1, sum1_1));
                    sumf[1]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[1]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 2, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_0_sum(sum0_2, sum1_2));
                    sumf[2]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[2]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 3, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_0_sum(sum0_3, sum1_3));
                    sumf[3]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst(sumf[m], s + (y * 4 + m) * bs + x * 8, 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_0 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int nb = n / QK4_0;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + x * nb;
            __m128               sumf_lo[4];
            __m128               sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m128i s01[4], s23[4], s45[4], s67[4];
                for (int m = 0; m < 4; m++) {
                    s01[m] = __lsx_vldi(0);
                    s23[m] = __lsx_vldi(0);
                    s45[m] = __lsx_vldi(0);
                    s67[m] = __lsx_vldi(0);
                }
                for (int k = 0; k < 2; k++) {
                    const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + k * 32, 0);
                    const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + k * 32, 16);
                    const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + k * 32, 64);
                    const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + k * 32, 80);

                    const __m128i av_lo[4] = {
                        __lsx_vreplvei_d(a_lo01, 0),
                        __lsx_vreplvei_d(a_lo01, 1),
                        __lsx_vreplvei_d(a_lo23, 0),
                        __lsx_vreplvei_d(a_lo23, 1),
                    };
                    const __m128i av_hi[4] = {
                        __lsx_vreplvei_d(a_hi01, 0),
                        __lsx_vreplvei_d(a_hi01, 1),
                        __lsx_vreplvei_d(a_hi23, 0),
                        __lsx_vreplvei_d(a_hi23, 1),
                    };

                    const __m128i b01    = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                    const __m128i b01_lo = __lsx_vsrai_b(__lsx_vslli_b(b01, 4), 4);
                    const __m128i b01_hi = __lsx_vsrai_b(b01, 4);
                    const __m128i b23    = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                    const __m128i b23_lo = __lsx_vsrai_b(__lsx_vslli_b(b23, 4), 4);
                    const __m128i b23_hi = __lsx_vsrai_b(b23, 4);
                    const __m128i b45    = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                    const __m128i b45_lo = __lsx_vsrai_b(__lsx_vslli_b(b45, 4), 4);
                    const __m128i b45_hi = __lsx_vsrai_b(b45, 4);
                    const __m128i b67    = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                    const __m128i b67_lo = __lsx_vsrai_b(__lsx_vslli_b(b67, 4), 4);
                    const __m128i b67_hi = __lsx_vsrai_b(b67, 4);

                    for (int m = 0; m < 4; m++) {
                        s01[m] = lsx_q4_dot(s01[m], b01_lo, b01_hi, av_lo[m], av_hi[m]);
                        s23[m] = lsx_q4_dot(s23[m], b23_lo, b23_hi, av_lo[m], av_hi[m]);
                        s45[m] = lsx_q4_dot(s45[m], b45_lo, b45_hi, av_lo[m], av_hi[m]);
                        s67[m] = lsx_q4_dot(s67[m], b67_lo, b67_hi, av_lo[m], av_hi[m]);
                    }
                }
                const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
                const __m128  b_d_lo = __lsx_vfcvtl_s_h(b_d);
                const __m128  b_d_hi = __lsx_vfcvth_s_h(b_d);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a_ptr[l].d + m, 0));
                    const __m128 dot_lo = __lsx_vffint_s_w(lsx_q4_sum(s01[m], s23[m]));
                    const __m128 dot_hi = __lsx_vffint_s_w(lsx_q4_sum(s45[m], s67[m]));
                    sumf_lo[m]          = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                    sumf_hi[m]          = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_q4_0_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

#if defined(__loongarch_asx)
static inline __m256i lasx_iq4_nl_values() {
    return __lasx_xvilvl_d(__lasx_xvldrepl_d(kvalues_iq4nl, 8), __lasx_xvldrepl_d(kvalues_iq4nl, 0));
}

static inline __m256i lasx_iq4_nl_dot(__m256i b_lo, __m256i b_hi, __m256i a_lo, __m256i a_hi) {
    __m256i lo = __lasx_xvmulwev_h_b(b_lo, a_lo);
    __m256i hi = __lasx_xvmulwev_h_b(b_hi, a_hi);
    lo         = __lasx_xvmaddwod_h_b(lo, b_lo, a_lo);
    hi         = __lasx_xvmaddwod_h_b(hi, b_hi, a_hi);
    // Two products fit in int16; widen before accumulating more products.
    return __lasx_xvadd_w(__lasx_xvhaddw_w_h(lo, lo), __lasx_xvhaddw_w_h(hi, hi));
}

static inline __m256i lasx_iq4_nl_sum(__m256i cols_0_3, __m256i cols_4_7) {
    return __lasx_xvpermi_d(
        __lasx_xvadd_w(__lasx_xvpickev_w(cols_4_7, cols_0_3), __lasx_xvpickod_w(cols_4_7, cols_0_3)), 0xd8);
}
#elif defined(__loongarch_sx)
static inline __m128i lsx_iq4_nl_dot(__m128i b_lo, __m128i b_hi, __m128i a_lo, __m128i a_hi) {
    __m128i lo = __lsx_vmulwev_h_b(b_lo, a_lo);
    __m128i hi = __lsx_vmulwev_h_b(b_hi, a_hi);
    lo         = __lsx_vmaddwod_h_b(lo, b_lo, a_lo);
    hi         = __lsx_vmaddwod_h_b(hi, b_hi, a_hi);
    return __lsx_vadd_w(__lsx_vhaddw_w_h(lo, lo), __lsx_vhaddw_w_h(hi, hi));
}

static inline __m128i lsx_iq4_nl_sum(__m128i cols_0_1, __m128i cols_2_3) {
    return __lsx_vadd_w(__lsx_vpickev_w(cols_2_3, cols_0_1), __lsx_vpickod_w(cols_2_3, cols_0_1));
}
#endif

void ggml_gemv_iq4_nl_8x8_q8_0(int                        n,
                               float * GGML_RESTRICT      s,
                               size_t                     bs,
                               const void * GGML_RESTRICT vx,
                               const void * GGML_RESTRICT vy,
                               int                        nr,
                               int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_NL == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb     = n / QK4_NL;
    const __m256i      values = lasx_iq4_nl_values();
    const block_q8_0 * a_ptr  = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + x * nb;
        __m256                 sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            __m256i sum0 = __lasx_xvldi(0);
            __m256i sum1 = __lasx_xvldi(0);
            for (int k = 0; k < 2; k++) {
                const __m256i a_lo  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m256i a_hi  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m256i b0    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                const __m256i b1    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                const __m256i b0_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b0, 0x0f));
                const __m256i b0_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b0, 4));
                const __m256i b1_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b1, 0x0f));
                const __m256i b1_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b1, 4));
                sum0                = __lasx_xvadd_w(sum0, lasx_iq4_nl_dot(b0_lo, b0_hi, a_lo, a_hi));
                sum1                = __lasx_xvadd_w(sum1, lasx_iq4_nl_dot(b1_lo, b1_hi, a_lo, a_hi));
            }
            const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a_ptr[l].d, 0));
            const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
            const __m256 dot = __lasx_xvffint_s_w(lasx_iq4_nl_sum(sum0, sum1));
            sumf             = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_NL == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb     = n / QK4_NL;
    const __m128i      values = __lsx_vld((const __m128i *) kvalues_iq4nl, 0);
    const __m128i      m_0f   = __lsx_vreplgr2vr_b(0x0f);
    const block_q8_0 * a_ptr  = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_iq4_nlx8 * b_ptr   = (const block_iq4_nlx8 *) vx + x * nb;
        __m128                 sumf_lo = (__m128) __lsx_vldi(0);
        __m128                 sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            __m128i sum01 = __lsx_vldi(0);
            __m128i sum23 = __lsx_vldi(0);
            __m128i sum45 = __lsx_vldi(0);
            __m128i sum67 = __lsx_vldi(0);
            for (int k = 0; k < 2; k++) {
                const __m128i a_lo  = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m128i a_hi  = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m128i b01   = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                const __m128i b23   = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                const __m128i b45   = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                const __m128i b67   = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                sum01               = __lsx_vadd_w(sum01, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b01, m_0f)),
                                                                           __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4)), a_lo, a_hi));
                sum23               = __lsx_vadd_w(sum23, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b23, m_0f)),
                                                                           __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4)), a_lo, a_hi));
                sum45               = __lsx_vadd_w(sum45, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b45, m_0f)),
                                                                           __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4)), a_lo, a_hi));
                sum67               = __lsx_vadd_w(sum67, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b67, m_0f)),
                                                                           __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4)), a_lo, a_hi));
            }
            const __m128  a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a_ptr[l].d, 0));
            const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
            const __m128  dot_lo = __lsx_vffint_s_w(lsx_iq4_nl_sum(sum01, sum23));
            const __m128  dot_hi = __lsx_vffint_s_w(lsx_iq4_nl_sum(sum45, sum67));
            sumf_lo              = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, __lsx_vfcvtl_s_h(b_d)), sumf_lo);
            sumf_hi              = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, __lsx_vfcvth_s_h(b_d)), sumf_hi);
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_iq4_nl_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_iq4_nl_8x8_q8_0(int                        n,
                               float * GGML_RESTRICT      s,
                               size_t                     bs,
                               const void * GGML_RESTRICT vx,
                               const void * GGML_RESTRICT vy,
                               int                        nr,
                               int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_NL == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int     nb     = n / QK4_NL;
    const __m256i values = lasx_iq4_nl_values();
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + x * nb;
            __m256                 sumf[4];
            for (int m = 0; m < 4; m++) {
                sumf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m256i sum0_0 = __lasx_xvldi(0);
                __m256i sum0_1 = __lasx_xvldi(0);
                __m256i sum0_2 = __lasx_xvldi(0);
                __m256i sum0_3 = __lasx_xvldi(0);
                __m256i sum1_0 = __lasx_xvldi(0);
                __m256i sum1_1 = __lasx_xvldi(0);
                __m256i sum1_2 = __lasx_xvldi(0);
                __m256i sum1_3 = __lasx_xvldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                    const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                    const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                    sum0_0             = __lasx_xvadd_w(
                        sum0_0, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                    sum0_1 = __lasx_xvadd_w(sum0_1, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55),
                                                                    __lasx_xvpermi_d(a_hi, 0x55)));
                    sum0_2 = __lasx_xvadd_w(sum0_2, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa),
                                                                    __lasx_xvpermi_d(a_hi, 0xaa)));
                    sum0_3 = __lasx_xvadd_w(sum0_3, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff),
                                                                    __lasx_xvpermi_d(a_hi, 0xff)));
                }
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                    const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                    const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                    sum1_0             = __lasx_xvadd_w(
                        sum1_0, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                    sum1_1 = __lasx_xvadd_w(sum1_1, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55),
                                                                    __lasx_xvpermi_d(a_hi, 0x55)));
                    sum1_2 = __lasx_xvadd_w(sum1_2, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa),
                                                                    __lasx_xvpermi_d(a_hi, 0xaa)));
                    sum1_3 = __lasx_xvadd_w(sum1_3, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff),
                                                                    __lasx_xvpermi_d(a_hi, 0xff)));
                }
                const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 0, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_iq4_nl_sum(sum0_0, sum1_0));
                    sumf[0]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[0]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 1, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_iq4_nl_sum(sum0_1, sum1_1));
                    sumf[1]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[1]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 2, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_iq4_nl_sum(sum0_2, sum1_2));
                    sumf[2]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[2]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 3, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_iq4_nl_sum(sum0_3, sum1_3));
                    sumf[3]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst(sumf[m], s + (y * 4 + m) * bs + x * 8, 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_NL == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int     nb     = n / QK4_NL;
    const __m128i values = __lsx_vld((const __m128i *) kvalues_iq4nl, 0);
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + x * nb;
            __m128                 sumf_lo[4], sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m128i s01[4], s23[4], s45[4], s67[4];
                for (int m = 0; m < 4; m++) {
                    s01[m] = __lsx_vldi(0);
                    s23[m] = __lsx_vldi(0);
                    s45[m] = __lsx_vldi(0);
                    s67[m] = __lsx_vldi(0);
                }
                for (int k = 0; k < 2; k++) {
                    const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + k * 32, 0);
                    const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + k * 32, 16);
                    const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + k * 32, 64);
                    const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + k * 32, 80);
                    const __m128i av_lo[4] = {
                        __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                        __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                    };
                    const __m128i av_hi[4] = {
                        __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                        __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                    };

                    const __m128i b01   = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                    const __m128i b01_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b01, 0x0f));
                    const __m128i b01_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4));
                    const __m128i b23   = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                    const __m128i b23_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b23, 0x0f));
                    const __m128i b23_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4));
                    const __m128i b45   = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                    const __m128i b45_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b45, 0x0f));
                    const __m128i b45_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4));
                    const __m128i b67   = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                    const __m128i b67_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b67, 0x0f));
                    const __m128i b67_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4));

                    for (int m = 0; m < 4; m++) {
                        s01[m] = __lsx_vadd_w(s01[m], lsx_iq4_nl_dot(b01_l, b01_h, av_lo[m], av_hi[m]));
                        s23[m] = __lsx_vadd_w(s23[m], lsx_iq4_nl_dot(b23_l, b23_h, av_lo[m], av_hi[m]));
                        s45[m] = __lsx_vadd_w(s45[m], lsx_iq4_nl_dot(b45_l, b45_h, av_lo[m], av_hi[m]));
                        s67[m] = __lsx_vadd_w(s67[m], lsx_iq4_nl_dot(b67_l, b67_h, av_lo[m], av_hi[m]));
                    }
                }
                const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
                const __m128  b_d_lo = __lsx_vfcvtl_s_h(b_d);
                const __m128  b_d_hi = __lsx_vfcvth_s_h(b_d);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a_ptr[l].d + m, 0));
                    const __m128 dot_lo = __lsx_vffint_s_w(lsx_iq4_nl_sum(s01[m], s23[m]));
                    const __m128 dot_hi = __lsx_vffint_s_w(lsx_iq4_nl_sum(s45[m], s67[m]));
                    sumf_lo[m]          = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                    sumf_hi[m]          = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_iq4_nl_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

#if defined(__loongarch_asx)
static inline __m256i lasx_q4_1_dot(__m256i b_lo, __m256i b_hi, __m256i a_lo, __m256i a_hi) {
    __m256i dot = __lasx_xvmulwev_h_b(b_lo, a_lo);
    dot         = __lasx_xvmaddwod_h_b(dot, b_lo, a_lo);
    dot         = __lasx_xvmaddwev_h_b(dot, b_hi, a_hi);
    return __lasx_xvmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m256i lasx_q4_1_sum(__m256i cols_0_3, __m256i cols_4_7) {
    // Eight products of a 4-bit value and a signed byte fit in int16.
    return lasx_iq4_nl_sum(__lasx_xvhaddw_w_h(cols_0_3, cols_0_3), __lasx_xvhaddw_w_h(cols_4_7, cols_4_7));
}
#endif

void ggml_gemv_q4_1_8x8_q8_1(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_1 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb    = n / QK4_1;
    const block_q8_1 * a_ptr = (const block_q8_1 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_q4_1x8 * b_ptr = (const block_q4_1x8 *) vx + x * nb;
        __m256               sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            __m256i sum0 = __lasx_xvldi(0);
            __m256i sum1 = __lasx_xvldi(0);
            for (int k = 0; k < 2; k++) {
                const __m256i a_lo  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m256i a_hi  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m256i b0    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                const __m256i b1    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                const __m256i b0_lo = __lasx_xvandi_b(b0, 0x0f);
                const __m256i b0_hi = __lasx_xvsrli_b(b0, 4);
                const __m256i b1_lo = __lasx_xvandi_b(b1, 0x0f);
                const __m256i b1_hi = __lasx_xvsrli_b(b1, 4);
                sum0                = __lasx_xvadd_h(sum0, lasx_q4_1_dot(b0_lo, b0_hi, a_lo, a_hi));
                sum1                = __lasx_xvadd_h(sum1, lasx_q4_1_dot(b1_lo, b1_hi, a_lo, a_hi));
            }
            const __m256 a_d =
                __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a_ptr[l].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d, 0));
            const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
            const __m256 a_s =
                __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a_ptr[l].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.s, 0));
            const __m256 b_m = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].m, 0), 0x10));
            const __m256 dot = __lasx_xvffint_s_w(lasx_q4_1_sum(sum0, sum1));
            sumf             = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
            sumf             = __lasx_xvfmadd_s(a_s, b_m, sumf);
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_1 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb    = n / QK4_1;
    const __m128i      m_0f  = __lsx_vreplgr2vr_b(0x0f);
    const block_q8_1 * a_ptr = (const block_q8_1 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_q4_1x8 * b_ptr   = (const block_q4_1x8 *) vx + x * nb;
        __m128               sumf_lo = (__m128) __lsx_vldi(0);
        __m128               sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            __m128i sum01 = __lsx_vldi(0);
            __m128i sum23 = __lsx_vldi(0);
            __m128i sum45 = __lsx_vldi(0);
            __m128i sum67 = __lsx_vldi(0);
            for (int k = 0; k < 2; k++) {
                const __m128i a_lo = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m128i a_hi = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m128i b01  = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                const __m128i b23  = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                const __m128i b45  = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                const __m128i b67  = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                sum01              = __lsx_vadd_h(sum01, lsx_q4_dot16(__lsx_vand_v(b01, m_0f), __lsx_vsrli_b(b01, 4), a_lo, a_hi));
                sum23              = __lsx_vadd_h(sum23, lsx_q4_dot16(__lsx_vand_v(b23, m_0f), __lsx_vsrli_b(b23, 4), a_lo, a_hi));
                sum45              = __lsx_vadd_h(sum45, lsx_q4_dot16(__lsx_vand_v(b45, m_0f), __lsx_vsrli_b(b45, 4), a_lo, a_hi));
                sum67              = __lsx_vadd_h(sum67, lsx_q4_dot16(__lsx_vand_v(b67, m_0f), __lsx_vsrli_b(b67, 4), a_lo, a_hi));
            }
            const __m128  a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a_ptr[l].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d, 0));
            const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
            const __m128  a_s    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a_ptr[l].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.s, 0));
            const __m128i b_m    = __lsx_vld(b_ptr[l].m, 0);
            const __m128  dot_lo = __lsx_vffint_s_w(lsx_q4_sum(sum01, sum23));
            const __m128  dot_hi = __lsx_vffint_s_w(lsx_q4_sum(sum45, sum67));
            sumf_lo              = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, __lsx_vfcvtl_s_h(b_d)), sumf_lo);
            sumf_hi              = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, __lsx_vfcvth_s_h(b_d)), sumf_hi);
            sumf_lo              = __lsx_vfmadd_s(a_s, __lsx_vfcvtl_s_h(b_m), sumf_lo);
            sumf_hi              = __lsx_vfmadd_s(a_s, __lsx_vfcvth_s_h(b_m), sumf_hi);
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_q4_1_8x8_q8_1_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_q4_1_8x8_q8_1(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK4_1 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int nb = n / QK4_1;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_1x4 * a_ptr = (const block_q8_1x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_1x8 * b_ptr = (const block_q4_1x8 *) vx + x * nb;
            __m256               sumf[4];
            for (int m = 0; m < 4; m++) {
                sumf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m256i sum0_0 = __lasx_xvldi(0);
                __m256i sum0_1 = __lasx_xvldi(0);
                __m256i sum0_2 = __lasx_xvldi(0);
                __m256i sum0_3 = __lasx_xvldi(0);
                __m256i sum1_0 = __lasx_xvldi(0);
                __m256i sum1_1 = __lasx_xvldi(0);
                __m256i sum1_2 = __lasx_xvldi(0);
                __m256i sum1_3 = __lasx_xvldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                    const __m256i b_lo = __lasx_xvandi_b(b, 0x0f);
                    const __m256i b_hi = __lasx_xvsrli_b(b, 4);
                    sum0_0             = __lasx_xvadd_h(
                        sum0_0, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                    sum0_1 = __lasx_xvadd_h(
                        sum0_1, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55)));
                    sum0_2 = __lasx_xvadd_h(
                        sum0_2, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa)));
                    sum0_3 = __lasx_xvadd_h(
                        sum0_3, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff)));
                }
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                    const __m256i b_lo = __lasx_xvandi_b(b, 0x0f);
                    const __m256i b_hi = __lasx_xvsrli_b(b, 4);
                    sum1_0             = __lasx_xvadd_h(
                        sum1_0, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                    sum1_1 = __lasx_xvadd_h(
                        sum1_1, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55)));
                    sum1_2 = __lasx_xvadd_h(
                        sum1_2, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa)));
                    sum1_3 = __lasx_xvadd_h(
                        sum1_3, lasx_q4_1_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff)));
                }
                const __m256 b_m = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].m, 0), 0x10));
                const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 0, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_1_sum(sum0_0, sum1_0));
                    sumf[0]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[0]);
                    const __m256 a_s = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].s + 0, 0));
                    sumf[0]          = __lasx_xvfmadd_s(a_s, b_m, sumf[0]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 1, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_1_sum(sum0_1, sum1_1));
                    sumf[1]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[1]);
                    const __m256 a_s = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].s + 1, 0));
                    sumf[1]          = __lasx_xvfmadd_s(a_s, b_m, sumf[1]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 2, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_1_sum(sum0_2, sum1_2));
                    sumf[2]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[2]);
                    const __m256 a_s = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].s + 2, 0));
                    sumf[2]          = __lasx_xvfmadd_s(a_s, b_m, sumf[2]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 3, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_q4_1_sum(sum0_3, sum1_3));
                    sumf[3]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[3]);
                    const __m256 a_s = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].s + 3, 0));
                    sumf[3]          = __lasx_xvfmadd_s(a_s, b_m, sumf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst(sumf[m], s + (y * 4 + m) * bs + x * 8, 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    assert(n % QK4_1 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int nb = n / QK4_1;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_1x4 * a_ptr = (const block_q8_1x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_1x8 * b_ptr = (const block_q4_1x8 *) vx + x * nb;
            __m128               sumf_lo[4], sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m128i s01[4], s23[4], s45[4], s67[4];
                for (int m = 0; m < 4; m++) {
                    s01[m] = __lsx_vldi(0);
                    s23[m] = __lsx_vldi(0);
                    s45[m] = __lsx_vldi(0);
                    s67[m] = __lsx_vldi(0);
                }
                for (int k = 0; k < 2; k++) {
                    const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + k * 32, 0);
                    const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + k * 32, 16);
                    const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + k * 32, 64);
                    const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + k * 32, 80);
                    const __m128i av_lo[4] = {
                        __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                        __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                    };
                    const __m128i av_hi[4] = {
                        __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                        __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                    };

                    const __m128i b01 = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                    const __m128i b23 = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                    const __m128i b45 = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                    const __m128i b67 = __lsx_vld(b_ptr[l].qs + k * 64, 48);

                    const __m128i b01_l = __lsx_vandi_b(b01, 0x0f), b01_h = __lsx_vsrli_b(b01, 4);
                    const __m128i b23_l = __lsx_vandi_b(b23, 0x0f), b23_h = __lsx_vsrli_b(b23, 4);
                    const __m128i b45_l = __lsx_vandi_b(b45, 0x0f), b45_h = __lsx_vsrli_b(b45, 4);
                    const __m128i b67_l = __lsx_vandi_b(b67, 0x0f), b67_h = __lsx_vsrli_b(b67, 4);

                    for (int m = 0; m < 4; m++) {
                        s01[m] = __lsx_vadd_h(s01[m], lsx_q4_dot16(b01_l, b01_h, av_lo[m], av_hi[m]));
                        s23[m] = __lsx_vadd_h(s23[m], lsx_q4_dot16(b23_l, b23_h, av_lo[m], av_hi[m]));
                        s45[m] = __lsx_vadd_h(s45[m], lsx_q4_dot16(b45_l, b45_h, av_lo[m], av_hi[m]));
                        s67[m] = __lsx_vadd_h(s67[m], lsx_q4_dot16(b67_l, b67_h, av_lo[m], av_hi[m]));
                    }
                }
                const __m128i b_m    = __lsx_vld(b_ptr[l].m, 0);
                const __m128  b_m_lo = __lsx_vfcvtl_s_h(b_m);
                const __m128  b_m_hi = __lsx_vfcvth_s_h(b_m);
                const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
                const __m128  b_d_lo = __lsx_vfcvtl_s_h(b_d);
                const __m128  b_d_hi = __lsx_vfcvth_s_h(b_d);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a_ptr[l].d + m, 0));
                    const __m128 a_s    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a_ptr[l].s + m, 0));
                    const __m128 dot_lo = __lsx_vffint_s_w(lsx_q4_sum(s01[m], s23[m]));
                    const __m128 dot_hi = __lsx_vffint_s_w(lsx_q4_sum(s45[m], s67[m]));
                    sumf_lo[m]          = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                    sumf_hi[m]          = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                    sumf_lo[m]          = __lsx_vfmadd_s(a_s, b_m_lo, sumf_lo[m]);
                    sumf_hi[m]          = __lsx_vfmadd_s(a_s, b_m_hi, sumf_hi[m]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_q4_1_8x8_q8_1_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

#if defined(__loongarch_asx)
static inline __m256i lasx_fp4_values() {
    return __lasx_xvilvl_d(__lasx_xvldrepl_d(kvalues_mxfp4, 8), __lasx_xvldrepl_d(kvalues_mxfp4, 0));
}

// Eight consecutive scale bytes become one scale per output column.
static inline __m256i lasx_fp4_scale_bytes(const uint8_t * scales) {
    const __m256i h = __lasx_xvsllwil_hu_bu(__lasx_xvldrepl_d(scales, 0), 0);
    return __lasx_xvsllwil_wu_hu(__lasx_xvpermi_d(h, 0xd8), 0);
}

static inline __m256 lasx_mxfp4_scales(const uint8_t * scales) {
    const __m256i e         = lasx_fp4_scale_bytes(scales);
    const __m256i normal    = __lasx_xvslli_w(__lasx_xvsub_w(e, __lasx_xvreplgr2vr_w(1)), 23);
    const __m256i subnormal = __lasx_xvsll_w(__lasx_xvreplgr2vr_w(0x00200000), e);
    return (__m256) __lasx_xvbitsel_v(normal, subnormal, __lasx_xvslti_w(e, 2));
}

static inline __m256 lasx_nvfp4_scales(const uint8_t * scales) {
    const __m256i e             = lasx_fp4_scale_bytes(scales);
    const __m256i exponent_bits = __lasx_xvandi_b(e, 0x78);
    const __m256i mantissa      = __lasx_xvandi_b(e, 7);
    // The FP32 bias adjustment 127 - 7 - 1 includes the doubled E2M1 table factor.
    const __m256i normal =
        __lasx_xvadd_w(__lasx_xvslli_w(__lasx_xvandi_b(e, 0x7f), 20), __lasx_xvreplgr2vr_w(0x3b800000));
    const __m256  subnormal = __lasx_xvfmul_s(__lasx_xvffint_s_w(mantissa), (__m256) __lasx_xvreplgr2vr_w(0x3a800000));
    const __m256i bits      = __lasx_xvbitsel_v(normal, (__m256i) subnormal, __lasx_xvseqi_w(exponent_bits, 0));
    const __m256i invalid   = __lasx_xvseq_w(e, __lasx_xvreplgr2vr_w(0x7f));
    return (__m256) __lasx_xvandn_v(invalid, bits);
}

static inline __m256i lasx_fp4_dot(__m256i dot, __m256i b_lo, __m256i b_hi, __m256i a_lo, __m256i a_hi) {
    dot = __lasx_xvmaddwev_h_b(dot, b_lo, a_lo);
    dot = __lasx_xvmaddwod_h_b(dot, b_lo, a_lo);
    dot = __lasx_xvmaddwev_h_b(dot, b_hi, a_hi);
    return __lasx_xvmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m256i lasx_fp4_dot16(__m256i b_lo, __m256i b_hi, __m256i a_lo, __m256i a_hi) {
    __m256i dot = __lasx_xvmulwev_h_b(b_lo, a_lo);
    dot         = __lasx_xvmaddwod_h_b(dot, b_lo, a_lo);
    dot         = __lasx_xvmaddwev_h_b(dot, b_hi, a_hi);
    return __lasx_xvmaddwod_h_b(dot, b_hi, a_hi);
}

static inline __m256i lasx_fp4_sum(__m256i cols_0_3, __m256i cols_4_7) {
    // At most eight products per halfword: 8 * 12 * 128 = 12288.
    cols_0_3 = __lasx_xvhaddw_w_h(cols_0_3, cols_0_3);
    cols_4_7 = __lasx_xvhaddw_w_h(cols_4_7, cols_4_7);
    return __lasx_xvpermi_d(
        __lasx_xvadd_w(__lasx_xvpickev_w(cols_4_7, cols_0_3), __lasx_xvpickod_w(cols_4_7, cols_0_3)), 0xd8);
}
#elif defined(__loongarch_sx)
static inline void lsx_fp4_scale_bytes(const uint8_t * scales, __m128i & lo, __m128i & hi) {
    const __m128i h = __lsx_vsllwil_hu_bu(__lsx_vldrepl_d(scales, 0), 0);
    lo              = __lsx_vsllwil_wu_hu(h, 0);
    hi              = __lsx_vexth_wu_hu(h);
}

static inline __m128 lsx_mxfp4_scales_4(const __m128i e) {
    const __m128i normal    = __lsx_vslli_w(__lsx_vsub_w(e, __lsx_vreplgr2vr_w(1)), 23);
    const __m128i subnormal = __lsx_vsll_w(__lsx_vreplgr2vr_w(0x00200000), e);
    return (__m128) __lsx_vbitsel_v(normal, subnormal, __lsx_vslti_w(e, 2));
}

static inline void lsx_mxfp4_scales(const uint8_t * scales, __m128 & lo, __m128 & hi) {
    __m128i e_lo, e_hi;
    lsx_fp4_scale_bytes(scales, e_lo, e_hi);
    lo = lsx_mxfp4_scales_4(e_lo);
    hi = lsx_mxfp4_scales_4(e_hi);
}

static inline __m128 lsx_nvfp4_scales_4(const __m128i e) {
    const __m128i exponent_bits = __lsx_vandi_b(e, 0x78);
    const __m128i mantissa      = __lsx_vandi_b(e, 7);
    const __m128i normal =
        __lsx_vadd_w(__lsx_vslli_w(__lsx_vandi_b(e, 0x7f), 20), __lsx_vreplgr2vr_w(0x3b800000));
    const __m128  subnormal = __lsx_vfmul_s(__lsx_vffint_s_w(mantissa), (__m128) __lsx_vreplgr2vr_w(0x3a800000));
    const __m128i bits      = __lsx_vbitsel_v(normal, (__m128i) subnormal, __lsx_vseqi_w(exponent_bits, 0));
    const __m128i invalid   = __lsx_vseq_w(e, __lsx_vreplgr2vr_w(0x7f));
    return (__m128) __lsx_vandn_v(invalid, bits);
}

static inline void lsx_nvfp4_scales(const uint8_t * scales, __m128 & lo, __m128 & hi) {
    __m128i e_lo, e_hi;
    lsx_fp4_scale_bytes(scales, e_lo, e_hi);
    lo = lsx_nvfp4_scales_4(e_lo);
    hi = lsx_nvfp4_scales_4(e_hi);
}
#endif

void ggml_gemv_mxfp4_8x8_q8_0(int                        n,
                              float * GGML_RESTRICT      s,
                              size_t                     bs,
                              const void * GGML_RESTRICT vx,
                              const void * GGML_RESTRICT vy,
                              int                        nr,
                              int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_MXFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const __m256i      values = lasx_fp4_values();
    const int          nb     = n / QK_MXFP4;
    const block_q8_0 * a_ptr  = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + x * nb;
        __m256                sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            __m256i sum0 = __lasx_xvldi(0);
            __m256i sum1 = __lasx_xvldi(0);
            for (int k = 0; k < 2; k++) {
                const __m256i a_lo  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m256i a_hi  = __lasx_xvldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m256i b0    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                const __m256i b1    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                const __m256i b0_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b0, 0x0f));
                const __m256i b0_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b0, 4));
                const __m256i b1_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b1, 0x0f));
                const __m256i b1_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b1, 4));
                sum0                = lasx_fp4_dot(sum0, b0_lo, b0_hi, a_lo, a_hi);
                sum1                = lasx_fp4_dot(sum1, b1_lo, b1_hi, a_lo, a_hi);
            }
            const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a_ptr[l].d, 0));
            const __m256 b_d = lasx_mxfp4_scales(b_ptr[l].e);
            const __m256 dot = __lasx_xvffint_s_w(lasx_fp4_sum(sum0, sum1));
            sumf             = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK_MXFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const __m128i      values = __lsx_vld((const __m128i *) kvalues_mxfp4, 0);
    const __m128i      m_0f   = __lsx_vreplgr2vr_b(0x0f);
    const int          nb     = n / QK_MXFP4;
    const block_q8_0 * a_ptr  = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_mxfp4x8 * b_ptr   = (const block_mxfp4x8 *) vx + x * nb;
        __m128                sumf_lo = (__m128) __lsx_vldi(0);
        __m128                sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            __m128i sum01 = __lsx_vldi(0);
            __m128i sum23 = __lsx_vldi(0);
            __m128i sum45 = __lsx_vldi(0);
            __m128i sum67 = __lsx_vldi(0);
            for (int k = 0; k < 2; k++) {
                const __m128i a_lo  = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 0);
                const __m128i a_hi  = __lsx_vldrepl_d(a_ptr[l].qs + k * 8, 16);
                const __m128i b01   = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                const __m128i b23   = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                const __m128i b45   = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                const __m128i b67   = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                sum01               = lsx_q4_dot(sum01, __lsx_vshuf_b(values, values, __lsx_vand_v(b01, m_0f)),
                                                 __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4)), a_lo, a_hi);
                sum23               = lsx_q4_dot(sum23, __lsx_vshuf_b(values, values, __lsx_vand_v(b23, m_0f)),
                                                 __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4)), a_lo, a_hi);
                sum45               = lsx_q4_dot(sum45, __lsx_vshuf_b(values, values, __lsx_vand_v(b45, m_0f)),
                                                 __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4)), a_lo, a_hi);
                sum67               = lsx_q4_dot(sum67, __lsx_vshuf_b(values, values, __lsx_vand_v(b67, m_0f)),
                                                 __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4)), a_lo, a_hi);
            }
            const __m128 a_d = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a_ptr[l].d, 0));
            __m128       b_d_lo, b_d_hi;
            lsx_mxfp4_scales(b_ptr[l].e, b_d_lo, b_d_hi);
            const __m128 dot_lo = __lsx_vffint_s_w(lsx_q4_sum(sum01, sum23));
            const __m128 dot_hi = __lsx_vffint_s_w(lsx_q4_sum(sum45, sum67));
            sumf_lo             = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo);
            sumf_hi             = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi);
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_mxfp4_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_mxfp4_8x8_q8_0(int                        n,
                              float * GGML_RESTRICT      s,
                              size_t                     bs,
                              const void * GGML_RESTRICT vx,
                              const void * GGML_RESTRICT vy,
                              int                        nr,
                              int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_MXFP4 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const __m256i values = lasx_fp4_values();
    const int     nb     = n / QK_MXFP4;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + x * nb;
            __m256                sumf[4];
            for (int m = 0; m < 4; m++) {
                sumf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m256i sum0_0 = __lasx_xvldi(0);
                __m256i sum0_1 = __lasx_xvldi(0);
                __m256i sum0_2 = __lasx_xvldi(0);
                __m256i sum0_3 = __lasx_xvldi(0);
                __m256i sum1_0 = __lasx_xvldi(0);
                __m256i sum1_1 = __lasx_xvldi(0);
                __m256i sum1_2 = __lasx_xvldi(0);
                __m256i sum1_3 = __lasx_xvldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 0);
                    const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                    const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                    sum0_0 = lasx_fp4_dot(sum0_0, b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi));
                    sum0_1 =
                        lasx_fp4_dot(sum0_1, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55));
                    sum0_2 =
                        lasx_fp4_dot(sum0_2, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa));
                    sum0_3 =
                        lasx_fp4_dot(sum0_3, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff));
                }
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + k * 32, 0);
                    const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + k * 32, 64);
                    const __m256i b    = __lasx_xvld(b_ptr[l].qs + k * 64, 32);
                    const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                    const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                    sum1_0 = lasx_fp4_dot(sum1_0, b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi));
                    sum1_1 =
                        lasx_fp4_dot(sum1_1, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55), __lasx_xvpermi_d(a_hi, 0x55));
                    sum1_2 =
                        lasx_fp4_dot(sum1_2, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa), __lasx_xvpermi_d(a_hi, 0xaa));
                    sum1_3 =
                        lasx_fp4_dot(sum1_3, b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff), __lasx_xvpermi_d(a_hi, 0xff));
                }
                const __m256 b_d = lasx_mxfp4_scales(b_ptr[l].e);
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 0, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_fp4_sum(sum0_0, sum1_0));
                    sumf[0]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[0]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 1, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_fp4_sum(sum0_1, sum1_1));
                    sumf[1]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[1]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 2, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_fp4_sum(sum0_2, sum1_2));
                    sumf[2]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[2]);
                }
                {
                    const __m256 a_d = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a_ptr[l].d + 3, 0));
                    const __m256 dot = __lasx_xvffint_s_w(lasx_fp4_sum(sum0_3, sum1_3));
                    sumf[3]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst(sumf[m], s + (y * 4 + m) * bs + x * 8, 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    assert(n % QK_MXFP4 == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const __m128i values = __lsx_vld((const __m128i *) kvalues_mxfp4, 0);
    const int     nb     = n / QK_MXFP4;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + x * nb;
            __m128                sumf_lo[4], sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m128i s01[4], s23[4], s45[4], s67[4];
                for (int m = 0; m < 4; m++) {
                    s01[m] = __lsx_vldi(0);
                    s23[m] = __lsx_vldi(0);
                    s45[m] = __lsx_vldi(0);
                    s67[m] = __lsx_vldi(0);
                }
                for (int k = 0; k < 2; k++) {
                    const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + k * 32, 0);
                    const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + k * 32, 16);
                    const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + k * 32, 64);
                    const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + k * 32, 80);
                    const __m128i av_lo[4] = {
                        __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                        __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                    };
                    const __m128i av_hi[4] = {
                        __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                        __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                    };

                    const __m128i b01   = __lsx_vld(b_ptr[l].qs + k * 64, 0);
                    const __m128i b01_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b01, 0x0f));
                    const __m128i b01_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4));
                    const __m128i b23   = __lsx_vld(b_ptr[l].qs + k * 64, 16);
                    const __m128i b23_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b23, 0x0f));
                    const __m128i b23_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4));
                    const __m128i b45   = __lsx_vld(b_ptr[l].qs + k * 64, 32);
                    const __m128i b45_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b45, 0x0f));
                    const __m128i b45_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4));
                    const __m128i b67   = __lsx_vld(b_ptr[l].qs + k * 64, 48);
                    const __m128i b67_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b67, 0x0f));
                    const __m128i b67_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4));

                    for (int m = 0; m < 4; m++) {
                        s01[m] = lsx_q4_dot(s01[m], b01_l, b01_h, av_lo[m], av_hi[m]);
                        s23[m] = lsx_q4_dot(s23[m], b23_l, b23_h, av_lo[m], av_hi[m]);
                        s45[m] = lsx_q4_dot(s45[m], b45_l, b45_h, av_lo[m], av_hi[m]);
                        s67[m] = lsx_q4_dot(s67[m], b67_l, b67_h, av_lo[m], av_hi[m]);
                    }
                }
                __m128 b_d_lo, b_d_hi;
                lsx_mxfp4_scales(b_ptr[l].e, b_d_lo, b_d_hi);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d    = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a_ptr[l].d + m, 0));
                    const __m128 dot_lo = __lsx_vffint_s_w(lsx_q4_sum(s01[m], s23[m]));
                    const __m128 dot_hi = __lsx_vffint_s_w(lsx_q4_sum(s45[m], s67[m]));
                    sumf_lo[m]          = __lsx_vfmadd_s(dot_lo, __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                    sumf_hi[m]          = __lsx_vfmadd_s(dot_hi, __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_mxfp4_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemv_nvfp4_8x8_q8_0(int                        n,
                              float * GGML_RESTRICT      s,
                              size_t                     bs,
                              const void * GGML_RESTRICT vx,
                              const void * GGML_RESTRICT vy,
                              int                        nr,
                              int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_NVFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);
    const int     nb     = n / QK_NVFP4;
    const __m256i values = lasx_fp4_values();
    for (int x = 0; x < nc / 8; x++) {
        const block_nvfp4x8 * b_ptr = (const block_nvfp4x8 *) vx + x * nb;
        __m256                sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < QK_NVFP4 / QK_NVFP4_SUB; sb++) {
                const block_q8_0 & a     = ((const block_q8_0 *) vy)[l * 2 + sb / 2];
                const __m256i      a_lo  = __lasx_xvldrepl_d(a.qs + (sb % 2) * 16, 0);
                const __m256i      a_hi  = __lasx_xvldrepl_d(a.qs + (sb % 2) * 16, 8);
                const __m256i      b0    = __lasx_xvld(b_ptr[l].qs + sb * 64, 0);
                const __m256i      b1    = __lasx_xvld(b_ptr[l].qs + sb * 64, 32);
                const __m256i      b0_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b0, 0x0f));
                const __m256i      b0_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b0, 4));
                const __m256i      b1_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b1, 0x0f));
                const __m256i      b1_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b1, 4));
                const __m256i      sum0  = lasx_fp4_dot16(b0_lo, b0_hi, a_lo, a_hi);
                const __m256i      sum1  = lasx_fp4_dot16(b1_lo, b1_hi, a_lo, a_hi);
                const __m256       a_d   = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(&a.d, 0));
                const __m256       b_d   = lasx_nvfp4_scales(b_ptr[l].d[sb]);
                const __m256       dot   = __lasx_xvffint_s_w(lasx_fp4_sum(sum0, sum1));
                sumf                     = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
            }
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK_NVFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int     nb     = n / QK_NVFP4;
    const __m128i values = __lsx_vld((const __m128i *) kvalues_mxfp4, 0);
    const __m128i m_0f   = __lsx_vreplgr2vr_b(0x0f);
    for (int x = 0; x < nc / 8; x++) {
        const block_nvfp4x8 * b_ptr   = (const block_nvfp4x8 *) vx + x * nb;
        __m128                sumf_lo = (__m128) __lsx_vldi(0);
        __m128                sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < QK_NVFP4 / QK_NVFP4_SUB; sb++) {
                const block_q8_0 & a     = ((const block_q8_0 *) vy)[l * 2 + sb / 2];
                const __m128i      a_lo  = __lsx_vldrepl_d(a.qs + (sb % 2) * 16, 0);
                const __m128i      a_hi  = __lsx_vldrepl_d(a.qs + (sb % 2) * 16, 8);
                const __m128i      b01   = __lsx_vld(b_ptr[l].qs + sb * 64, 0);
                const __m128i      b23   = __lsx_vld(b_ptr[l].qs + sb * 64, 16);
                const __m128i      b45   = __lsx_vld(b_ptr[l].qs + sb * 64, 32);
                const __m128i      b67   = __lsx_vld(b_ptr[l].qs + sb * 64, 48);
                const __m128i      sum01 = lsx_q4_dot16(__lsx_vshuf_b(values, values, __lsx_vand_v(b01, m_0f)),
                                                        __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4)), a_lo, a_hi);
                const __m128i      sum23 = lsx_q4_dot16(__lsx_vshuf_b(values, values, __lsx_vand_v(b23, m_0f)),
                                                        __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4)), a_lo, a_hi);
                const __m128i      sum45 = lsx_q4_dot16(__lsx_vshuf_b(values, values, __lsx_vand_v(b45, m_0f)),
                                                        __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4)), a_lo, a_hi);
                const __m128i      sum67 = lsx_q4_dot16(__lsx_vshuf_b(values, values, __lsx_vand_v(b67, m_0f)),
                                                        __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4)), a_lo, a_hi);
                const __m128       a_d   = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(&a.d, 0));
                __m128             b_d_lo, b_d_hi;
                lsx_nvfp4_scales(b_ptr[l].d[sb], b_d_lo, b_d_hi);
                sumf_lo = __lsx_vfmadd_s(__lsx_vffint_s_w(lsx_q4_sum(sum01, sum23)), __lsx_vfmul_s(a_d, b_d_lo), sumf_lo);
                sumf_hi = __lsx_vfmadd_s(__lsx_vffint_s_w(lsx_q4_sum(sum45, sum67)), __lsx_vfmul_s(a_d, b_d_hi), sumf_hi);
            }
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_nvfp4_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

#if defined(__loongarch_asx)
template <int ROW_GROUPS>
static void lasx_gemm_nvfp4(int                        n,
                            float * GGML_RESTRICT      s,
                            size_t                     bs,
                            const void * GGML_RESTRICT vx,
                            const void * GGML_RESTRICT vy,
                            int                        nr,
                            int                        nc) {
    static_assert(ROW_GROUPS >= 1 && ROW_GROUPS <= 3, "unsupported row group count");
    // Each activation block packs four rows; tiles reuse decoded weights across groups.
    constexpr int rows_per_group = 4;
    constexpr int rows_per_tile  = rows_per_group * ROW_GROUPS;

    const int     nb     = n / QK_NVFP4;
    const __m256i values = lasx_fp4_values();
    for (int y = 0; y < nr / rows_per_tile; y++) {
        for (int x = 0; x < nc / 8; x++) {
            const block_nvfp4x8 * b_ptr = (const block_nvfp4x8 *) vx + x * nb;
            __m256               sumf[rows_per_tile] = {};
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < QK_NVFP4 / QK_NVFP4_SUB; sb++) {
                    const __m256i b0    = __lasx_xvld(b_ptr[l].qs + sb * 64, 0);
                    const __m256i b1    = __lasx_xvld(b_ptr[l].qs + sb * 64, 32);
                    const __m256i b0_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b0, 0x0f));
                    const __m256i b0_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b0, 4));
                    const __m256i b1_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b1, 0x0f));
                    const __m256i b1_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b1, 4));
                    const __m256  b_d   = lasx_nvfp4_scales(b_ptr[l].d[sb]);
#    pragma GCC unroll 4
                    for (int g = 0; g < ROW_GROUPS; g++) {
                        __m256 * group_sum = sumf + g * rows_per_group;
                        const block_q8_0x4 & a =
                            ((const block_q8_0x4 *) vy)[(y * ROW_GROUPS + g) * nb * 2 + l * 2 + sb / 2];
                        const __m256i a_lo = __lasx_xvld(a.qs + (sb % 2) * 64, 0);
                        const __m256i a_hi = __lasx_xvld(a.qs + (sb % 2) * 64, 32);
                        {
                            const __m256i av_lo = __lasx_xvreplve0_d(a_lo);
                            const __m256i av_hi = __lasx_xvreplve0_d(a_hi);
                            const __m256i dot0  = lasx_fp4_dot16(b0_lo, b0_hi, av_lo, av_hi);
                            const __m256i dot1  = lasx_fp4_dot16(b1_lo, b1_hi, av_lo, av_hi);
                            const __m256  a_d   = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a.d + 0, 0));
                            const __m256  dot   = __lasx_xvffint_s_w(lasx_fp4_sum(dot0, dot1));
                            group_sum[0]       = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), group_sum[0]);
                        }
                        {
                            const __m256i av_lo = __lasx_xvpermi_d(a_lo, 0x55);
                            const __m256i av_hi = __lasx_xvpermi_d(a_hi, 0x55);
                            const __m256i dot0  = lasx_fp4_dot16(b0_lo, b0_hi, av_lo, av_hi);
                            const __m256i dot1  = lasx_fp4_dot16(b1_lo, b1_hi, av_lo, av_hi);
                            const __m256  a_d   = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a.d + 1, 0));
                            const __m256  dot   = __lasx_xvffint_s_w(lasx_fp4_sum(dot0, dot1));
                            group_sum[1]       = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), group_sum[1]);
                        }
                        {
                            const __m256i av_lo = __lasx_xvpermi_d(a_lo, 0xaa);
                            const __m256i av_hi = __lasx_xvpermi_d(a_hi, 0xaa);
                            const __m256i dot0  = lasx_fp4_dot16(b0_lo, b0_hi, av_lo, av_hi);
                            const __m256i dot1  = lasx_fp4_dot16(b1_lo, b1_hi, av_lo, av_hi);
                            const __m256  a_d   = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a.d + 2, 0));
                            const __m256  dot   = __lasx_xvffint_s_w(lasx_fp4_sum(dot0, dot1));
                            group_sum[2]       = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), group_sum[2]);
                        }
                        {
                            const __m256i av_lo = __lasx_xvpermi_d(a_lo, 0xff);
                            const __m256i av_hi = __lasx_xvpermi_d(a_hi, 0xff);
                            const __m256i dot0  = lasx_fp4_dot16(b0_lo, b0_hi, av_lo, av_hi);
                            const __m256i dot1  = lasx_fp4_dot16(b1_lo, b1_hi, av_lo, av_hi);
                            const __m256  a_d   = __lasx_xvfcvtl_s_h(__lasx_xvldrepl_h(a.d + 3, 0));
                            const __m256  dot   = __lasx_xvffint_s_w(lasx_fp4_sum(dot0, dot1));
                            group_sum[3]       = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), group_sum[3]);
                        }
                    }
                }
            }
#    pragma GCC unroll 16
            for (int m = 0; m < rows_per_tile; m++) {
                __lasx_xvst(sumf[m], s + (y * rows_per_tile + m) * bs + x * 8, 0);
            }
        }
    }
}
#endif

void ggml_gemm_nvfp4_8x8_q8_0(int                        n,
                              float * GGML_RESTRICT      s,
                              size_t                     bs,
                              const void * GGML_RESTRICT vx,
                              const void * GGML_RESTRICT vy,
                              int                        nr,
                              int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_NVFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr % 4 == 0);

    const int blocks_per_row_group = n / QK8_0;
    const block_q8_0x4 * a = (const block_q8_0x4 *) vy;

    const int nr12 = nr / 12 * 12;
    if (nr12 > 0) {
        lasx_gemm_nvfp4<3>(n, s, bs, vx, a, nr12, nc);
        s += nr12 * bs;
        a += nr12 / 4 * blocks_per_row_group;
        nr -= nr12;
    }
    if (nr >= 8) {
        lasx_gemm_nvfp4<2>(n, s, bs, vx, a, 8, nc);
        s += 8 * bs;
        a += 2 * blocks_per_row_group;
        nr -= 8;
    }
    if (nr > 0) {
        lasx_gemm_nvfp4<1>(n, s, bs, vx, a, nr, nc);
    }
#elif defined(__loongarch_sx)
    assert(n % QK_NVFP4 == 0);
    assert(nc % 8 == 0);
    assert(nr % 4 == 0);

    const int     nb     = n / QK_NVFP4;
    const __m128i values = __lsx_vld((const __m128i *) kvalues_mxfp4, 0);
    const __m128i m_0f   = __lsx_vreplgr2vr_b(0x0f);
    for (int y = 0; y < nr / 4; y++) {
        for (int x = 0; x < nc / 8; x++) {
            const block_nvfp4x8 * b_ptr = (const block_nvfp4x8 *) vx + x * nb;
            __m128                sumf_lo[4], sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < QK_NVFP4 / QK_NVFP4_SUB; sb++) {
                    const __m128i b01   = __lsx_vld(b_ptr[l].qs + sb * 64, 0);
                    const __m128i b01_l = __lsx_vshuf_b(values, values, __lsx_vand_v(b01, m_0f));
                    const __m128i b01_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4));
                    const __m128i b23   = __lsx_vld(b_ptr[l].qs + sb * 64, 16);
                    const __m128i b23_l = __lsx_vshuf_b(values, values, __lsx_vand_v(b23, m_0f));
                    const __m128i b23_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4));
                    const __m128i b45   = __lsx_vld(b_ptr[l].qs + sb * 64, 32);
                    const __m128i b45_l = __lsx_vshuf_b(values, values, __lsx_vand_v(b45, m_0f));
                    const __m128i b45_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4));
                    const __m128i b67   = __lsx_vld(b_ptr[l].qs + sb * 64, 48);
                    const __m128i b67_l = __lsx_vshuf_b(values, values, __lsx_vand_v(b67, m_0f));
                    const __m128i b67_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4));

                    __m128 b_d_lo, b_d_hi;
                    lsx_nvfp4_scales(b_ptr[l].d[sb], b_d_lo, b_d_hi);

                    const block_q8_0x4 & a = ((const block_q8_0x4 *) vy)[y * nb * 2 + l * 2 + sb / 2];
                    const __m128i a_lo01 = __lsx_vld(a.qs + (sb % 2) * 64, 0);
                    const __m128i a_lo23 = __lsx_vld(a.qs + (sb % 2) * 64, 16);
                    const __m128i a_hi01 = __lsx_vld(a.qs + (sb % 2) * 64, 32);
                    const __m128i a_hi23 = __lsx_vld(a.qs + (sb % 2) * 64, 48);
                    const __m128i av_lo[4] = {
                        __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                        __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                    };
                    const __m128i av_hi[4] = {
                        __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                        __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                    };

                    for (int m = 0; m < 4; m++) {
                        const __m128i dot01 = lsx_q4_dot16(b01_l, b01_h, av_lo[m], av_hi[m]);
                        const __m128i dot23 = lsx_q4_dot16(b23_l, b23_h, av_lo[m], av_hi[m]);
                        const __m128i dot45 = lsx_q4_dot16(b45_l, b45_h, av_lo[m], av_hi[m]);
                        const __m128i dot67 = lsx_q4_dot16(b67_l, b67_h, av_lo[m], av_hi[m]);
                        const __m128  a_d   = __lsx_vfcvtl_s_h(__lsx_vldrepl_h(a.d + m, 0));
                        sumf_lo[m] = __lsx_vfmadd_s(__lsx_vffint_s_w(lsx_q4_sum(dot01, dot23)), __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                        sumf_hi[m] = __lsx_vfmadd_s(__lsx_vffint_s_w(lsx_q4_sum(dot45, dot67)), __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_nvfp4_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

#if defined(__loongarch_asx)
static inline __m256i lasx_iq4_xs_scales(const uint8_t * low, __m256i high, int ib) {
    __m256i lo       = __lasx_xvldrepl_d(low, 0);
    lo               = __lasx_xvsllwil_hu_bu(lo, 0);
    lo               = __lasx_xvsllwil_wu_hu(__lasx_xvpermi_d(lo, 0xd8), 0);
    lo               = __lasx_xvand_v(__lasx_xvsrl_w(lo, __lasx_xvreplgr2vr_w(4 * (ib % 2))), __lasx_xvreplgr2vr_w(15));
    const __m256i hi = __lasx_xvand_v(__lasx_xvsrl_w(high, __lasx_xvreplgr2vr_w(2 * ib)), __lasx_xvreplgr2vr_w(3));
    return __lasx_xvsub_w(__lasx_xvor_v(lo, __lasx_xvslli_w(hi, 4)), __lasx_xvreplgr2vr_w(32));
}
#elif defined(__loongarch_sx)
static inline void lsx_iq4_xs_scales(const uint8_t * low, const __m128i high_lo, const __m128i high_hi, int ib,
                                     __m128i & sc_lo, __m128i & sc_hi) {
    const __m128i l16   = __lsx_vsllwil_hu_bu(__lsx_vldrepl_d(low, 0), 0);
    const __m128i shr_l = __lsx_vreplgr2vr_w(4 * (ib % 2));
    const __m128i shr_h = __lsx_vreplgr2vr_w(2 * ib);
    const __m128i m15   = __lsx_vreplgr2vr_w(15);
    const __m128i m3    = __lsx_vreplgr2vr_w(3);
    const __m128i m32   = __lsx_vreplgr2vr_w(32);

    const __m128i lo0 = __lsx_vand_v(__lsx_vsrl_w(__lsx_vsllwil_wu_hu(l16, 0), shr_l), m15);
    const __m128i lo1 = __lsx_vand_v(__lsx_vsrl_w(__lsx_vexth_wu_hu(l16), shr_l), m15);
    const __m128i hi0 = __lsx_vand_v(__lsx_vsrl_w(high_lo, shr_h), m3);
    const __m128i hi1 = __lsx_vand_v(__lsx_vsrl_w(high_hi, shr_h), m3);
    sc_lo             = __lsx_vsub_w(__lsx_vor_v(lo0, __lsx_vslli_w(hi0, 4)), m32);
    sc_hi             = __lsx_vsub_w(__lsx_vor_v(lo1, __lsx_vslli_w(hi1, 4)), m32);
}
#endif

void ggml_gemv_iq4_xs_8x8_q8_K(int                        n,
                               float * GGML_RESTRICT      s,
                               size_t                     bs,
                               const void * GGML_RESTRICT vx,
                               const void * GGML_RESTRICT vy,
                               int                        nr,
                               int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_K == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb     = n / QK_K;
    const __m256i      values = lasx_iq4_nl_values();
    const block_q8_K * a_ptr  = (const block_q8_K *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_iq4_xsx8 * b_ptr = (const block_iq4_xsx8 *) vx + x * nb;
        __m256                 sumf  = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            __m256i       total0 = __lasx_xvldi(0);
            const __m256i high   = __lasx_xvsllwil_wu_hu(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].scales_h, 0), 0x10), 0);
            for (int ib = 0; ib < QK_K / 32; ib++) {
                __m256i sum0 = __lasx_xvldi(0);
                __m256i sum1 = __lasx_xvldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m256i a_lo  = __lasx_xvldrepl_d(a_ptr[l].qs + ib * 32 + k * 8, 0);
                    const __m256i a_hi  = __lasx_xvldrepl_d(a_ptr[l].qs + ib * 32 + k * 8, 16);
                    const __m256i b0    = __lasx_xvld(b_ptr[l].qs + ib * 128 + k * 64, 0);
                    const __m256i b1    = __lasx_xvld(b_ptr[l].qs + ib * 128 + k * 64, 32);
                    const __m256i b0_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b0, 0x0f));
                    const __m256i b0_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b0, 4));
                    const __m256i b1_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b1, 0x0f));
                    const __m256i b1_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b1, 4));
                    sum0                = __lasx_xvadd_w(sum0, lasx_iq4_nl_dot(b0_lo, b0_hi, a_lo, a_hi));
                    sum1                = __lasx_xvadd_w(sum1, lasx_iq4_nl_dot(b1_lo, b1_hi, a_lo, a_hi));
                }
                const __m256i scale = lasx_iq4_xs_scales(b_ptr[l].scales_l[ib / 2], high, ib);
                total0              = __lasx_xvadd_w(total0, __lasx_xvmul_w(lasx_iq4_nl_sum(sum0, sum1), scale));
            }
            const __m256 a_d = (__m256) __lasx_xvldrepl_w(&a_ptr[l].d, 0);
            const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
            const __m256 dot = __lasx_xvffint_s_w(total0);
            sumf             = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf);
        }
        __lasx_xvst(sumf, s + x * 8, 0);
    }
#elif defined(__loongarch_sx)
    assert(n % QK_K == 0);
    assert(nc % 8 == 0);
    assert(nr == 1);
    UNUSED(bs);
    UNUSED(nr);

    const int          nb     = n / QK_K;
    const __m128i      values = __lsx_vld((const __m128i *) kvalues_iq4nl, 0);
    const __m128i      m_0f   = __lsx_vreplgr2vr_b(0x0f);
    const block_q8_K * a_ptr  = (const block_q8_K *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const block_iq4_xsx8 * b_ptr   = (const block_iq4_xsx8 *) vx + x * nb;
        __m128                 sumf_lo = (__m128) __lsx_vldi(0);
        __m128                 sumf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            __m128i       total_lo = __lsx_vldi(0);
            __m128i       total_hi = __lsx_vldi(0);
            const __m128i sh_raw   = __lsx_vld(b_ptr[l].scales_h, 0);
            const __m128i high_lo  = __lsx_vsllwil_wu_hu(sh_raw, 0);
            const __m128i high_hi  = __lsx_vexth_wu_hu(sh_raw);
            for (int ib = 0; ib < QK_K / 32; ib++) {
                __m128i sum01 = __lsx_vldi(0);
                __m128i sum23 = __lsx_vldi(0);
                __m128i sum45 = __lsx_vldi(0);
                __m128i sum67 = __lsx_vldi(0);
                for (int k = 0; k < 2; k++) {
                    const __m128i a_lo  = __lsx_vldrepl_d(a_ptr[l].qs + ib * 32 + k * 8, 0);
                    const __m128i a_hi  = __lsx_vldrepl_d(a_ptr[l].qs + ib * 32 + k * 8, 16);
                    const __m128i b01   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 0);
                    const __m128i b23   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 16);
                    const __m128i b45   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 32);
                    const __m128i b67   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 48);
                    sum01               = __lsx_vadd_w(sum01, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b01, m_0f)),
                                                                               __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4)), a_lo, a_hi));
                    sum23               = __lsx_vadd_w(sum23, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b23, m_0f)),
                                                                               __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4)), a_lo, a_hi));
                    sum45               = __lsx_vadd_w(sum45, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b45, m_0f)),
                                                                               __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4)), a_lo, a_hi));
                    sum67               = __lsx_vadd_w(sum67, lsx_iq4_nl_dot(__lsx_vshuf_b(values, values, __lsx_vand_v(b67, m_0f)),
                                                                               __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4)), a_lo, a_hi));
                }
                __m128i sc_lo, sc_hi;
                lsx_iq4_xs_scales(b_ptr[l].scales_l[ib / 2], high_lo, high_hi, ib, sc_lo, sc_hi);
                total_lo = __lsx_vmadd_w(total_lo, lsx_iq4_nl_sum(sum01, sum23), sc_lo);
                total_hi = __lsx_vmadd_w(total_hi, lsx_iq4_nl_sum(sum45, sum67), sc_hi);
            }
            const __m128  a_d    = (__m128) __lsx_vldrepl_w(&a_ptr[l].d, 0);
            const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
            sumf_lo              = __lsx_vfmadd_s(__lsx_vffint_s_w(total_lo), __lsx_vfmul_s(a_d, __lsx_vfcvtl_s_h(b_d)), sumf_lo);
            sumf_hi              = __lsx_vfmadd_s(__lsx_vffint_s_w(total_hi), __lsx_vfmul_s(a_d, __lsx_vfcvth_s_h(b_d)), sumf_hi);
        }
        __lsx_vst(sumf_lo, s + x * 8 + 0, 0);
        __lsx_vst(sumf_hi, s + x * 8 + 4, 0);
    }
#else
    ggml_gemv_iq4_xs_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_iq4_xs_8x8_q8_K(int                        n,
                               float * GGML_RESTRICT      s,
                               size_t                     bs,
                               const void * GGML_RESTRICT vx,
                               const void * GGML_RESTRICT vy,
                               int                        nr,
                               int                        nc) {
#if defined(__loongarch_asx)
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int     nb     = n / QK_K;
    const __m256i values = lasx_iq4_nl_values();
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_iq4_xsx8 * b_ptr = (const block_iq4_xsx8 *) vx + x * nb;
            __m256                 sumf[4];
            for (int m = 0; m < 4; m++) {
                sumf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                __m256i       total0 = __lasx_xvldi(0);
                __m256i       total1 = __lasx_xvldi(0);
                __m256i       total2 = __lasx_xvldi(0);
                __m256i       total3 = __lasx_xvldi(0);
                const __m256i high =
                    __lasx_xvsllwil_wu_hu(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].scales_h, 0), 0x10), 0);
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    __m256i sum0_0 = __lasx_xvldi(0);
                    __m256i sum0_1 = __lasx_xvldi(0);
                    __m256i sum0_2 = __lasx_xvldi(0);
                    __m256i sum0_3 = __lasx_xvldi(0);
                    __m256i sum1_0 = __lasx_xvldi(0);
                    __m256i sum1_1 = __lasx_xvldi(0);
                    __m256i sum1_2 = __lasx_xvldi(0);
                    __m256i sum1_3 = __lasx_xvldi(0);
                    for (int k = 0; k < 2; k++) {
                        const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + ib * 128 + k * 32, 0);
                        const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + ib * 128 + k * 32, 64);
                        const __m256i b    = __lasx_xvld(b_ptr[l].qs + ib * 128 + k * 64, 0);
                        const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                        const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                        sum0_0             = __lasx_xvadd_w(
                            sum0_0, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                        sum0_1 = __lasx_xvadd_w(sum0_1, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55),
                                                                        __lasx_xvpermi_d(a_hi, 0x55)));
                        sum0_2 = __lasx_xvadd_w(sum0_2, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa),
                                                                        __lasx_xvpermi_d(a_hi, 0xaa)));
                        sum0_3 = __lasx_xvadd_w(sum0_3, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff),
                                                                        __lasx_xvpermi_d(a_hi, 0xff)));
                    }
                    for (int k = 0; k < 2; k++) {
                        const __m256i a_lo = __lasx_xvld(a_ptr[l].qs + ib * 128 + k * 32, 0);
                        const __m256i a_hi = __lasx_xvld(a_ptr[l].qs + ib * 128 + k * 32, 64);
                        const __m256i b    = __lasx_xvld(b_ptr[l].qs + ib * 128 + k * 64, 32);
                        const __m256i b_lo = __lasx_xvshuf_b(values, values, __lasx_xvandi_b(b, 0x0f));
                        const __m256i b_hi = __lasx_xvshuf_b(values, values, __lasx_xvsrli_b(b, 4));
                        sum1_0             = __lasx_xvadd_w(
                            sum1_0, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvreplve0_d(a_lo), __lasx_xvreplve0_d(a_hi)));
                        sum1_1 = __lasx_xvadd_w(sum1_1, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0x55),
                                                                        __lasx_xvpermi_d(a_hi, 0x55)));
                        sum1_2 = __lasx_xvadd_w(sum1_2, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xaa),
                                                                        __lasx_xvpermi_d(a_hi, 0xaa)));
                        sum1_3 = __lasx_xvadd_w(sum1_3, lasx_iq4_nl_dot(b_lo, b_hi, __lasx_xvpermi_d(a_lo, 0xff),
                                                                        __lasx_xvpermi_d(a_hi, 0xff)));
                    }
                    const __m256i scale = lasx_iq4_xs_scales(b_ptr[l].scales_l[ib / 2], high, ib);
                    total0 = __lasx_xvadd_w(total0, __lasx_xvmul_w(lasx_iq4_nl_sum(sum0_0, sum1_0), scale));
                    total1 = __lasx_xvadd_w(total1, __lasx_xvmul_w(lasx_iq4_nl_sum(sum0_1, sum1_1), scale));
                    total2 = __lasx_xvadd_w(total2, __lasx_xvmul_w(lasx_iq4_nl_sum(sum0_2, sum1_2), scale));
                    total3 = __lasx_xvadd_w(total3, __lasx_xvmul_w(lasx_iq4_nl_sum(sum0_3, sum1_3), scale));
                }
                const __m256 b_d = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
                {
                    const __m256 a_d = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 0, 0);
                    const __m256 dot = __lasx_xvffint_s_w(total0);
                    sumf[0]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[0]);
                }
                {
                    const __m256 a_d = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 1, 0);
                    const __m256 dot = __lasx_xvffint_s_w(total1);
                    sumf[1]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[1]);
                }
                {
                    const __m256 a_d = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 2, 0);
                    const __m256 dot = __lasx_xvffint_s_w(total2);
                    sumf[2]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[2]);
                }
                {
                    const __m256 a_d = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 3, 0);
                    const __m256 dot = __lasx_xvffint_s_w(total3);
                    sumf[3]          = __lasx_xvfmadd_s(dot, __lasx_xvfmul_s(a_d, b_d), sumf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst(sumf[m], s + (y * 4 + m) * bs + x * 8, 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const int     nb     = n / QK_K;
    const __m128i values = __lsx_vld((const __m128i *) kvalues_iq4nl, 0);
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_iq4_xsx8 * b_ptr = (const block_iq4_xsx8 *) vx + x * nb;
            alignas(16) __m128     sumf_lo[4], sumf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumf_lo[m] = (__m128) __lsx_vldi(0);
                sumf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                const __m128i sh_raw  = __lsx_vld(b_ptr[l].scales_h, 0);
                const __m128i high_lo = __lsx_vsllwil_wu_hu(sh_raw, 0);
                const __m128i high_hi = __lsx_vexth_wu_hu(sh_raw);

                __m128i total_lo[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    __m128i s01[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                    __m128i s23[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                    for (int k = 0; k < 2; k++) {
                        const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 0);
                        const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 16);
                        const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 64);
                        const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 80);
                        const __m128i av_lo[4] = {
                            __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                            __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                        };
                        const __m128i av_hi[4] = {
                            __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                            __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                        };

                        const __m128i b01   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 0);
                        const __m128i b01_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b01, 0x0f));
                        const __m128i b01_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b01, 4));
                        const __m128i b23   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 16);
                        const __m128i b23_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b23, 0x0f));
                        const __m128i b23_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b23, 4));
                        for (int m = 0; m < 4; m++) {
                            s01[m] = __lsx_vadd_w(s01[m], lsx_iq4_nl_dot(b01_l, b01_h, av_lo[m], av_hi[m]));
                            s23[m] = __lsx_vadd_w(s23[m], lsx_iq4_nl_dot(b23_l, b23_h, av_lo[m], av_hi[m]));
                        }
                    }
                    __m128i sc_lo, sc_hi;
                    lsx_iq4_xs_scales(b_ptr[l].scales_l[ib / 2], high_lo, high_hi, ib, sc_lo, sc_hi);
                    for (int m = 0; m < 4; m++) {
                        total_lo[m] = __lsx_vmadd_w(total_lo[m], lsx_iq4_nl_sum(s01[m], s23[m]), sc_lo);
                    }
                }
                const __m128i b_d    = __lsx_vld(b_ptr[l].d, 0);
                const __m128  b_d_lo = __lsx_vfcvtl_s_h(b_d);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d = (__m128) __lsx_vldrepl_w(a_ptr[l].d + m, 0);
                    sumf_lo[m]       = __lsx_vfmadd_s(__lsx_vffint_s_w(total_lo[m]), __lsx_vfmul_s(a_d, b_d_lo), sumf_lo[m]);
                }
                __asm__("" : "+m"(sumf_lo));

                __m128i total_hi[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    __m128i s45[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                    __m128i s67[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                    for (int k = 0; k < 2; k++) {
                        const __m128i a_lo01 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 0);
                        const __m128i a_lo23 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 16);
                        const __m128i a_hi01 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 64);
                        const __m128i a_hi23 = __lsx_vld(a_ptr[l].qs + ib * 128 + k * 32, 80);
                        const __m128i av_lo[4] = {
                            __lsx_vreplvei_d(a_lo01, 0), __lsx_vreplvei_d(a_lo01, 1),
                            __lsx_vreplvei_d(a_lo23, 0), __lsx_vreplvei_d(a_lo23, 1),
                        };
                        const __m128i av_hi[4] = {
                            __lsx_vreplvei_d(a_hi01, 0), __lsx_vreplvei_d(a_hi01, 1),
                            __lsx_vreplvei_d(a_hi23, 0), __lsx_vreplvei_d(a_hi23, 1),
                        };

                        const __m128i b45   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 32);
                        const __m128i b45_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b45, 0x0f));
                        const __m128i b45_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b45, 4));
                        const __m128i b67   = __lsx_vld(b_ptr[l].qs + ib * 128 + k * 64, 48);
                        const __m128i b67_l = __lsx_vshuf_b(values, values, __lsx_vandi_b(b67, 0x0f));
                        const __m128i b67_h = __lsx_vshuf_b(values, values, __lsx_vsrli_b(b67, 4));
                        for (int m = 0; m < 4; m++) {
                            s45[m] = __lsx_vadd_w(s45[m], lsx_iq4_nl_dot(b45_l, b45_h, av_lo[m], av_hi[m]));
                            s67[m] = __lsx_vadd_w(s67[m], lsx_iq4_nl_dot(b67_l, b67_h, av_lo[m], av_hi[m]));
                        }
                    }
                    __m128i sc_lo, sc_hi;
                    lsx_iq4_xs_scales(b_ptr[l].scales_l[ib / 2], high_lo, high_hi, ib, sc_lo, sc_hi);
                    for (int m = 0; m < 4; m++) {
                        total_hi[m] = __lsx_vmadd_w(total_hi[m], lsx_iq4_nl_sum(s45[m], s67[m]), sc_hi);
                    }
                }
                const __m128 b_d_hi = __lsx_vfcvth_s_h(b_d);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d = (__m128) __lsx_vldrepl_w(a_ptr[l].d + m, 0);
                    sumf_hi[m]       = __lsx_vfmadd_s(__lsx_vffint_s_w(total_hi[m]), __lsx_vfmul_s(a_d, b_d_hi), sumf_hi[m]);
                }
                __asm__("" : "+m"(sumf_hi));
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumf_lo[m], s + (y * 4 + m) * bs + x * 8 + 0, 0);
                __lsx_vst(sumf_hi[m], s + (y * 4 + m) * bs + x * 8 + 4, 0);
            }
        }
    }
#else
    ggml_gemm_iq4_xs_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_quantize_mat_q8_K_4x8(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

#if defined(__loongarch_asx)
    float  iscale[4];
    __m256 iscale_vec[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            const float * src = x + row_iter * k + i * QK_K;
            __m256        v0  = (__m256) __lasx_xvld(src + 0, 0);
            __m256        v1  = (__m256) __lasx_xvld(src + 8, 0);
            __m256        v2  = (__m256) __lasx_xvld(src + 16, 0);
            __m256        v3  = (__m256) __lasx_xvld(src + 24, 0);

            __m256 max0 = v0;
            __m256 max1 = v1;
            __m256 max2 = v2;
            __m256 max3 = v3;
            __m256 min0 = v0;
            __m256 min1 = v1;
            __m256 min2 = v2;
            __m256 min3 = v3;

            for (int sb = 1; sb < 8; sb++) {
                v0   = (__m256) __lasx_xvld(src + sb * 32 + 0, 0);
                v1   = (__m256) __lasx_xvld(src + sb * 32 + 8, 0);
                v2   = (__m256) __lasx_xvld(src + sb * 32 + 16, 0);
                v3   = (__m256) __lasx_xvld(src + sb * 32 + 24, 0);
                max0 = __lasx_xvfmax_s(max0, v0);
                max1 = __lasx_xvfmax_s(max1, v1);
                max2 = __lasx_xvfmax_s(max2, v2);
                max3 = __lasx_xvfmax_s(max3, v3);
                min0 = __lasx_xvfmin_s(min0, v0);
                min1 = __lasx_xvfmin_s(min1, v1);
                min2 = __lasx_xvfmin_s(min2, v2);
                min3 = __lasx_xvfmin_s(min3, v3);
            }

            max0        = __lasx_xvfmax_s(__lasx_xvfmax_s(max0, max1), __lasx_xvfmax_s(max2, max3));
            __m128 max4 = __lsx_vfmax_s(lasx_extract_128_hi_s(max0), lasx_extract_128_lo_s(max0));
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0x4e));
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0xb1));
            float max_scalar;
            __asm__("" : "=f"(max_scalar) : "0"(max4));
            min0        = __lasx_xvfmin_s(__lasx_xvfmin_s(min0, min1), __lasx_xvfmin_s(min2, min3));
            __m128 min4 = __lsx_vfmin_s(lasx_extract_128_hi_s(min0), lasx_extract_128_lo_s(min0));
            min4        = __lsx_vfmin_s(min4, (__m128) __lsx_vshuf4i_w((__m128i) min4, 0x4e));
            min4        = __lsx_vfmin_s(min4, (__m128) __lsx_vshuf4i_w((__m128i) min4, 0xb1));
            float min_scalar;
            __asm__("" : "=f"(min_scalar) : "0"(min4));

            max_scalar           = max_scalar >= -min_scalar ? max_scalar : min_scalar;
            iscale[row_iter]     = max_scalar ? -127.f / max_scalar : 0.0f;
            y[i].d[row_iter]     = max_scalar ? 1.0f / iscale[row_iter] : 0.0f;
            iscale_vec[row_iter] = (__m256) __lasx_xvldrepl_w(iscale + row_iter, 0);
        }

        const int     perm_mask[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
        const __m256i perm         = __lasx_xvld(perm_mask, 0);
        for (int sb = 0; sb < 4; sb++) {
            __m256i sums[4];
            for (int g = 0; g < 4; g++) {
                __m256i quants[2];
                for (int t = 0; t < 2; t++) {
                    const int     j   = sb * 8 + g * 2 + t;
                    const float * src = x + i * QK_K + j * 8;
                    __m256i       i0 =
                        __lasx_xvftintrne_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(src + 0 * k, 0), iscale_vec[0]));
                    __m256i i1 =
                        __lasx_xvftintrne_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(src + 1 * k, 0), iscale_vec[1]));
                    __m256i i2 =
                        __lasx_xvftintrne_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(src + 2 * k, 0), iscale_vec[2]));
                    __m256i i3 =
                        __lasx_xvftintrne_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(src + 3 * k, 0), iscale_vec[3]));
                    i0        = __lasx_xvssrani_h_w(i1, i0, 0);
                    i2        = __lasx_xvssrani_h_w(i3, i2, 0);
                    i0        = __lasx_xvssrani_b_h(i2, i0, 0);
                    quants[t] = __lasx_xvperm_w(i0, perm);
                    __lasx_xvst(quants[t], y[i].qs + 32 * j, 0);
                }
                __m256i sum =
                    __lasx_xvadd_h(__lasx_xvhaddw_h_b(quants[0], quants[0]), __lasx_xvhaddw_h_b(quants[1], quants[1]));
                sum     = __lasx_xvhaddw_w_h(sum, sum);
                sums[g] = __lasx_xvhaddw_d_w(sum, sum);
            }
            const __m256i sums01 = __lasx_xvssrani_w_d(sums[1], sums[0], 0);
            const __m256i sums23 = __lasx_xvssrani_w_d(sums[3], sums[2], 0);
            const __m256i packed = __lasx_xvssrani_h_w(sums23, sums01, 0);
            const __m256i even   = __lasx_xvpickev_h(packed, packed);
            const __m256i odd    = __lasx_xvpickod_h(packed, packed);
            __lasx_xvst(__lasx_xvilvl_d(odd, even), y[i].bsums + sb * 16, 0);
        }
    }
#elif defined(__loongarch_sx)
    float  iscale[4];
    __m128 iscale_vec[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            const float * src  = x + row_iter * k + i * QK_K;
            __m128        max0 = (__m128) __lsx_vld(src + 0, 0);
            __m128        max1 = (__m128) __lsx_vld(src + 4, 0);
            __m128        min0 = max0;
            __m128        min1 = max1;

            for (int j = 8; j < QK_K; j += 8) {
                const __m128 v0 = (__m128) __lsx_vld(src + j + 0, 0);
                const __m128 v1 = (__m128) __lsx_vld(src + j + 4, 0);
                max0            = __lsx_vfmax_s(max0, v0);
                max1            = __lsx_vfmax_s(max1, v1);
                min0            = __lsx_vfmin_s(min0, v0);
                min1            = __lsx_vfmin_s(min1, v1);
            }

            __m128 max4 = __lsx_vfmax_s(max0, max1);
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0x4e));
            max4        = __lsx_vfmax_s(max4, (__m128) __lsx_vshuf4i_w((__m128i) max4, 0xb1));
            float max_scalar = ((v4f32) max4)[0];

            __m128 min4 = __lsx_vfmin_s(min0, min1);
            min4        = __lsx_vfmin_s(min4, (__m128) __lsx_vshuf4i_w((__m128i) min4, 0x4e));
            min4        = __lsx_vfmin_s(min4, (__m128) __lsx_vshuf4i_w((__m128i) min4, 0xb1));
            const float min_scalar = ((v4f32) min4)[0];

            max_scalar           = max_scalar >= -min_scalar ? max_scalar : min_scalar;
            iscale[row_iter]     = max_scalar ? -127.f / max_scalar : 0.0f;
            y[i].d[row_iter]     = max_scalar ? 1.0f / iscale[row_iter] : 0.0f;
            iscale_vec[row_iter] = (__m128) __lsx_vldrepl_w(iscale + row_iter, 0);
        }

        for (int sb = 0; sb < 4; sb++) {
            __m128i gsums[4];
            for (int g = 0; g < 4; g++) {
                __m128i hsum01 = __lsx_vldi(0);
                __m128i hsum23 = __lsx_vldi(0);
                for (int t = 0; t < 2; t++) {
                    const int     j   = sb * 8 + g * 2 + t;
                    const float * src = x + i * QK_K + j * 8;
                    __m128i       h[4];
                    for (int r = 0; r < 4; r++) {
                        const __m128i i0 = __lsx_vftintrne_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + r * k + 0, 0), iscale_vec[r]));
                        const __m128i i1 = __lsx_vftintrne_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + r * k + 4, 0), iscale_vec[r]));
                        h[r]             = __lsx_vssrani_h_w(i1, i0, 0);
                    }
                    const __m128i p01 = __lsx_vssrani_b_h(h[1], h[0], 0);
                    const __m128i p23 = __lsx_vssrani_b_h(h[3], h[2], 0);
                    __lsx_vst(p01, y[i].qs + 32 * j + 0, 0);
                    __lsx_vst(p23, y[i].qs + 32 * j + 16, 0);
                    hsum01 = __lsx_vadd_h(hsum01, __lsx_vhaddw_h_b(p01, p01));
                    hsum23 = __lsx_vadd_h(hsum23, __lsx_vhaddw_h_b(p23, p23));
                }
                const __m128i w01 = __lsx_vhaddw_w_h(hsum01, hsum01);
                const __m128i w23 = __lsx_vhaddw_w_h(hsum23, hsum23);
                gsums[g]          = __lsx_vadd_w(__lsx_vpickev_w(w23, w01), __lsx_vpickod_w(w23, w01));
            }
            const __m128i t0   = __lsx_vilvl_w(gsums[1], gsums[0]);
            const __m128i t1   = __lsx_vilvl_w(gsums[3], gsums[2]);
            const __m128i t2   = __lsx_vilvh_w(gsums[1], gsums[0]);
            const __m128i t3   = __lsx_vilvh_w(gsums[3], gsums[2]);
            const __m128i r032 = __lsx_vilvl_d(t1, t0);
            const __m128i r132 = __lsx_vilvh_d(t1, t0);
            const __m128i r232 = __lsx_vilvl_d(t3, t2);
            const __m128i r332 = __lsx_vilvh_d(t3, t2);
            __lsx_vst(__lsx_vssrani_h_w(r132, r032, 0), y[i].bsums + sb * 16 + 0, 0);
            __lsx_vst(__lsx_vssrani_h_w(r332, r232, 0), y[i].bsums + sb * 16 + 8, 0);
        }
    }
#else
    UNUSED(nb);
    UNUSED(y);
    ggml_quantize_mat_q8_K_4x8_generic(x, vy, k);
#endif
}

void ggml_gemv_q4_K_8x8_q8_K(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    const int qk                = QK_K;
    const int nb                = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    uint32_t utmp[32];

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + x * nb;

        __m256 vsumf = (__m256) __lasx_xvldi(0);
        __m256 vminf = (__m256) __lasx_xvldi(0);
        for (int l = 0; l < nb; l++) {
            lasx_decode_q4_K_scales(b_ptr[l].scales, utmp);
            __m256 a_scale  = (__m256) __lasx_xvldrepl_w(&a_ptr[l].d, 0);
            __m256 b_scale  = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
            __m256 ab_scale = __lasx_xvfmul_s(a_scale, b_scale);
            for (int k = 0; k < 4; k++) {
                __m256i sum_lo_0 = __lasx_xvldi(0);
                __m256i sum_lo_1 = __lasx_xvldi(0);
                __m256i sum_hi_0 = __lasx_xvldi(0);
                __m256i sum_hi_1 = __lasx_xvldi(0);
                for (int j = 0; j < 4; j++) {
                    const uint8_t * b     = b_ptr[l].qs + k * 256 + j * 64;
                    const int8_t *  a     = a_ptr[l].qs + k * 64 + j * blocklen;
                    const __m256i   a_lo  = __lasx_xvldrepl_d(a, 0);
                    const __m256i   a_hi  = __lasx_xvldrepl_d(a, 32);
                    const __m256i   b0    = __lasx_xvld(b, 0);
                    const __m256i   b1    = __lasx_xvld(b, 32);
                    const __m256i   b0_lo = __lasx_xvandi_b(b0, 0x0f);
                    const __m256i   b1_lo = __lasx_xvandi_b(b1, 0x0f);
                    const __m256i   b0_hi = __lasx_xvsrli_b(b0, 4);
                    const __m256i   b1_hi = __lasx_xvsrli_b(b1, 4);

                    // Each halfword accumulates eight products, bounded by 15360.
                    sum_lo_0 = __lasx_xvmaddwev_h_b(sum_lo_0, b0_lo, a_lo);
                    sum_lo_0 = __lasx_xvmaddwod_h_b(sum_lo_0, b0_lo, a_lo);
                    sum_lo_1 = __lasx_xvmaddwev_h_b(sum_lo_1, b1_lo, a_lo);
                    sum_lo_1 = __lasx_xvmaddwod_h_b(sum_lo_1, b1_lo, a_lo);
                    sum_hi_0 = __lasx_xvmaddwev_h_b(sum_hi_0, b0_hi, a_hi);
                    sum_hi_0 = __lasx_xvmaddwod_h_b(sum_hi_0, b0_hi, a_hi);
                    sum_hi_1 = __lasx_xvmaddwev_h_b(sum_hi_1, b1_hi, a_hi);
                    sum_hi_1 = __lasx_xvmaddwod_h_b(sum_hi_1, b1_hi, a_hi);
                }
                sum_lo_0             = __lasx_xvhaddw_w_h(sum_lo_0, sum_lo_0);
                sum_lo_1             = __lasx_xvhaddw_w_h(sum_lo_1, sum_lo_1);
                sum_hi_0             = __lasx_xvhaddw_w_h(sum_hi_0, sum_hi_0);
                sum_hi_1             = __lasx_xvhaddw_w_h(sum_hi_1, sum_hi_1);
                const __m256i sum_lo = __lasx_xvpermi_d(
                    __lasx_xvadd_w(__lasx_xvpickev_w(sum_lo_1, sum_lo_0), __lasx_xvpickod_w(sum_lo_1, sum_lo_0)), 0xd8);
                const __m256i sum_hi = __lasx_xvpermi_d(
                    __lasx_xvadd_w(__lasx_xvpickev_w(sum_hi_1, sum_hi_0), __lasx_xvpickod_w(sum_hi_1, sum_hi_0)), 0xd8);
                const __m256i scales   = __lasx_xvld((uint8_t *) utmp + k * 32, 0);
                const __m256i scale_lo = __lasx_vext2xv_w_b(scales);
                const __m256i scale_hi = __lasx_vext2xv_w_b(__lasx_xvpermi_q(scales, scales, 0x03));
                const __m256i sum      = __lasx_xvmadd_w(__lasx_xvmul_w(sum_lo, scale_lo), sum_hi, scale_hi);
                vsumf                  = __lasx_xvfmadd_s(__lasx_xvffint_s_w(sum), ab_scale, vsumf);
            }
            {
                __m256i mins_0_1 = __lasx_xvld(utmp, 8);
                __m256i mins_0   = __lasx_vext2xv_w_b(mins_0_1);
                __m256i mins_1   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_0_1, mins_0_1, 0x03));
                __m256i mins_2_3 = __lasx_xvld(utmp, 40);
                __m256i mins_2   = __lasx_vext2xv_w_b(mins_2_3);
                __m256i mins_3   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_2_3, mins_2_3, 0x03));
                __m256i mins_4_5 = __lasx_xvld(utmp, 72);
                __m256i mins_4   = __lasx_vext2xv_w_b(mins_4_5);
                __m256i mins_5   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_4_5, mins_4_5, 0x03));
                __m256i mins_6_7 = __lasx_xvpermi_d(__lasx_xvld(utmp, 96), 0xf5);
                __m256i mins_6   = __lasx_vext2xv_w_b(mins_6_7);
                __m256i mins_7   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_6_7, mins_6_7, 0x03));

                __m256i vbsums = __lasx_xvld(a_ptr[l].bsums, 0);
                vbsums         = __lasx_xvhaddw_w_h(vbsums, vbsums);

                __m256i bias = __lasx_xvldi(0);

                const __m256i bsum_0 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 0));
                const __m256i bsum_1 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 1));
                const __m256i bsum_2 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 2));
                const __m256i bsum_3 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 3));
                const __m256i bsum_4 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 4));
                const __m256i bsum_5 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 5));
                const __m256i bsum_6 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 6));
                const __m256i bsum_7 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 7));

                bias = __lasx_xvmadd_w(bias, mins_0, bsum_0);
                bias = __lasx_xvmadd_w(bias, mins_1, bsum_1);
                bias = __lasx_xvmadd_w(bias, mins_2, bsum_2);
                bias = __lasx_xvmadd_w(bias, mins_3, bsum_3);
                bias = __lasx_xvmadd_w(bias, mins_4, bsum_4);
                bias = __lasx_xvmadd_w(bias, mins_5, bsum_5);
                bias = __lasx_xvmadd_w(bias, mins_6, bsum_6);
                bias = __lasx_xvmadd_w(bias, mins_7, bsum_7);

                __m256       dmin      = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].dmin, 0), 0x10));
                __m256       a_d       = (__m256) __lasx_xvldrepl_w(&a_ptr[l].d, 0);
                const __m256 min_scale = __lasx_xvfmul_s(a_d, dmin);
                vminf                  = __lasx_xvfmadd_s(__lasx_xvffint_s_w(bias), min_scale, vminf);
            }
        }
        __lasx_xvst(__lasx_xvfsub_s(vsumf, vminf), s + x * ncols_interleaved, 0);
    }
#elif defined(__loongarch_sx)
    const int qk                = QK_K;
    const int nb                = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr    = (const block_q4_Kx8 *) vx + x * nb;
        __m128               vsumf_lo = (__m128) __lsx_vldi(0);
        __m128               vsumf_hi = (__m128) __lsx_vldi(0);
        __m128               vminf_lo = (__m128) __lsx_vldi(0);
        __m128               vminf_hi = (__m128) __lsx_vldi(0);
        for (int l = 0; l < nb; l++) {
            const __m128i bs0 = __lsx_vld(a_ptr[l].bsums, 0);
            const __m128i bs1 = __lsx_vld(a_ptr[l].bsums, 16);
            const __m128i bs8 = __lsx_vadd_h(__lsx_vpickev_h(bs1, bs0), __lsx_vpickod_h(bs1, bs0));

            __m128i sumi_lo = __lsx_vldi(0);
            __m128i sumi_hi = __lsx_vldi(0);
            __m128i bias_lo = __lsx_vldi(0);
            __m128i bias_hi = __lsx_vldi(0);
            for (int k = 0; k < 4; k++) {
                __m128i sum_lo_01 = __lsx_vldi(0);
                __m128i sum_lo_23 = __lsx_vldi(0);
                __m128i sum_lo_45 = __lsx_vldi(0);
                __m128i sum_lo_67 = __lsx_vldi(0);
                __m128i sum_hi_01 = __lsx_vldi(0);
                __m128i sum_hi_23 = __lsx_vldi(0);
                __m128i sum_hi_45 = __lsx_vldi(0);
                __m128i sum_hi_67 = __lsx_vldi(0);
#    pragma GCC unroll 1
                for (int j = 0; j < 4; j++) {
                    const uint8_t * b    = b_ptr[l].qs + k * 256 + j * 64;
                    const int8_t *  a    = a_ptr[l].qs + k * 64 + j * blocklen;
                    const __m128i   a_lo = __lsx_vldrepl_d(a, 0);
                    const __m128i   a_hi = __lsx_vldrepl_d(a, 32);

                    const __m128i b01    = __lsx_vld(b, 0);
                    const __m128i b23    = __lsx_vld(b, 16);
                    const __m128i b01_lo = __lsx_vandi_b(b01, 0x0f);
                    const __m128i b23_lo = __lsx_vandi_b(b23, 0x0f);
                    const __m128i b01_hi = __lsx_vsrli_b(b01, 4);
                    const __m128i b23_hi = __lsx_vsrli_b(b23, 4);
                    sum_lo_01            = __lsx_vmaddwev_h_b(sum_lo_01, b01_lo, a_lo);
                    sum_lo_01            = __lsx_vmaddwod_h_b(sum_lo_01, b01_lo, a_lo);
                    sum_lo_23            = __lsx_vmaddwev_h_b(sum_lo_23, b23_lo, a_lo);
                    sum_lo_23            = __lsx_vmaddwod_h_b(sum_lo_23, b23_lo, a_lo);
                    sum_hi_01            = __lsx_vmaddwev_h_b(sum_hi_01, b01_hi, a_hi);
                    sum_hi_01            = __lsx_vmaddwod_h_b(sum_hi_01, b01_hi, a_hi);
                    sum_hi_23            = __lsx_vmaddwev_h_b(sum_hi_23, b23_hi, a_hi);
                    sum_hi_23            = __lsx_vmaddwod_h_b(sum_hi_23, b23_hi, a_hi);

                    const __m128i b45    = __lsx_vld(b, 32);
                    const __m128i b67    = __lsx_vld(b, 48);
                    const __m128i b45_lo = __lsx_vandi_b(b45, 0x0f);
                    const __m128i b67_lo = __lsx_vandi_b(b67, 0x0f);
                    const __m128i b45_hi = __lsx_vsrli_b(b45, 4);
                    const __m128i b67_hi = __lsx_vsrli_b(b67, 4);
                    sum_lo_45            = __lsx_vmaddwev_h_b(sum_lo_45, b45_lo, a_lo);
                    sum_lo_45            = __lsx_vmaddwod_h_b(sum_lo_45, b45_lo, a_lo);
                    sum_lo_67            = __lsx_vmaddwev_h_b(sum_lo_67, b67_lo, a_lo);
                    sum_lo_67            = __lsx_vmaddwod_h_b(sum_lo_67, b67_lo, a_lo);
                    sum_hi_45            = __lsx_vmaddwev_h_b(sum_hi_45, b45_hi, a_hi);
                    sum_hi_45            = __lsx_vmaddwod_h_b(sum_hi_45, b45_hi, a_hi);
                    sum_hi_67            = __lsx_vmaddwev_h_b(sum_hi_67, b67_hi, a_hi);
                    sum_hi_67            = __lsx_vmaddwod_h_b(sum_hi_67, b67_hi, a_hi);
                }
                const __m128i s_lo_03 = lsx_q4_sum(sum_lo_01, sum_lo_23);
                const __m128i s_lo_47 = lsx_q4_sum(sum_lo_45, sum_lo_67);
                const __m128i s_hi_03 = lsx_q4_sum(sum_hi_01, sum_hi_23);
                const __m128i s_hi_47 = lsx_q4_sum(sum_hi_45, sum_hi_67);

                __m128i sc_b, mn_b;
                lsx_decode_q4_K_scales_pair(b_ptr[l].scales + k * 24, sc_b, mn_b);

                const __m128i sc_ev16 = __lsx_vsllwil_h_b(sc_b, 0);
                const __m128i sc_od16 = __lsx_vexth_h_b(sc_b);
                sumi_lo               = __lsx_vmadd_w(sumi_lo, s_lo_03, __lsx_vsllwil_w_h(sc_ev16, 0));
                sumi_lo               = __lsx_vmadd_w(sumi_lo, s_hi_03, __lsx_vsllwil_w_h(sc_od16, 0));
                sumi_hi               = __lsx_vmadd_w(sumi_hi, s_lo_47, __lsx_vexth_w_h(sc_ev16));
                sumi_hi               = __lsx_vmadd_w(sumi_hi, s_hi_47, __lsx_vexth_w_h(sc_od16));

                const __m128i mn_ev16   = __lsx_vsllwil_h_b(mn_b, 0);
                const __m128i mn_od16   = __lsx_vexth_h_b(mn_b);
                const __m128i m_pair_03 = __lsx_vilvl_h(mn_od16, mn_ev16);
                const __m128i m_pair_47 = __lsx_vilvh_h(mn_od16, mn_ev16);
                const __m128i bs_k      = __lsx_vreplve_w(bs8, k);
                bias_lo                 = __lsx_vmaddwev_w_h(bias_lo, m_pair_03, bs_k);
                bias_lo                 = __lsx_vmaddwod_w_h(bias_lo, m_pair_03, bs_k);
                bias_hi                 = __lsx_vmaddwev_w_h(bias_hi, m_pair_47, bs_k);
                bias_hi                 = __lsx_vmaddwod_w_h(bias_hi, m_pair_47, bs_k);
            }
            const __m128  a_scale    = (__m128) __lsx_vldrepl_w(&a_ptr[l].d, 0);
            const __m128i b_d_raw    = __lsx_vld(b_ptr[l].d, 0);
            const __m128i b_dmin_raw = __lsx_vld(b_ptr[l].dmin, 0);
            vsumf_lo = __lsx_vfmadd_s(__lsx_vffint_s_w(sumi_lo), __lsx_vfmul_s(a_scale, __lsx_vfcvtl_s_h(b_d_raw)), vsumf_lo);
            vsumf_hi = __lsx_vfmadd_s(__lsx_vffint_s_w(sumi_hi), __lsx_vfmul_s(a_scale, __lsx_vfcvth_s_h(b_d_raw)), vsumf_hi);
            vminf_lo = __lsx_vfmadd_s(__lsx_vffint_s_w(bias_lo), __lsx_vfmul_s(a_scale, __lsx_vfcvtl_s_h(b_dmin_raw)), vminf_lo);
            vminf_hi = __lsx_vfmadd_s(__lsx_vffint_s_w(bias_hi), __lsx_vfmul_s(a_scale, __lsx_vfcvth_s_h(b_dmin_raw)), vminf_hi);
        }
        __lsx_vst(__lsx_vfsub_s(vsumf_lo, vminf_lo), s + x * ncols_interleaved + 0, 0);
        __lsx_vst(__lsx_vfsub_s(vsumf_hi, vminf_hi), s + x * ncols_interleaved + 4, 0);
    }
#else
    ggml_gemv_q4_K_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_q4_K_8x8_q8_K(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
#if defined(__loongarch_asx)
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    const int             ncols_interleaved = 8;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    __m256   sumvf[4];
    uint32_t utmp[32];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + x * nb;
            for (int m = 0; m < 4; m++) {
                sumvf[m] = (__m256) __lasx_xvldi(0);
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2]      = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                __m256  b_d      = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_xvld(b_ptr[l].d, 0), 0x10));
                __m256i sumv_0_0 = __lasx_xvldi(0);
                __m256i sumv_0_1 = __lasx_xvldi(0);
                __m256i sumv_0_2 = __lasx_xvldi(0);
                __m256i sumv_0_3 = __lasx_xvldi(0);
                __m256i sumv_1_0 = __lasx_xvldi(0);
                __m256i sumv_1_1 = __lasx_xvldi(0);
                __m256i sumv_1_2 = __lasx_xvldi(0);
                __m256i sumv_1_3 = __lasx_xvldi(0);
                for (int sb = 0; sb < 4; sb++) {
                    const uint8_t * scales    = (uint8_t *) utmp + sb * 32;
                    __m256i         vscale    = __lasx_xvld(scales, 0);
                    __m256i         vscale_lo = __lasx_vext2xv_w_b(vscale);
                    __m256i         vscale_hi = __lasx_vext2xv_w_b(__lasx_xvpermi_q(vscale, vscale, 0x03));
                    __m256i         lo        = __lasx_xvilvl_w(vscale_lo, vscale_lo);
                    __m256i         hi        = __lasx_xvilvh_w(vscale_lo, vscale_lo);
                    const __m256i   vscales_0 = __lasx_xvpermi_q(lo, hi, 0x02);
                    const __m256i   vscales_1 = __lasx_xvpermi_q(lo, hi, 0x13);

                    lo = __lasx_xvilvl_w(vscale_hi, vscale_hi);
                    hi = __lasx_xvilvh_w(vscale_hi, vscale_hi);

                    const __m256i vscales_2 = __lasx_xvpermi_q(lo, hi, 0x02);
                    const __m256i vscales_3 = __lasx_xvpermi_q(lo, hi, 0x13);
                    {
                        __m256i sum_lo_0 = __lasx_xvldi(0);
                        __m256i sum_lo_1 = __lasx_xvldi(0);
                        __m256i sum_lo_2 = __lasx_xvldi(0);
                        __m256i sum_lo_3 = __lasx_xvldi(0);
                        __m256i sum_hi_0 = __lasx_xvldi(0);
                        __m256i sum_hi_1 = __lasx_xvldi(0);
                        __m256i sum_hi_2 = __lasx_xvldi(0);
                        __m256i sum_hi_3 = __lasx_xvldi(0);
#    pragma GCC unroll 2
                        for (int ik = 0; ik < 4; ik++) {
                            const int8_t * a_k   = a_ptr[l].qs + sb * 256 + ik * 32;
                            const __m256i  a_lo  = __lasx_xvld(a_k, 0);
                            const __m256i  a_hi  = __lasx_xvld(a_k, 128);
                            const __m256i  vx    = __lasx_xvld(b_ptr[l].qs + sb * 256 + ik * 64, 0);
                            const __m256i  vx_lo = __lasx_xvandi_b(vx, 0x0f);
                            const __m256i  vx_hi = __lasx_xvsrli_b(vx, 4);
                            {
                                const __m256i vy_lo = __lasx_xvreplve0_d(a_lo);
                                const __m256i vy_hi = __lasx_xvreplve0_d(a_hi);
                                sum_lo_0            = __lasx_xvmaddwev_h_b(sum_lo_0, vx_lo, vy_lo);
                                sum_lo_0            = __lasx_xvmaddwod_h_b(sum_lo_0, vx_lo, vy_lo);
                                sum_hi_0            = __lasx_xvmaddwev_h_b(sum_hi_0, vx_hi, vy_hi);
                                sum_hi_0            = __lasx_xvmaddwod_h_b(sum_hi_0, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0x55);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0x55);
                                sum_lo_1            = __lasx_xvmaddwev_h_b(sum_lo_1, vx_lo, vy_lo);
                                sum_lo_1            = __lasx_xvmaddwod_h_b(sum_lo_1, vx_lo, vy_lo);
                                sum_hi_1            = __lasx_xvmaddwev_h_b(sum_hi_1, vx_hi, vy_hi);
                                sum_hi_1            = __lasx_xvmaddwod_h_b(sum_hi_1, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0xaa);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0xaa);
                                sum_lo_2            = __lasx_xvmaddwev_h_b(sum_lo_2, vx_lo, vy_lo);
                                sum_lo_2            = __lasx_xvmaddwod_h_b(sum_lo_2, vx_lo, vy_lo);
                                sum_hi_2            = __lasx_xvmaddwev_h_b(sum_hi_2, vx_hi, vy_hi);
                                sum_hi_2            = __lasx_xvmaddwod_h_b(sum_hi_2, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0xff);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0xff);
                                sum_lo_3            = __lasx_xvmaddwev_h_b(sum_lo_3, vx_lo, vy_lo);
                                sum_lo_3            = __lasx_xvmaddwod_h_b(sum_lo_3, vx_lo, vy_lo);
                                sum_hi_3            = __lasx_xvmaddwev_h_b(sum_hi_3, vx_hi, vy_hi);
                                sum_hi_3            = __lasx_xvmaddwod_h_b(sum_hi_3, vx_hi, vy_hi);
                            }
                        }
                        sum_lo_0 = __lasx_xvhaddw_w_h(sum_lo_0, sum_lo_0);
                        sum_hi_0 = __lasx_xvhaddw_w_h(sum_hi_0, sum_hi_0);
                        sumv_0_0 = __lasx_xvmadd_w(sumv_0_0, sum_lo_0, vscales_0);
                        sumv_0_0 = __lasx_xvmadd_w(sumv_0_0, sum_hi_0, vscales_2);
                        sum_lo_1 = __lasx_xvhaddw_w_h(sum_lo_1, sum_lo_1);
                        sum_hi_1 = __lasx_xvhaddw_w_h(sum_hi_1, sum_hi_1);
                        sumv_0_1 = __lasx_xvmadd_w(sumv_0_1, sum_lo_1, vscales_0);
                        sumv_0_1 = __lasx_xvmadd_w(sumv_0_1, sum_hi_1, vscales_2);
                        sum_lo_2 = __lasx_xvhaddw_w_h(sum_lo_2, sum_lo_2);
                        sum_hi_2 = __lasx_xvhaddw_w_h(sum_hi_2, sum_hi_2);
                        sumv_0_2 = __lasx_xvmadd_w(sumv_0_2, sum_lo_2, vscales_0);
                        sumv_0_2 = __lasx_xvmadd_w(sumv_0_2, sum_hi_2, vscales_2);
                        sum_lo_3 = __lasx_xvhaddw_w_h(sum_lo_3, sum_lo_3);
                        sum_hi_3 = __lasx_xvhaddw_w_h(sum_hi_3, sum_hi_3);
                        sumv_0_3 = __lasx_xvmadd_w(sumv_0_3, sum_lo_3, vscales_0);
                        sumv_0_3 = __lasx_xvmadd_w(sumv_0_3, sum_hi_3, vscales_2);
                    }
                    {
                        __m256i sum_lo_0 = __lasx_xvldi(0);
                        __m256i sum_lo_1 = __lasx_xvldi(0);
                        __m256i sum_lo_2 = __lasx_xvldi(0);
                        __m256i sum_lo_3 = __lasx_xvldi(0);
                        __m256i sum_hi_0 = __lasx_xvldi(0);
                        __m256i sum_hi_1 = __lasx_xvldi(0);
                        __m256i sum_hi_2 = __lasx_xvldi(0);
                        __m256i sum_hi_3 = __lasx_xvldi(0);
#    pragma GCC unroll 2
                        for (int ik = 0; ik < 4; ik++) {
                            const int8_t * a_k   = a_ptr[l].qs + sb * 256 + ik * 32;
                            const __m256i  a_lo  = __lasx_xvld(a_k, 0);
                            const __m256i  a_hi  = __lasx_xvld(a_k, 128);
                            const __m256i  vx    = __lasx_xvld(b_ptr[l].qs + sb * 256 + ik * 64, 32);
                            const __m256i  vx_lo = __lasx_xvandi_b(vx, 0x0f);
                            const __m256i  vx_hi = __lasx_xvsrli_b(vx, 4);
                            {
                                const __m256i vy_lo = __lasx_xvreplve0_d(a_lo);
                                const __m256i vy_hi = __lasx_xvreplve0_d(a_hi);
                                sum_lo_0            = __lasx_xvmaddwev_h_b(sum_lo_0, vx_lo, vy_lo);
                                sum_lo_0            = __lasx_xvmaddwod_h_b(sum_lo_0, vx_lo, vy_lo);
                                sum_hi_0            = __lasx_xvmaddwev_h_b(sum_hi_0, vx_hi, vy_hi);
                                sum_hi_0            = __lasx_xvmaddwod_h_b(sum_hi_0, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0x55);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0x55);
                                sum_lo_1            = __lasx_xvmaddwev_h_b(sum_lo_1, vx_lo, vy_lo);
                                sum_lo_1            = __lasx_xvmaddwod_h_b(sum_lo_1, vx_lo, vy_lo);
                                sum_hi_1            = __lasx_xvmaddwev_h_b(sum_hi_1, vx_hi, vy_hi);
                                sum_hi_1            = __lasx_xvmaddwod_h_b(sum_hi_1, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0xaa);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0xaa);
                                sum_lo_2            = __lasx_xvmaddwev_h_b(sum_lo_2, vx_lo, vy_lo);
                                sum_lo_2            = __lasx_xvmaddwod_h_b(sum_lo_2, vx_lo, vy_lo);
                                sum_hi_2            = __lasx_xvmaddwev_h_b(sum_hi_2, vx_hi, vy_hi);
                                sum_hi_2            = __lasx_xvmaddwod_h_b(sum_hi_2, vx_hi, vy_hi);
                            }
                            {
                                const __m256i vy_lo = __lasx_xvpermi_d(a_lo, 0xff);
                                const __m256i vy_hi = __lasx_xvpermi_d(a_hi, 0xff);
                                sum_lo_3            = __lasx_xvmaddwev_h_b(sum_lo_3, vx_lo, vy_lo);
                                sum_lo_3            = __lasx_xvmaddwod_h_b(sum_lo_3, vx_lo, vy_lo);
                                sum_hi_3            = __lasx_xvmaddwev_h_b(sum_hi_3, vx_hi, vy_hi);
                                sum_hi_3            = __lasx_xvmaddwod_h_b(sum_hi_3, vx_hi, vy_hi);
                            }
                        }
                        sum_lo_0 = __lasx_xvhaddw_w_h(sum_lo_0, sum_lo_0);
                        sum_hi_0 = __lasx_xvhaddw_w_h(sum_hi_0, sum_hi_0);
                        sumv_1_0 = __lasx_xvmadd_w(sumv_1_0, sum_lo_0, vscales_1);
                        sumv_1_0 = __lasx_xvmadd_w(sumv_1_0, sum_hi_0, vscales_3);
                        sum_lo_1 = __lasx_xvhaddw_w_h(sum_lo_1, sum_lo_1);
                        sum_hi_1 = __lasx_xvhaddw_w_h(sum_hi_1, sum_hi_1);
                        sumv_1_1 = __lasx_xvmadd_w(sumv_1_1, sum_lo_1, vscales_1);
                        sumv_1_1 = __lasx_xvmadd_w(sumv_1_1, sum_hi_1, vscales_3);
                        sum_lo_2 = __lasx_xvhaddw_w_h(sum_lo_2, sum_lo_2);
                        sum_hi_2 = __lasx_xvhaddw_w_h(sum_hi_2, sum_hi_2);
                        sumv_1_2 = __lasx_xvmadd_w(sumv_1_2, sum_lo_2, vscales_1);
                        sumv_1_2 = __lasx_xvmadd_w(sumv_1_2, sum_hi_2, vscales_3);
                        sum_lo_3 = __lasx_xvhaddw_w_h(sum_lo_3, sum_lo_3);
                        sum_hi_3 = __lasx_xvhaddw_w_h(sum_hi_3, sum_hi_3);
                        sumv_1_3 = __lasx_xvmadd_w(sumv_1_3, sum_lo_3, vscales_1);
                        sumv_1_3 = __lasx_xvmadd_w(sumv_1_3, sum_hi_3, vscales_3);
                    }
                }
                {
                    __m256  a_d  = (__m256) __lasx_xvldrepl_w(a_ptr[l].d, 0);
                    __m256i even = __lasx_xvpickev_w(sumv_1_0, sumv_0_0);
                    __m256i odd  = __lasx_xvpickod_w(sumv_1_0, sumv_0_0);

                    sumv_0_0 = __lasx_xvpermi_d(__lasx_xvadd_w(even, odd), 0xd8);

                    const __m256 ab_d = __lasx_xvfmul_s(a_d, b_d);
                    sumvf[0]          = __lasx_xvfmadd_s(__lasx_xvffint_s_w(sumv_0_0), ab_d, sumvf[0]);
                }
                {
                    __m256  a_d  = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 1, 0);
                    __m256i even = __lasx_xvpickev_w(sumv_1_1, sumv_0_1);
                    __m256i odd  = __lasx_xvpickod_w(sumv_1_1, sumv_0_1);

                    sumv_0_1 = __lasx_xvpermi_d(__lasx_xvadd_w(even, odd), 0xd8);

                    const __m256 ab_d = __lasx_xvfmul_s(a_d, b_d);
                    sumvf[1]          = __lasx_xvfmadd_s(__lasx_xvffint_s_w(sumv_0_1), ab_d, sumvf[1]);
                }
                {
                    __m256  a_d  = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 2, 0);
                    __m256i even = __lasx_xvpickev_w(sumv_1_2, sumv_0_2);
                    __m256i odd  = __lasx_xvpickod_w(sumv_1_2, sumv_0_2);

                    sumv_0_2 = __lasx_xvpermi_d(__lasx_xvadd_w(even, odd), 0xd8);

                    const __m256 ab_d = __lasx_xvfmul_s(a_d, b_d);
                    sumvf[2]          = __lasx_xvfmadd_s(__lasx_xvffint_s_w(sumv_0_2), ab_d, sumvf[2]);
                }
                {
                    __m256  a_d  = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 3, 0);
                    __m256i even = __lasx_xvpickev_w(sumv_1_3, sumv_0_3);
                    __m256i odd  = __lasx_xvpickod_w(sumv_1_3, sumv_0_3);

                    sumv_0_3 = __lasx_xvpermi_d(__lasx_xvadd_w(even, odd), 0xd8);

                    const __m256 ab_d = __lasx_xvfmul_s(a_d, b_d);
                    sumvf[3]          = __lasx_xvfmadd_s(__lasx_xvffint_s_w(sumv_0_3), ab_d, sumvf[3]);
                }
                __m256i bias[4];
                for (int i = 0; i < 4; i++) {
                    bias[i] = __lasx_xvldi(0);
                }
                {
                    {
                        __m256i vbsums = __lasx_xvld(a_ptr[l].bsums, 0);
                        vbsums         = __lasx_xvhaddw_w_h(vbsums, vbsums);

                        const __m256i bsum_0 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 0));
                        const __m256i bsum_1 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 1));
                        const __m256i bsum_2 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 2));
                        const __m256i bsum_3 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 3));
                        const __m256i bsum_4 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 4));
                        const __m256i bsum_5 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 5));
                        const __m256i bsum_6 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 6));
                        const __m256i bsum_7 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 7));

                        __m256i mins_0_1 = __lasx_xvld(utmp, 8);
                        __m256i mins_0   = __lasx_vext2xv_w_b(mins_0_1);
                        __m256i mins_1   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_0_1, mins_0_1, 0x03));

                        bias[0] = __lasx_xvmadd_w(bias[0], mins_0, bsum_0);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_0, bsum_2);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_0, bsum_4);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_0, bsum_6);
                        bias[0] = __lasx_xvmadd_w(bias[0], mins_1, bsum_1);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_1, bsum_3);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_1, bsum_5);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_1, bsum_7);
                    }
                    {
                        __m256i vbsums = __lasx_xvld(a_ptr[l].bsums, 32);
                        vbsums         = __lasx_xvhaddw_w_h(vbsums, vbsums);

                        const __m256i bsum_0 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 0));
                        const __m256i bsum_1 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 1));
                        const __m256i bsum_2 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 2));
                        const __m256i bsum_3 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 3));
                        const __m256i bsum_4 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 4));
                        const __m256i bsum_5 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 5));
                        const __m256i bsum_6 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 6));
                        const __m256i bsum_7 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 7));

                        __m256i mins_0_1 = __lasx_xvld(utmp, 40);
                        __m256i mins_0   = __lasx_vext2xv_w_b(mins_0_1);
                        __m256i mins_1   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_0_1, mins_0_1, 0x03));

                        bias[0] = __lasx_xvmadd_w(bias[0], mins_0, bsum_0);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_0, bsum_2);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_0, bsum_4);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_0, bsum_6);
                        bias[0] = __lasx_xvmadd_w(bias[0], mins_1, bsum_1);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_1, bsum_3);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_1, bsum_5);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_1, bsum_7);
                    }
                    {
                        __m256i vbsums = __lasx_xvld(a_ptr[l].bsums, 64);
                        vbsums         = __lasx_xvhaddw_w_h(vbsums, vbsums);

                        const __m256i bsum_0 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 0));
                        const __m256i bsum_1 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 1));
                        const __m256i bsum_2 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 2));
                        const __m256i bsum_3 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 3));
                        const __m256i bsum_4 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 4));
                        const __m256i bsum_5 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 5));
                        const __m256i bsum_6 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 6));
                        const __m256i bsum_7 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 7));

                        __m256i mins_0_1 = __lasx_xvld(utmp, 72);
                        __m256i mins_0   = __lasx_vext2xv_w_b(mins_0_1);
                        __m256i mins_1   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_0_1, mins_0_1, 0x03));

                        bias[0] = __lasx_xvmadd_w(bias[0], mins_0, bsum_0);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_0, bsum_2);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_0, bsum_4);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_0, bsum_6);
                        bias[0] = __lasx_xvmadd_w(bias[0], mins_1, bsum_1);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_1, bsum_3);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_1, bsum_5);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_1, bsum_7);
                    }
                    {
                        __m256i vbsums = __lasx_xvld(a_ptr[l].bsums, 96);
                        vbsums         = __lasx_xvhaddw_w_h(vbsums, vbsums);

                        const __m256i bsum_0 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 0));
                        const __m256i bsum_1 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 1));
                        const __m256i bsum_2 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 2));
                        const __m256i bsum_3 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 3));
                        const __m256i bsum_4 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 4));
                        const __m256i bsum_5 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 5));
                        const __m256i bsum_6 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 6));
                        const __m256i bsum_7 = __lasx_xvreplgr2vr_w(__lasx_xvpickve2gr_w(vbsums, 7));

                        __m256i mins_0_1 = __lasx_xvpermi_d(__lasx_xvld(utmp, 96), 0xf5);
                        __m256i mins_0   = __lasx_vext2xv_w_b(mins_0_1);
                        __m256i mins_1   = __lasx_vext2xv_w_b(__lasx_xvpermi_q(mins_0_1, mins_0_1, 0x03));

                        bias[0] = __lasx_xvmadd_w(bias[0], mins_0, bsum_0);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_0, bsum_2);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_0, bsum_4);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_0, bsum_6);
                        bias[0] = __lasx_xvmadd_w(bias[0], mins_1, bsum_1);
                        bias[1] = __lasx_xvmadd_w(bias[1], mins_1, bsum_3);
                        bias[2] = __lasx_xvmadd_w(bias[2], mins_1, bsum_5);
                        bias[3] = __lasx_xvmadd_w(bias[3], mins_1, bsum_7);
                    }
                    __m256 b_dmin = (__m256) __lasx_xvld(b_ptr[l].dmin, 0);
                    b_dmin        = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(b_dmin, 0x10));
                    __m256 a_d    = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 0, 0);
                    sumvf[0] = __lasx_xvfnmsub_s(__lasx_xvfmul_s(b_dmin, __lasx_xvffint_s_w(bias[0])), a_d, sumvf[0]);
                    a_d      = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 1, 0);
                    sumvf[1] = __lasx_xvfnmsub_s(__lasx_xvfmul_s(b_dmin, __lasx_xvffint_s_w(bias[1])), a_d, sumvf[1]);
                    a_d      = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 2, 0);
                    sumvf[2] = __lasx_xvfnmsub_s(__lasx_xvfmul_s(b_dmin, __lasx_xvffint_s_w(bias[2])), a_d, sumvf[2]);
                    a_d      = (__m256) __lasx_xvldrepl_w(a_ptr[l].d + 3, 0);
                    sumvf[3] = __lasx_xvfnmsub_s(__lasx_xvfmul_s(b_dmin, __lasx_xvffint_s_w(bias[3])), a_d, sumvf[3]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lasx_xvst((__m256i) sumvf[m], &s[(y * 4 + m) * bs + x * ncols_interleaved], 0);
            }
        }
    }
#elif defined(__loongarch_sx)
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     ncols_interleaved = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + x * nb;
            alignas(16) __m128   sumvf_lo[4];
            alignas(16) __m128   sumvf_hi[4];
            for (int m = 0; m < 4; m++) {
                sumvf_lo[m] = (__m128) __lsx_vldi(0);
                sumvf_hi[m] = (__m128) __lsx_vldi(0);
            }
            for (int l = 0; l < nb; l++) {
                // Half 0: columns 0..3
                {
                    __m128i sumv_lo[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
#    pragma GCC unroll 1
                    for (int sb = 0; sb < 4; sb++) {
                        const uint8_t * sc_p = b_ptr[l].scales + sb * 24;
                        lsx_gemm_q4_K_half(
                            a_ptr[l].qs + sb * 256, b_ptr[l].qs + sb * 256,
                            [&](__m128i & sc_ev_03, __m128i & sc_od_03) {
                                sc_ev_03 = __lsx_vsllwil_w_h(__lsx_vsllwil_h_b(__lsx_vandi_b(__lsx_vldrepl_w(sc_p, 0), 0x3f), 0), 0);
                                sc_od_03 = __lsx_vsllwil_w_h(__lsx_vsllwil_h_b(__lsx_vandi_b(__lsx_vldrepl_w(sc_p, 12), 0x3f), 0), 0);
                            },
                            sumv_lo);
                    }
                    const __m128 b_d_lo = __lsx_vfcvtl_s_h(__lsx_vld(b_ptr[l].d, 0));
                    for (int m = 0; m < 4; m++) {
                        const __m128 a_d = (__m128) __lsx_vldrepl_w(a_ptr[l].d + m, 0);
                        sumvf_lo[m]      = __lsx_vfmadd_s(__lsx_vffint_s_w(sumv_lo[m]), __lsx_vfmul_s(a_d, b_d_lo), sumvf_lo[m]);
                    }
                }
                __asm__("" : "+m"(sumvf_lo));

                // Half 1: columns 4..7
                {
                    __m128i sumv_hi[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
#    pragma GCC unroll 1
                    for (int sb = 0; sb < 4; sb++) {
                        const uint8_t * sc_p = b_ptr[l].scales + sb * 24;
                        lsx_gemm_q4_K_half(
                            a_ptr[l].qs + sb * 256, b_ptr[l].qs + sb * 256 + 32,
                            [&](__m128i & sc_ev_47, __m128i & sc_od_47) {
                                const __m128i w0 = __lsx_vldrepl_w(sc_p, 0);
                                const __m128i w2 = __lsx_vldrepl_w(sc_p, 8);
                                const __m128i w3 = __lsx_vldrepl_w(sc_p, 12);
                                const __m128i w5 = __lsx_vldrepl_w(sc_p, 20);
                                sc_ev_47         = __lsx_vsllwil_w_h(
                                    __lsx_vsllwil_h_b(__lsx_vor_v(__lsx_vandi_b(w2, 0x0f), __lsx_vandi_b(__lsx_vsrli_b(w0, 2), 0x30)), 0), 0);
                                sc_od_47 = __lsx_vsllwil_w_h(
                                    __lsx_vsllwil_h_b(__lsx_vor_v(__lsx_vandi_b(w5, 0x0f), __lsx_vandi_b(__lsx_vsrli_b(w3, 2), 0x30)), 0), 0);
                            },
                            sumv_hi);
                    }
                    const __m128 b_d_hi = __lsx_vfcvth_s_h(__lsx_vld(b_ptr[l].d, 0));
                    for (int m = 0; m < 4; m++) {
                        const __m128 a_d = (__m128) __lsx_vldrepl_w(a_ptr[l].d + m, 0);
                        sumvf_hi[m]      = __lsx_vfmadd_s(__lsx_vffint_s_w(sumv_hi[m]), __lsx_vfmul_s(a_d, b_d_hi), sumvf_hi[m]);
                    }
                }
                __asm__("" : "+m"(sumvf_hi));

                __m128i bias_lo[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                __m128i bias_hi[4] = { __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0), __lsx_vldi(0) };
                for (int sb_pair = 0; sb_pair < 4; sb_pair++) {
                    __m128i sc_b, mn_b;
                    lsx_decode_q4_K_scales_pair(b_ptr[l].scales + sb_pair * 24, sc_b, mn_b);
                    const __m128i mn_ev16   = __lsx_vsllwil_h_b(mn_b, 0);
                    const __m128i mn_od16   = __lsx_vexth_h_b(mn_b);
                    const __m128i m_pair_03 = __lsx_vilvl_h(mn_od16, mn_ev16);
                    const __m128i m_pair_47 = __lsx_vilvh_h(mn_od16, mn_ev16);

                    const __m128i v0     = __lsx_vld(a_ptr[l].bsums + sb_pair * 16, 0);
                    const __m128i v1     = __lsx_vld(a_ptr[l].bsums + sb_pair * 16, 16);
                    const __m128i bs_all = __lsx_vadd_h(__lsx_vpickev_h(v1, v0), __lsx_vpickod_h(v1, v0));
                    const __m128i bs_m[4] = {
                        __lsx_vreplvei_w(bs_all, 0), __lsx_vreplvei_w(bs_all, 1),
                        __lsx_vreplvei_w(bs_all, 2), __lsx_vreplvei_w(bs_all, 3),
                    };
                    for (int m = 0; m < 4; m++) {
                        bias_lo[m] = __lsx_vmaddwev_w_h(bias_lo[m], m_pair_03, bs_m[m]);
                        bias_lo[m] = __lsx_vmaddwod_w_h(bias_lo[m], m_pair_03, bs_m[m]);
                        bias_hi[m] = __lsx_vmaddwev_w_h(bias_hi[m], m_pair_47, bs_m[m]);
                        bias_hi[m] = __lsx_vmaddwod_w_h(bias_hi[m], m_pair_47, bs_m[m]);
                    }
                }
                const __m128i b_dmin_raw = __lsx_vld(b_ptr[l].dmin, 0);
                const __m128  b_dmin_lo  = __lsx_vfcvtl_s_h(b_dmin_raw);
                const __m128  b_dmin_hi  = __lsx_vfcvth_s_h(b_dmin_raw);
                for (int m = 0; m < 4; m++) {
                    const __m128 a_d = (__m128) __lsx_vldrepl_w(a_ptr[l].d + m, 0);
                    sumvf_lo[m]      = __lsx_vfnmsub_s(__lsx_vfmul_s(b_dmin_lo, __lsx_vffint_s_w(bias_lo[m])), a_d, sumvf_lo[m]);
                    sumvf_hi[m]      = __lsx_vfnmsub_s(__lsx_vfmul_s(b_dmin_hi, __lsx_vffint_s_w(bias_hi[m])), a_d, sumvf_hi[m]);
                }
            }
            for (int m = 0; m < 4; m++) {
                __lsx_vst(sumvf_lo[m], &s[(y * 4 + m) * bs + x * ncols_interleaved + 0], 0);
                __lsx_vst(sumvf_hi[m], &s[(y * 4 + m) * bs + x * ncols_interleaved + 4], 0);
            }
        }
    }
#else
    ggml_gemm_q4_K_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}
