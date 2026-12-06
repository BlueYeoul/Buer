// Row-wise and channel-wise kernels used by the graph executor.
// Every function works on a caller-chosen range so the Rust side can parallelise safely.
#include <arm_neon.h>
#include <cmath>
#include <cstddef>

extern "C" {

// out[c, t] = bias[c] + sum_k w[c, k] * x[c, t*stride + k*dil], channels [c0, c1).
void buer_depthwise_conv1d(int L, int K, int dil, int stride, int Lout,
                           const float *x, const float *w, const float *bias,
                           float *out, int c0, int c1) {
    for (int c = c0; c < c1; c++) {
        const float *xc = x + (size_t)c * L;
        const float *wc = w + (size_t)c * K;
        float *oc = out + (size_t)c * Lout;
        float b = bias ? bias[c] : 0.f;
        if (stride == 1) {
            int t = 0;
            for (; t + 4 <= Lout; t += 4) {
                float32x4_t acc = vdupq_n_f32(b);
                for (int k = 0; k < K; k++) acc = vfmaq_n_f32(acc, vld1q_f32(xc + t + k * dil), wc[k]);
                vst1q_f32(oc + t, acc);
            }
            for (; t < Lout; t++) {
                float acc = b;
                for (int k = 0; k < K; k++) acc += wc[k] * xc[t + k * dil];
                oc[t] = acc;
            }
        } else {
            for (int t = 0; t < Lout; t++) {
                float acc = b;
                for (int k = 0; k < K; k++) acc += wc[k] * xc[t * stride + k * dil];
                oc[t] = acc;
            }
        }
    }
}

// Normalise rows [r0, r1) of an (rows, n) matrix over the last axis.
void buer_layernorm(int n, const float *x, const float *gamma, const float *beta, float eps,
                    float *out, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const float *xr = x + (size_t)r * n;
        float *o = out + (size_t)r * n;
        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += xr[i];
        mean /= n;
        double var = 0.0;
        for (int i = 0; i < n; i++) { double d = xr[i] - mean; var += d * d; }
        var /= n;
        float inv = (float)(1.0 / std::sqrt(var + (double)eps));
        float m = (float)mean;
        for (int i = 0; i < n; i++) {
            float v = (xr[i] - m) * inv;
            if (gamma) v *= gamma[i];
            if (beta) v += beta[i];
            o[i] = v;
        }
    }
}

// exp(x) for four lanes: x = n·ln2 + r with |r| <= ln2/2 (two-constant reduction), a degree-6
// polynomial for e^r, then scaling by 2^n through the exponent bits. Max error about 1 ulp
// over the float range; inputs below -87.3 flush to 0, above 88.7 saturate to +inf.
static inline float32x4_t exp4(float32x4_t x) {
    const float32x4_t hi = vdupq_n_f32(88.7228f), lo = vdupq_n_f32(-87.3365f);
    uint32x4_t under = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_n_f32(x, n, 0.693359375f);
    r = vfmsq_n_f32(r, n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.0f / 720);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    // 2^n, split in two factors so n = 128 (x near 88.7) does not overflow the exponent field.
    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t h = vshrq_n_s32(ni, 1);
    float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(h, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vsubq_s32(ni, h), vdupq_n_s32(127)), 23));
    float32x4_t y = vmulq_f32(vmulq_f32(p, s1), s2);
    return vbslq_f32(under, vdupq_n_f32(0.f), y);
}

extern "C" void buer_exp(size_t n, const float *x, float *out) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, exp4(vld1q_f32(x + i)));
    for (; i < n; i++) out[i] = std::exp(x[i]);
}

// y[r] = dot(W[r, :], x) for rows [r0, r1) of a row-major weight in float16 (widened to
// float32 before the multiply, so results equal a float32 GEMV on the same weights).
void buer_gemv_f16(int K, const __fp16 *w, const float *x, float *y, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const __fp16 *wr = w + (size_t)r * K;
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            float16x8_t h0 = vld1q_f16(wr + k), h1 = vld1q_f16(wr + k + 8);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vld1q_f32(x + k));
            a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h0), vld1q_f32(x + k + 4));
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)), vld1q_f32(x + k + 8));
            a3 = vfmaq_f32(a3, vcvt_high_f32_f16(h1), vld1q_f32(x + k + 12));
        }
        float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; k < K; k++) acc += (float)wr[k] * x[k];
        y[r] = acc;
    }
}

void buer_gemv_f32(int K, const float *w, const float *x, float *y, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const float *wr = w + (size_t)r * K;
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(wr + k), vld1q_f32(x + k));
            a1 = vfmaq_f32(a1, vld1q_f32(wr + k + 4), vld1q_f32(x + k + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(wr + k + 8), vld1q_f32(x + k + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(wr + k + 12), vld1q_f32(x + k + 12));
        }
        float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; k < K; k++) acc += wr[k] * x[k];
        y[r] = acc;
    }
}

void buer_softmax(int n, const float *x, float *out, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const float *xr = x + (size_t)r * n;
        float *o = out + (size_t)r * n;
        float32x4_t m4 = vdupq_n_f32(-INFINITY);
        int i = 0;
        for (; i + 4 <= n; i += 4) m4 = vmaxq_f32(m4, vld1q_f32(xr + i));
        float mx = vmaxvq_f32(m4);
        for (; i < n; i++) mx = xr[i] > mx ? xr[i] : mx;
        if (mx == -INFINITY) {
            // Fully masked row: no probability mass anywhere.
            for (int j = 0; j < n; j++) o[j] = 0.f;
            continue;
        }
        float32x4_t s4 = vdupq_n_f32(0.f), vm = vdupq_n_f32(mx);
        for (i = 0; i + 4 <= n; i += 4) {
            float32x4_t e = exp4(vsubq_f32(vld1q_f32(xr + i), vm));
            vst1q_f32(o + i, e);
            s4 = vaddq_f32(s4, e);
        }
        double sum = vaddvq_f32(s4);
        for (; i < n; i++) { float e = std::exp(xr[i] - mx); o[i] = e; sum += e; }
        float32x4_t inv = vdupq_n_f32((float)(1.0 / sum));
        for (i = 0; i + 4 <= n; i += 4) vst1q_f32(o + i, vmulq_f32(vld1q_f32(o + i), inv));
        for (; i < n; i++) o[i] *= (float)(1.0 / sum);
    }
}

enum Unary { ERF = 0, EXP = 1, TANH = 2, SIN = 3, COS = 4, SOFTPLUS = 5, RELU = 6, RECIP = 7, NEG = 8, SQRT = 9, GELU = 10, SIGMOID = 11, LOG = 12, ABS = 13 };

void buer_unary(int op, size_t n, const float *x, float *out) {
    switch (op) {
    case ERF: for (size_t i = 0; i < n; i++) out[i] = std::erf(x[i]); break;
    case EXP: buer_exp(n, x, out); break;
    case TANH: for (size_t i = 0; i < n; i++) out[i] = std::tanh(x[i]); break;
    case SIN: for (size_t i = 0; i < n; i++) out[i] = std::sin(x[i]); break;
    case COS: for (size_t i = 0; i < n; i++) out[i] = std::cos(x[i]); break;
    case SOFTPLUS:
        for (size_t i = 0; i < n; i++) { float v = x[i]; out[i] = v > 20.f ? v : std::log1p(std::exp(v)); }
        break;
    case RELU: for (size_t i = 0; i < n; i++) out[i] = x[i] > 0.f ? x[i] : 0.f; break;
    case RECIP: for (size_t i = 0; i < n; i++) out[i] = 1.f / x[i]; break;
    case NEG: for (size_t i = 0; i < n; i++) out[i] = -x[i]; break;
    case SQRT: for (size_t i = 0; i < n; i++) out[i] = std::sqrt(x[i]); break;
    case GELU: for (size_t i = 0; i < n; i++) out[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * 0.70710678118654752f)); break;
    case SIGMOID: for (size_t i = 0; i < n; i++) out[i] = 1.f / (1.f + std::exp(-x[i])); break;
    case LOG: for (size_t i = 0; i < n; i++) out[i] = std::log(x[i]); break;
    case ABS: for (size_t i = 0; i < n; i++) out[i] = std::fabs(x[i]); break;
    }
}

}
