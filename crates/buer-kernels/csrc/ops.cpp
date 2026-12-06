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

void buer_softmax(int n, const float *x, float *out, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const float *xr = x + (size_t)r * n;
        float *o = out + (size_t)r * n;
        float mx = -INFINITY;
        for (int i = 0; i < n; i++) mx = xr[i] > mx ? xr[i] : mx;
        double sum = 0.0;
        for (int i = 0; i < n; i++) { float e = std::exp(xr[i] - mx); o[i] = e; sum += e; }
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < n; i++) o[i] *= inv;
    }
}

enum Unary { ERF = 0, EXP = 1, TANH = 2, SIN = 3, COS = 4, SOFTPLUS = 5, RELU = 6, RECIP = 7, NEG = 8, SQRT = 9, GELU = 10, SIGMOID = 11, LOG = 12, ABS = 13 };

void buer_unary(int op, size_t n, const float *x, float *out) {
    switch (op) {
    case ERF: for (size_t i = 0; i < n; i++) out[i] = std::erf(x[i]); break;
    case EXP: for (size_t i = 0; i < n; i++) out[i] = std::exp(x[i]); break;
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
