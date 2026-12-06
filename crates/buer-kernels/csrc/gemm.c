// Packed single-precision GEMM for AArch64 NEON.
// C[M,N] = alpha * A[M,K] * B[K,N] + beta * C, row-major.
// B is packed once into 8-column panels; each call handles a row range and a panel range,
// so the Rust side can split work over threads without sharing mutable state.
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

#define NR 8
#define MR 8

static inline float a_at(const float *A, int lda, int transA, int i, int k) {
    return transA ? A[(size_t)k * lda + i] : A[(size_t)i * lda + k];
}

void buer_pack_b(int K, int N, const float *B, int ldb, int transB, float *out) {
    int panels = (N + NR - 1) / NR;
    for (int p = 0; p < panels; p++) {
        float *dst = out + (size_t)p * K * NR;
        int j0 = p * NR;
        int w = N - j0 < NR ? N - j0 : NR;
        if (!transB && w == NR) {
            for (int k = 0; k < K; k++) {
                vst1q_f32(dst + k * NR, vld1q_f32(B + (size_t)k * ldb + j0));
                vst1q_f32(dst + k * NR + 4, vld1q_f32(B + (size_t)k * ldb + j0 + 4));
            }
            continue;
        }
        for (int k = 0; k < K; k++) {
            for (int jj = 0; jj < NR; jj++) {
                float v = 0.f;
                if (jj < w) v = transB ? B[(size_t)(j0 + jj) * ldb + k] : B[(size_t)k * ldb + j0 + jj];
                dst[k * NR + jj] = v;
            }
        }
    }
}

static void pack_a(int rows, int K, const float *A, int lda, int transA, float *dst) {
    if (!transA && rows == MR) {
        for (int k = 0; k < K; k++)
            for (int i = 0; i < MR; i++) dst[k * MR + i] = A[(size_t)i * lda + k];
        return;
    }
    for (int k = 0; k < K; k++)
        for (int i = 0; i < MR; i++) dst[k * MR + i] = i < rows ? a_at(A, lda, transA, i, k) : 0.f;
}

static inline void kernel_8x8(int K, const float *ap, const float *bp, float32x4_t acc[16]) {
    for (int i = 0; i < 16; i++) acc[i] = vdupq_n_f32(0.f);
    for (int k = 0; k < K; k++) {
        float32x4_t a0 = vld1q_f32(ap), a1 = vld1q_f32(ap + 4);
        float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4);
        acc[0] = vfmaq_laneq_f32(acc[0], b0, a0, 0);  acc[1] = vfmaq_laneq_f32(acc[1], b1, a0, 0);
        acc[2] = vfmaq_laneq_f32(acc[2], b0, a0, 1);  acc[3] = vfmaq_laneq_f32(acc[3], b1, a0, 1);
        acc[4] = vfmaq_laneq_f32(acc[4], b0, a0, 2);  acc[5] = vfmaq_laneq_f32(acc[5], b1, a0, 2);
        acc[6] = vfmaq_laneq_f32(acc[6], b0, a0, 3);  acc[7] = vfmaq_laneq_f32(acc[7], b1, a0, 3);
        acc[8] = vfmaq_laneq_f32(acc[8], b0, a1, 0);  acc[9] = vfmaq_laneq_f32(acc[9], b1, a1, 0);
        acc[10] = vfmaq_laneq_f32(acc[10], b0, a1, 1); acc[11] = vfmaq_laneq_f32(acc[11], b1, a1, 1);
        acc[12] = vfmaq_laneq_f32(acc[12], b0, a1, 2); acc[13] = vfmaq_laneq_f32(acc[13], b1, a1, 2);
        acc[14] = vfmaq_laneq_f32(acc[14], b0, a1, 3); acc[15] = vfmaq_laneq_f32(acc[15], b1, a1, 3);
        ap += MR; bp += NR;
    }
}

// Rows [0, M) of A/C (caller offsets the pointers), panels [p0, p1) of packed B.
// Returns 0 on success, -1 if scratch allocation failed.
int buer_gemm_packed(int M, int N, int K, const float *A, int lda, int transA,
                     const float *Bp, int p0, int p1, float *C, int ldc, float alpha, float beta) {
    float *ap = (float *)malloc(sizeof(float) * (size_t)MR * (K > 0 ? K : 1));
    if (!ap) return -1;
    float out[MR * NR];
    for (int i0 = 0; i0 < M; i0 += MR) {
        int rows = M - i0 < MR ? M - i0 : MR;
        const float *Ai = transA ? A + i0 : A + (size_t)i0 * lda;
        pack_a(rows, K, Ai, lda, transA, ap);
        for (int p = p0; p < p1; p++) {
            int j0 = p * NR;
            int cols = N - j0 < NR ? N - j0 : NR;
            float32x4_t acc[16];
            kernel_8x8(K, ap, Bp + (size_t)p * K * NR, acc);
            for (int i = 0; i < MR; i++) {
                vst1q_f32(out + i * NR, acc[2 * i]);
                vst1q_f32(out + i * NR + 4, acc[2 * i + 1]);
            }
            for (int i = 0; i < rows; i++) {
                float *c = C + (size_t)(i0 + i) * ldc + j0;
                if (beta == 0.f) {
                    for (int j = 0; j < cols; j++) c[j] = alpha * out[i * NR + j];
                } else {
                    for (int j = 0; j < cols; j++) c[j] = alpha * out[i * NR + j] + beta * c[j];
                }
            }
        }
    }
    free(ap);
    return 0;
}
