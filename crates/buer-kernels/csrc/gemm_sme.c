// SME2 single-precision GEMM: outer products accumulated in the ZA array.
// With a 512-bit streaming vector, each FMOPA adds a 16x16 outer product into one of
// four ZA tiles, so one 32x32 block of C uses all four tiles (2x2).
//
// Layout: B is packed into 32-column panels (per k: 32 consecutive values, zero padded),
// the same layout the NEON kernel reads with a panel width of 32. A rows are packed here
// into 32-row strips (per k: 32 consecutive values).
#include <arm_sme.h>
#include <stdlib.h>
#include <string.h>

#define PW 32

static void pack_a32(int rows, int K, const float *A, int lda, int transA, float *dst) {
    if (rows < PW) memset(dst, 0, sizeof(float) * (size_t)K * PW);
    if (transA) {
        for (int k = 0; k < K; k++) memcpy(dst + (size_t)k * PW, A + (size_t)k * lda, sizeof(float) * rows);
        return;
    }
    for (int i = 0; i < rows; i++) {
        const float *a = A + (size_t)i * lda;
        for (int k = 0; k < K; k++) dst[(size_t)k * PW + i] = a[k];
    }
}

// One 32x32 block (rows x cols valid) of C from packed A strip and packed B panel.
static void block32(int K, const float *ap, const float *bp, float *C, int ldc, int rows, int cols,
                    float alpha, float beta) __arm_streaming __arm_inout("za") {
    svbool_t all = svptrue_b32();
    svzero_za();
    int k = 0;
    for (; k + 1 < K; k += 2) {
        svfloat32x2_t a = svld1_f32_x2(svptrue_c32(), ap);
        svfloat32x2_t b = svld1_f32_x2(svptrue_c32(), bp);
        svfloat32x2_t a2 = svld1_f32_x2(svptrue_c32(), ap + PW);
        svfloat32x2_t b2 = svld1_f32_x2(svptrue_c32(), bp + PW);
        svmopa_za32_f32_m(0, all, all, svget2(a, 0), svget2(b, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a, 0), svget2(b, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a, 1), svget2(b, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a, 1), svget2(b, 1));
        svmopa_za32_f32_m(0, all, all, svget2(a2, 0), svget2(b2, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a2, 0), svget2(b2, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a2, 1), svget2(b2, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a2, 1), svget2(b2, 1));
        ap += 2 * PW;
        bp += 2 * PW;
    }
    for (; k < K; k++) {
        svfloat32x2_t a = svld1_f32_x2(svptrue_c32(), ap);
        svfloat32x2_t b = svld1_f32_x2(svptrue_c32(), bp);
        svmopa_za32_f32_m(0, all, all, svget2(a, 0), svget2(b, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a, 0), svget2(b, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a, 1), svget2(b, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a, 1), svget2(b, 1));
        ap += PW;
        bp += PW;
    }
    svbool_t c0 = svwhilelt_b32(0, cols), c1 = svwhilelt_b32(16, cols);
    svfloat32_t va = svdup_f32(alpha), vb = svdup_f32(beta);
    for (int r = 0; r < rows; r++) {
        // Tile pair (0,1) holds rows 0..15, tile pair (2,3) rows 16..31.
        int top = r < 16;
        uint32_t slice = (uint32_t)(r & 15);
        svfloat32_t lo = top ? svread_hor_za32_f32_m(svdup_f32(0), all, 0, slice) : svread_hor_za32_f32_m(svdup_f32(0), all, 2, slice);
        svfloat32_t hi = top ? svread_hor_za32_f32_m(svdup_f32(0), all, 1, slice) : svread_hor_za32_f32_m(svdup_f32(0), all, 3, slice);
        float *c = C + (size_t)r * ldc;
        if (beta == 0.f) {
            if (alpha != 1.f) { lo = svmul_f32_x(all, lo, va); hi = svmul_f32_x(all, hi, va); }
        } else {
            lo = svmla_f32_x(all, svmul_f32_x(all, svld1_f32(c0, c), vb), lo, va);
            hi = svmla_f32_x(all, svmul_f32_x(all, svld1_f32(c1, c + 16), vb), hi, va);
        }
        svst1_f32(c0, c, lo);
        svst1_f32(c1, c + 16, hi);
    }
}

__arm_locally_streaming __arm_new("za")
static void strip(int K, int N, const float *ap, const float *Bp, int p0, int p1, float *C, int ldc, int rows,
                  float alpha, float beta) {
    for (int p = p0; p < p1; p++) {
        int j0 = p * PW;
        int cols = N - j0 < PW ? N - j0 : PW;
        block32(K, ap, Bp + (size_t)p * K * PW, C + j0, ldc, rows, cols, alpha, beta);
    }
}

// Rows [0, M) of A/C (caller offsets the pointers), 32-wide panels [p0, p1) of packed B.
int buer_gemm_sme(int M, int N, int K, const float *A, int lda, int transA,
                  const float *Bp, int p0, int p1, float *C, int ldc, float alpha, float beta) {
    float *ap = (float *)malloc(sizeof(float) * (size_t)PW * (K > 0 ? K : 1));
    if (!ap) return -1;
    for (int i0 = 0; i0 < M; i0 += PW) {
        int rows = M - i0 < PW ? M - i0 : PW;
        pack_a32(rows, K, transA ? A + i0 : A + (size_t)i0 * lda, lda, transA, ap);
        strip(K, N, ap, Bp, p0, p1, C + (size_t)i0 * ldc, ldc, rows, alpha, beta);
    }
    free(ap);
    return 0;
}
