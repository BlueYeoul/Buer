// VAE decoder kernels. Activations are pixel-major rows of C channels (bf16) over a zero-padded
// (H+2) x (W+2) grid, with `guard` spare rows before and after, so a 3x3 tap is a constant row
// offset and a convolution is 9 accumulated GEMMs on the matrix units (implicit GEMM).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct ConvArgs {
  uint P;        // padded pixels (H+2)*(W+2)
  uint Wp, H, W; // padded width, interior size
  uint cin, cout;
  uint guard;    // rows before pixel 0 in X (and after the last)
  uint taps;     // 9 (3x3) or 1 (1x1)
  uint has_res;  // add R (same layout as Y) in the epilogue
};

constant constexpr int CBM = 64, CBN = 128;

template <typename TO>
kernel void conv(device const bfloat* X [[buffer(0)]], device const bfloat* Wt [[buffer(1)]], device TO* Y [[buffer(2)]],
                 device const float* bias [[buffer(3)]], device const bfloat* R [[buffer(4)]], constant ConvArgs& a [[buffer(5)]],
                 uint2 tgp [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(CBM, CBN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const uint r0 = tgp.y * CBM, n0 = tgp.x * CBN;
  const uint rows = a.P + 2 * a.guard;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tX((device bfloat*)X, dextents<int, 2>(a.cin, rows), array<int, 2>({1, (int)a.cin}));
  auto sX0 = tX.slice(0, 0);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tW0((device bfloat*)Wt, dextents<int, 2>(a.cin, a.cout), array<int, 2>({1, (int)a.cin}));
  auto sW0 = tW0.slice(0, n0);
  auto c = op.get_destination_cooperative_tensor<decltype(sX0), decltype(sW0), float>();
#pragma unroll
  for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
  for (uint t = 0; t < a.taps; ++t) {
    int off = a.taps == 1 ? 0 : (int(t / 3) - 1) * int(a.Wp) + (int(t % 3) - 1);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW((device bfloat*)Wt + (ulong)t * a.cout * a.cin, dextents<int, 2>(a.cin, a.cout), array<int, 2>({1, (int)a.cin}));
    auto sX = tX.slice(0, int(a.guard + r0) + off);
    auto sW = tW.slice(0, n0);
    op.run(sX, sW, c);
  }
#pragma unroll
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    auto idx = c.get_multidimensional_index(i);
    uint r = r0 + idx[1], n = n0 + idx[0];
    if (r >= a.P || n >= a.cout) continue;
    uint y = r / a.Wp, x = r % a.Wp;
    bool border = y == 0 || x == 0 || y > a.H || x > a.W;
    float v = border ? 0.0f : c[i] + bias[n];
    ulong o = (ulong)(a.guard + r) * a.cout + n;
    if (a.has_res && !border) v += float(R[o]);
    Y[o] = TO(v);
  }
}
template [[host_name("conv_bf16")]] kernel void conv<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, device const float*, device const bfloat*, constant ConvArgs&, uint2);
template [[host_name("conv_f32")]] kernel void conv<float>(device const bfloat*, device const bfloat*, device float*, device const float*, device const bfloat*, constant ConvArgs&, uint2);

struct VNormArgs { uint P, Wp, H, W, C, guard, silu; };

// Per pixel: x / max(|x|, 1e-12) * sqrt(C) * gamma, then SiLU. Border pixels stay zero.
kernel void vnorm(device const bfloat* X [[buffer(0)]], device const float* gamma [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                  constant VNormArgs& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  if (r >= a.P) return;
  device const bfloat* x = X + (ulong)(a.guard + r) * a.C;
  device bfloat* y = Y + (ulong)(a.guard + r) * a.C;
  uint py = r / a.Wp, px = r % a.Wp;
  if (py == 0 || px == 0 || py > a.H || px > a.W) {
    for (uint i = tid; i < a.C; i += nt) y[i] = 0;
    return;
  }
  float ss = 0;
  for (uint i = tid; i < a.C; i += nt) { float v = float(x[i]); ss += v * v; }
  ss = simd_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0;
  for (uint i = 0; i < (nt + 31) / 32; ++i) tot += red[i];
  float inv = 1.0f / max(sqrt(tot), 1e-12f);
  float sc = sqrt(float(a.C));
  for (uint i = tid; i < a.C; i += nt) {
    float v = float(bfloat(float(x[i]) * inv)) * sc * gamma[i];
    v = float(bfloat(v));
    if (a.silu) v = v / (1.0f + exp(-v));
    y[i] = bfloat(v);
  }
}

struct UpArgs { uint H, W, C, gin, gout; };  // input interior H x W; output 2H x 2W

// Nearest 2x upsample from one padded grid to another (output borders zeroed).
kernel void upsample2x(device const bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant UpArgs& a [[buffer(2)]],
                       uint3 gid [[thread_position_in_grid]]) {
  uint c = gid.x * 4, ox = gid.y, oy = gid.z;   // padded output coordinates
  uint Wo = 2 * a.W + 2, Ho = 2 * a.H + 2;
  if (c >= a.C || ox >= Wo || oy >= Ho) return;
  device bfloat* y = Y + (ulong)(a.gout + oy * Wo + ox) * a.C + c;
  bool border = oy == 0 || ox == 0 || oy > 2 * a.H || ox > 2 * a.W;
  uint iy = (oy - 1) / 2 + 1, ix = (ox - 1) / 2 + 1;
  device const bfloat* x = X + (ulong)(a.gin + iy * (a.W + 2) + ix) * a.C + c;
  for (uint k = 0; k < 4 && c + k < a.C; ++k) y[k] = border ? bfloat(0) : x[k];
}

struct RepadArgs { uint H, W, C, guard, to_padded; uint ldc; };

// Interior pixels between the padded grid and a compact [H*W, ldc] matrix (first C columns).
kernel void repad(device bfloat* Pd [[buffer(0)]], device bfloat* Cm [[buffer(1)]], constant RepadArgs& a [[buffer(2)]],
                  uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, p = gid.y;
  if (c >= a.C || p >= a.H * a.W) return;
  uint y = p / a.W + 1, x = p % a.W + 1;
  ulong pi = (ulong)(a.guard + y * (a.W + 2) + x) * a.C + c, ci = (ulong)p * a.ldc + c;
  if (a.to_padded) Pd[pi] = Cm[ci]; else Cm[ci] = Pd[pi];
}

struct SoftArgs { uint R, N, ld; float scale; };

// P (bf16) = softmax(scale * S) over each row of S (f32).
kernel void softmax_rows(device const float* S [[buffer(0)]], device bfloat* P [[buffer(1)]], constant SoftArgs& a [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device const float* s = S + (ulong)r * a.ld;
  float mx = -INFINITY;
  for (uint i = tid; i < a.N; i += nt) mx = max(mx, s[i] * a.scale);
  mx = simd_max(mx);
  if ((tid & 31) == 0) red[tid >> 5] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = -INFINITY;
  for (uint i = 0; i < (nt + 31) / 32; ++i) mx = max(mx, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = tid; i < a.N; i += nt) sum += exp(s[i] * a.scale - mx);
  sum = simd_sum(sum);
  if ((tid & 31) == 0) red[tid >> 5] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint i = 0; i < (nt + 31) / 32; ++i) sum += red[i];
  float inv = 1.0f / sum;
  device bfloat* p = P + (ulong)r * a.ld;
  for (uint i = tid; i < a.N; i += nt) p[i] = bfloat(exp(s[i] * a.scale - mx) * inv);
}

struct TrArgs { uint R, C, ldx, ldy; };

// Y[c, r] = X[r, c], 32x32 tiles through threadgroup memory.
kernel void transpose_bf16(device const bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant TrArgs& a [[buffer(2)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint2 lt [[thread_position_in_threadgroup]]) {
  threadgroup bfloat t[32][33];
  uint r0 = tg.y * 32, c0 = tg.x * 32;
  for (uint k = lt.y; k < 32; k += 8) {
    uint r = r0 + k, c = c0 + lt.x;
    t[k][lt.x] = (r < a.R && c < a.C) ? X[(ulong)r * a.ldx + c] : bfloat(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = lt.y; k < 32; k += 8) {
    uint c = c0 + k, r = r0 + lt.x;
    if (c < a.C && r < a.R) Y[(ulong)c * a.ldy + r] = t[lt.x][k];
  }
}

// Wan 2.2 / Qwen-Image 2.1 "DupUp" shortcut for the first frame: repeat input channels, then
// fold (t, sy, sx) groups into space, keeping temporal slot ft-1. Output interior only.
struct DupArgs { uint H, W, Cin, Cout, gin, gout, ft, rep; };
kernel void dupup(device const bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant DupArgs& a [[buffer(2)]],
                  uint3 gid [[thread_position_in_grid]]) {
  uint oc = gid.x, ox = gid.y, oy = gid.z;   // interior output coordinates
  if (oc >= a.Cout || ox >= 2 * a.W || oy >= 2 * a.H) return;
  uint sy = oy & 1, sx = ox & 1;
  uint src = (((oc * a.ft + a.ft - 1) * 2 + sy) * 2 + sx) / a.rep;
  uint Wo = 2 * a.W + 2;
  Y[(ulong)(a.gout + (oy + 1) * Wo + ox + 1) * a.Cout + oc] = X[(ulong)(a.gin + (oy / 2 + 1) * (a.W + 2) + ox / 2 + 1) * a.Cin + src];
}

struct PickArgs { uint H, W, cin, cout, gy, gx, go, ft, stride; };

// The encoder's down-block epilogue onto an output grid of H x W interior pixels:
//   stride 2: O = Y[2y+1, 2x+1] (a stride-2 "ZeroPad right/bottom + 3x3" conv taken from the
//             same-padded full-resolution conv Y) + AvgDown3D(X): the 2x2 mean of X's channel
//             o (ft 1) or, with a temporal factor of 2, of channel o/2 for odd o and 0 for even o
//             (the zero frame padded in front).
//   stride 1: O = Y + X.
kernel void down_pick(device const bfloat* Y [[buffer(0)]], device const bfloat* X [[buffer(1)]], device bfloat* O [[buffer(2)]],
                      constant PickArgs& a [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
  uint c = gid.x, ox = gid.y, oy = gid.z;  // padded output coordinates
  uint Wo = a.W + 2, Ho = a.H + 2;
  if (c >= a.cout || ox >= Wo || oy >= Ho) return;
  device bfloat* o = O + (ulong)(a.go + oy * Wo + ox) * a.cout + c;
  if (oy == 0 || ox == 0 || oy > a.H || ox > a.W) { *o = bfloat(0); return; }
  uint iy = oy - 1, ix = ox - 1;
  if (a.stride == 1) {
    ulong i = (ulong)(a.gy + oy * Wo + ox);
    *o = bfloat(float(Y[i * a.cout + c]) + float(X[(ulong)(a.gx + oy * Wo + ox) * a.cin + c]));
    return;
  }
  uint Wi = 2 * a.W + 2;
  float y = float(Y[(ulong)(a.gy + (2 * iy + 2) * Wi + (2 * ix + 2)) * a.cout + c]);
  float s = 0;
  bool zero = a.ft == 2 && (c % 2 == 0);
  if (!zero) {
    uint ci = a.ft == 2 ? c / 2 : c;
    for (uint dy = 0; dy < 2; ++dy)
      for (uint dx = 0; dx < 2; ++dx)
        s += float(X[(ulong)(a.gx + (2 * iy + 1 + dy) * Wi + (2 * ix + 1 + dx)) * a.cin + ci]);
    s = float(bfloat(s * 0.25f));
  }
  *o = bfloat(y + s);
}
