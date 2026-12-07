// Production GEMM on the M5 tensor units: Y[M,N] = X[M,K] * W[N,K]^T, bfloat inputs, float
// accumulation. 64x128 tiles, 4 simdgroups, grouped rasterization (4 M tiles share a W column
// sweep) for L2 reuse: ~32 TFLOPS on M5 Pro, the matrix units' peak.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { uint M, N, K; uint ldx, ldw, ldy; };

constant constexpr int GBM = 64, GBN = 128, GSG = 4, GGROUP = 4;

inline uint2 swizzle(uint2 tgp, uint2 ntg) {
  uint id = tgp.y * ntg.x + tgp.x;
  uint per = GGROUP * ntg.x;
  uint g = id / per, first = g * GGROUP;
  uint gs = min((uint)GGROUP, ntg.y - first);
  return uint2((id % per) / gs, first + (id % per) % gs);  // (n tile, m tile)
}

template <typename TO>
kernel void gemm(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                 device TO* Y [[buffer(2)]], constant GemmArgs& a [[buffer(3)]],
                 uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]]) {
  constexpr auto desc = matmul2d_descriptor(GBM, GBN, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<GSG>> op;
  uint2 t = swizzle(tgp, ntg);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tX((device bfloat*)X, dextents<int, 2>(a.K, a.M), array<int, 2>({1, (int)a.ldx}));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tW((device bfloat*)W, dextents<int, 2>(a.K, a.N), array<int, 2>({1, (int)a.ldw}));
  tensor<device TO, dextents<int, 2>, tensor_inline> tY(Y, dextents<int, 2>(a.N, a.M), array<int, 2>({1, (int)a.ldy}));
  auto sX = tX.slice(0, t.y * GBM);
  auto sW = tW.slice(0, t.x * GBN);
  auto sY = tY.slice(t.x * GBN, t.y * GBM);
  op.run(sX, sW, sY);
}

template [[host_name("gemm_f32")]] kernel void gemm<float>(device const bfloat*, device const bfloat*, device float*, constant GemmArgs&, uint2, uint2);
template [[host_name("gemm_bf16")]] kernel void gemm<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, constant GemmArgs&, uint2, uint2);

// ---- int8 path: y = (Xq · Wqᵀ) * sx[row] * sw[col], symmetric per-row (token) activation
// scales and per-output-channel weight scales. Runs on the int8 matrix rate (2x bf16).
struct GemmQArgs { uint M, N, K; uint ldx, ldw, ldy; };

template <typename TO>
kernel void gemm_q8(device const int8_t* X [[buffer(0)]], device const int8_t* W [[buffer(1)]], device TO* Y [[buffer(2)]],
                    device const float* sx [[buffer(3)]], device const float* sw [[buffer(4)]], constant GemmQArgs& a [[buffer(5)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]]) {
  constexpr auto desc = matmul2d_descriptor(GBM, GBN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<GSG>> op;
  uint2 t = swizzle(tgp, ntg);
  tensor<device int8_t, dextents<int, 2>, tensor_inline> tX((device int8_t*)X, dextents<int, 2>(a.K, a.M), array<int, 2>({1, (int)a.ldx}));
  tensor<device int8_t, dextents<int, 2>, tensor_inline> tW((device int8_t*)W, dextents<int, 2>(a.K, a.N), array<int, 2>({1, (int)a.ldw}));
  auto sX = tX.slice(0, t.y * GBM);
  auto sW = tW.slice(0, t.x * GBN);
  auto c = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), int32_t>();
  op.run(sX, sW, c);
  // Scale in registers into a cooperative tensor of the output type, then one cooperative
  // store (bounds-checked by the tensor's extents): much faster than scattered element writes.
  tensor<device TO, dextents<int, 2>, tensor_inline> tY(Y, dextents<int, 2>(a.N, a.M), array<int, 2>({1, (int)a.ldy}));
  auto o = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), TO>();
#pragma unroll
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    auto idx = c.get_multidimensional_index(i);
    uint r = min(t.y * GBM + idx[1], a.M - 1), n = min(t.x * GBN + idx[0], a.N - 1);
    o[i] = TO(float(c[i]) * sx[r] * sw[n]);
  }
  o.store(tY.slice(t.x * GBN, t.y * GBM));
}
template [[host_name("gemm_q8_f32")]] kernel void gemm_q8<float>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant GemmQArgs&, uint2, uint2);
template [[host_name("gemm_q8_bf16")]] kernel void gemm_q8<bfloat>(device const int8_t*, device const int8_t*, device bfloat*, device const float*, device const float*, constant GemmQArgs&, uint2, uint2);

// Rows of a bf16 matrix → int8 with one symmetric scale per row (absmax / 127).
struct QuantArgs { uint K, ldx, ldq; };
kernel void quant_rows(device const bfloat* X [[buffer(0)]], device int8_t* Q [[buffer(1)]], device float* S [[buffer(2)]],
                       constant QuantArgs& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device const bfloat* x = X + (ulong)r * a.ldx;
  float m = 0;
  for (uint i = tid; i < a.K; i += nt) m = max(m, abs(float(x[i])));
  m = simd_max(m);
  if ((tid & 31) == 0) red[tid >> 5] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = 0;
  for (uint i = 0; i < (nt + 31) / 32; ++i) m = max(m, red[i]);
  float s = m > 0 ? m / 127.0f : 1.0f, inv = 1.0f / s;
  device int8_t* q = Q + (ulong)r * a.ldq;
  for (uint i = tid; i < a.K; i += nt) q[i] = int8_t(clamp(rint(float(x[i]) * inv), -127.0f, 127.0f));
  if (tid == 0) S[r] = s;
}
