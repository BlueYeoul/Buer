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
