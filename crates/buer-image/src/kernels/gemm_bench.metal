// Benchmark-only GEMM probes: element types and the relaxed-precision flag at the production tiling.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GArgs { uint M, N, K; };

template <typename TI, typename TO, bool RELAX, int BM, int BN, int SG>
kernel void gprobe(device const TI* X [[buffer(0)]], device const TI* W [[buffer(1)]], device TO* Y [[buffer(2)]],
                   constant GArgs& a [[buffer(3)]], uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]]) {
  constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, RELAX, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SG>> op;
  uint id = tgp.y * ntg.x + tgp.x, per = 4 * ntg.x, g = id / per, first = g * 4, gs = min(4u, ntg.y - first);
  uint mt = first + (id % per) % gs, nt = (id % per) / gs;
  tensor<device TI, dextents<int, 2>, tensor_inline> tX((device TI*)X, dextents<int, 2>(a.K, a.M));
  tensor<device TI, dextents<int, 2>, tensor_inline> tW((device TI*)W, dextents<int, 2>(a.K, a.N));
  tensor<device TO, dextents<int, 2>, tensor_inline> tY(Y, dextents<int, 2>(a.N, a.M));
  auto sX = tX.slice(0, mt * BM);
  auto sW = tW.slice(0, nt * BN);
  auto sY = tY.slice(nt * BN, mt * BM);
  op.run(sX, sW, sY);
}
#define P(NAME, TI, TO, R, BM, BN, SG) template [[host_name(NAME)]] kernel void gprobe<TI, TO, R, BM, BN, SG>(device const TI*, device const TI*, device TO*, constant GArgs&, uint2, uint2);
P("p_bf16", bfloat, float, false, 64, 128, 4)
P("p_bf16_relax", bfloat, float, true, 64, 128, 4)
P("p_bf16_out16", bfloat, bfloat, false, 64, 128, 4)
P("p_f16_relax", half, float, true, 64, 128, 4)
P("p_f16_out16", half, half, true, 64, 128, 4)
P("p_i8", int8_t, int32_t, false, 64, 128, 4)
P("p_i8_128", int8_t, int32_t, false, 128, 128, 8)
P("p_i8_128x64", int8_t, int32_t, false, 128, 64, 4)
P("p_i8_64x256", int8_t, int32_t, false, 64, 256, 8)
P("p_i8_128x128_4", int8_t, int32_t, false, 128, 128, 4)
P("p_i8_64x128_2", int8_t, int32_t, false, 64, 128, 2)
P("p_i8_32x128_2", int8_t, int32_t, false, 32, 128, 2)

template <typename TA, typename TB, typename TO, int BM, int BN, int SG>
kernel void gprobe2(device const TA* X [[buffer(0)]], device const TB* W [[buffer(1)]], device TO* Y [[buffer(2)]],
                    constant GArgs& a [[buffer(3)]], uint2 tgp [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]]) {
  constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SG>> op;
  uint id = tgp.y * ntg.x + tgp.x, per = 4 * ntg.x, g = id / per, first = g * 4, gs = min(4u, ntg.y - first);
  uint mt = first + (id % per) % gs, nt = (id % per) / gs;
  tensor<device TA, dextents<int, 2>, tensor_inline> tX((device TA*)X, dextents<int, 2>(a.K, a.M));
  tensor<device TB, dextents<int, 2>, tensor_inline> tW((device TB*)W, dextents<int, 2>(a.K, a.N));
  tensor<device TO, dextents<int, 2>, tensor_inline> tY(Y, dextents<int, 2>(a.N, a.M));
  auto sX = tX.slice(0, mt * BM);
  auto sW = tW.slice(0, nt * BN);
  auto sY = tY.slice(nt * BN, mt * BM);
  op.run(sX, sW, sY);
}
#define P2(NAME, TA, TB, TO, BM, BN, SG) template [[host_name(NAME)]] kernel void gprobe2<TA, TB, TO, BM, BN, SG>(device const TA*, device const TB*, device TO*, constant GArgs&, uint2, uint2);
P2("p_bf16_i8w", bfloat, int8_t, float, 64, 128, 4)
P2("p_f16_i8w", half, int8_t, float, 64, 128, 4)
P2("p_i8_bf16w", int8_t, bfloat, float, 64, 128, 4)
