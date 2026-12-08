// Flash attention on the tensor units. Q/K/V/O are token-major ([L, heads*128], as the
// projections write them); head h reads kv head h / (H / Hkv) (grouped-query attention).
// Per threadgroup: 64 queries of one head. Per 64-key block: S = Q K^T on the matrix units,
// online softmax in threadgroup memory (2 threads per row), O += P V on the matrix units with
// O kept in registers (a cooperative tensor) and rescaled per row.
// Optional fused output gate: O *= sigmoid(G) (Krea 2's attention gate).
//
// Measured on M5 Pro (32 heads x 4160 keys, no GQA): ~17 TFLOPS with 32x128 tiles. Larger query
// tiles, longer key blocks, 8 simdgroups, a barrier-free per-simdgroup variant with register
// softmax (reduce_rows), and even a matmul-only probe with no softmax at all all land at or
// below that: the two short MPP matmuls per key block are the limit, not the softmax.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct AttnArgs {
  uint Lq, Lk, H, Hkv;
  uint ldq, ldk, ldv, ldo, ldg;
  float scale;   // 1/sqrt(d), applied to S before softmax
  uint gate;     // 1: multiply the output by sigmoid(G)
  uint causal;   // 1: query i sees keys 0..=qoff+i
  uint bq, bk, bo; // per-batch element strides (grid z = batch), for Q/G, K/V and O
  uint qoff;       // causal: query i sits at key position qoff + i
};

constant constexpr int BKV = 64, HD = 128;

// TQ queries per threadgroup, TK keys per block, SG simdgroups; TPR = threads per softmax row.
template <int TQ, int TK, int SG>
kernel void attn_t(device const bfloat* Q [[buffer(0)]], device const bfloat* K [[buffer(1)]],
                   device const bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],
                   device const bfloat* G [[buffer(4)]], constant AttnArgs& a [[buffer(5)]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NT = SG * 32, TPR = NT / TQ, CPT = TK / TPR;
  threadgroup float Ss[TQ * TK];
  threadgroup bfloat Ps[TQ * TK];
  threadgroup float mrow[TQ], lrow[TQ], alpha[TQ];

  const uint h = tgp.y, q0 = tgp.x * TQ, hk = h / (a.H / a.Hkv);
  Q += (ulong)tgp.z * a.bq; G += (ulong)tgp.z * a.bq; K += (ulong)tgp.z * a.bk; V += (ulong)tgp.z * a.bk; O += (ulong)tgp.z * a.bo;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ((device bfloat*)Q + h * HD, dextents<int, 2>(HD, a.Lq), array<int, 2>({1, (int)a.ldq}));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK((device bfloat*)K + hk * HD, dextents<int, 2>(HD, a.Lk), array<int, 2>({1, (int)a.ldk}));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tV((device bfloat*)V + hk * HD, dextents<int, 2>(HD, a.Lk), array<int, 2>({1, (int)a.ldv}));
  tensor<threadgroup float, extents<int, TK, TQ>, tensor_inline> tS(Ss, extents<int, TK, TQ>());
  tensor<threadgroup bfloat, extents<int, TK, TQ>, tensor_inline> tP(Ps, extents<int, TK, TQ>());

  constexpr auto d1 = matmul2d_descriptor(TQ, TK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2 = matmul2d_descriptor(TQ, HD, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<SG>> op1;
  matmul2d<d2, execution_simdgroups<SG>> op2;

  auto sQ = tQ.slice(0, q0);
  auto sK0 = tK.slice(0, 0);
  auto sV0 = tV.slice(0, 0);
  auto cO = op2.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0;
  if (tid < TQ) { mrow[tid] = -INFINITY; lrow[tid] = 0; }

  const float sc = a.scale * 1.4426950408889634f;
  const uint row = tid / TPR, c0 = (tid % TPR) * CPT;
  const uint kend = a.causal ? min(a.Lk, a.qoff + q0 + TQ) : a.Lk;
  for (uint k0 = 0; k0 < kend; k0 += TK) {
    auto sK = tK.slice(0, k0);
    auto cS = op1.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
    op1.run(sQ, sK, cS);
    cS.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v[CPT];
    float mx = -INFINITY;
    const bool edge = k0 + TK > a.Lk || a.causal;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      v[c] = Ss[row * TK + c0 + c] * sc;
      if (edge && (k0 + c0 + c >= a.Lk || (a.causal && k0 + c0 + c > a.qoff + q0 + row))) v[c] = -INFINITY;
      mx = max(mx, v[c]);
    }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) mx = max(mx, simd_shuffle_xor(mx, o));
    const float m_old = mrow[row];
    const float m_new = max(m_old, mx);
    float sum = 0;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      float p = (v[c] == -INFINITY) ? 0.0f : fast::exp2(v[c] - m_new);
      Ps[row * TK + c0 + c] = bfloat(p);
      sum += p;
    }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) sum += simd_shuffle_xor(sum, o);
    if (tid % TPR == 0) {
      float al = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
      alpha[row] = al;
      lrow[row] = lrow[row] * al + sum;
      mrow[row] = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
      if (cO.is_valid_element(i)) cO[i] *= alpha[cO.get_multidimensional_index(i)[1]];
    auto sV = tV.slice(0, k0);
    op2.run(tP, sV, cO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    auto idx = cO.get_multidimensional_index(i);
    uint r = idx[1], c = idx[0], q = q0 + r;
    if (q >= a.Lq) continue;
    float val = cO[i] / lrow[r];
    if (a.gate) {
      float g = float(G[(ulong)q * a.ldg + h * HD + c]);
      val *= 1.0f / (1.0f + fast::exp(-g));
    }
    O[(ulong)q * a.ldo + h * HD + c] = bfloat(val);
  }
}
#define ATTNT(A, B, C) template [[host_name("attn_" #A "_" #B "_" #C)]] kernel void attn_t<A, B, C>(device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, device const bfloat*, constant AttnArgs&, uint3, uint);
ATTNT(32, 128, 4)
ATTNT(64, 64, 4)
