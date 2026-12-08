// Elementwise and normalization kernels. One threadgroup per row for the row-wise ops.
#include <metal_stdlib>
using namespace metal;

template <typename T> inline float ld(device const T* p, ulong i) { return float(p[i]); }

inline float block_sum(float v, threadgroup float* red, uint tid, uint nt) {
  v = simd_sum(v);
  if ((tid & 31) == 0) red[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (uint i = 0; i < (nt + 31) / 32; ++i) s += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

struct NormArgs {
  uint D, ldx, ldy;
  float eps;
  uint wplus;   // 1: the weight is zero-centered (1 + w)
  uint mod;     // 1: y = norm(x) * (1 + scale) + shift, with scale/shift f32 vectors of D; 2: scale only
  uint layer;   // 1: LayerNorm without affine (mean removed, weight ignored); 2: LayerNorm with weight w and bias `shift`
};

// y (bf16) = rmsnorm(x) [* (1+scale) + shift]. x is f32 (the residual stream) or bf16.
template <typename TX>
kernel void rmsnorm(device const TX* x [[buffer(0)]], device const float* w [[buffer(1)]], device bfloat* y [[buffer(2)]],
                    device const float* scale [[buffer(3)]], device const float* shift [[buffer(4)]], constant NormArgs& a [[buffer(5)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device const TX* xr = x + (ulong)row * a.ldx;
  float mu = 0;
  if (a.layer) {
    float s = 0;
    for (uint i = tid; i < a.D; i += nt) s += float(xr[i]);
    mu = block_sum(s, red, tid, nt) / a.D;
  }
  float ss = 0;
  for (uint i = tid; i < a.D; i += nt) { float v = float(xr[i]) - mu; ss += v * v; }
  float r = rsqrt(block_sum(ss, red, tid, nt) / a.D + a.eps);
  device bfloat* yr = y + (ulong)row * a.ldy;
  for (uint i = tid; i < a.D; i += nt) {
    float wv = a.layer == 1 ? 1.0f : (a.wplus ? w[i] + 1.0f : w[i]);
    float v = (float(xr[i]) - mu) * r * wv;
    if (a.layer == 2) v += shift[i];
    else if (a.mod == 1) v = float(bfloat(v)) * (1.0f + scale[i]) + shift[i];
    else if (a.mod == 2) v = float(bfloat(v)) * (1.0f + scale[i]);
    yr[i] = bfloat(v);
  }
}
template [[host_name("rmsnorm_f32")]] kernel void rmsnorm<float>(device const float*, device const float*, device bfloat*, device const float*, device const float*, constant NormArgs&, uint, uint, uint);
template [[host_name("rmsnorm_bf16")]] kernel void rmsnorm<bfloat>(device const bfloat*, device const float*, device bfloat*, device const float*, device const float*, constant NormArgs&, uint, uint, uint);

struct QKArgs {
  uint L, ld;        // tokens, row stride of the qkv buffer (elements)
  uint nq, nk;       // heads normalized with wq (first nq heads) then with wk (next nk heads)
  float eps;
  uint wplus;
  uint rope;         // 1: apply rotary with cos/sin tables [L, 64] (one value per pair)
  uint interleaved;  // 1: pairs (2j, 2j+1); 0: halves (j, j+64)
};

// In place over the q and k columns of a token-major qkv buffer: per-head RMSNorm, then RoPE.
// One simdgroup per (token, head): 32 lanes x 4 dims.
kernel void qk_norm_rope(device bfloat* qkv [[buffer(0)]], device const float* wq [[buffer(1)]], device const float* wk [[buffer(2)]],
                         device const float* cs [[buffer(3)]], device const float* sn [[buffer(4)]], constant QKArgs& a [[buffer(5)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = gid.y, h = gid.x * 4 + sg;
  if (t >= a.L || h >= a.nq + a.nk) return;
  device bfloat* p = qkv + (ulong)t * a.ld + h * 128;
  device const float* w = h < a.nq ? wq : wk;
  float v[4];
  if (a.interleaved) { for (uint i = 0; i < 4; ++i) v[i] = float(p[lane * 4 + i]); }
  else { v[0] = float(p[lane * 2]); v[1] = float(p[lane * 2 + 1]); v[2] = float(p[64 + lane * 2]); v[3] = float(p[64 + lane * 2 + 1]); }
  float ss = simd_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
  float r = rsqrt(ss / 128.0f + a.eps);
  uint idx[4];
  if (a.interleaved) { for (uint i = 0; i < 4; ++i) idx[i] = lane * 4 + i; }
  else { idx[0] = lane * 2; idx[1] = lane * 2 + 1; idx[2] = 64 + lane * 2; idx[3] = 64 + lane * 2 + 1; }
  for (uint i = 0; i < 4; ++i) { float wv = a.wplus ? w[idx[i]] + 1.0f : w[idx[i]]; v[i] = float(bfloat(v[i] * r * wv)); }
  if (a.rope) {
    device const float* c = cs + (ulong)t * 64; device const float* s = sn + (ulong)t * 64;
    if (a.interleaved) {
      for (uint k = 0; k < 2; ++k) {
        uint j = lane * 2 + k; float x0 = v[2 * k], x1 = v[2 * k + 1];
        v[2 * k] = x0 * c[j] - x1 * s[j]; v[2 * k + 1] = x1 * c[j] + x0 * s[j];
      }
    } else {
      for (uint k = 0; k < 2; ++k) {
        uint j = lane * 2 + k; float x0 = v[k], x1 = v[2 + k];
        v[k] = x0 * c[j] - x1 * s[j]; v[2 + k] = x1 * c[j] + x0 * s[j];
      }
    }
  }
  for (uint i = 0; i < 4; ++i) p[idx[i]] = bfloat(v[i]);
}

struct RowArgs { uint L, D, ldx, ldy, ldz; };

// y = silu(g) * u, where g and u are column blocks of one buffer row: [g | u].
kernel void silu_mul(device const bfloat* gu [[buffer(0)]], device bfloat* y [[buffer(1)]], constant RowArgs& a [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x * 4, t = gid.y;
  if (i >= a.D || t >= a.L) return;
  device const bfloat* g = gu + (ulong)t * a.ldx;
  for (uint k = 0; k < 4 && i + k < a.D; ++k) {
    float gv = float(g[i + k]), uv = float(g[a.D + i + k]);
    gv = float(bfloat(gv / (1.0f + fast::exp(-gv))));
    y[(ulong)t * a.ldy + i + k] = bfloat(gv * uv);
  }
}

// x (f32 residual) += gate[D] * y. gate may be null-equivalent (gate_on = 0 -> 1).
struct ResArgs { uint L, D, ldx, ldy; uint gate_on; };
template <typename TY>
kernel void gated_residual(device float* x [[buffer(0)]], device const TY* y [[buffer(1)]], device const float* gate [[buffer(2)]],
                           constant ResArgs& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x * 4, t = gid.y;
  if (i >= a.D || t >= a.L) return;
  for (uint k = 0; k < 4 && i + k < a.D; ++k) {
    float g = a.gate_on ? gate[i + k] : 1.0f;
    float yv = float(bfloat(float(y[(ulong)t * a.ldy + i + k])));
    x[(ulong)t * a.ldx + i + k] += g * yv;
  }
}
template [[host_name("gated_residual_bf16")]] kernel void gated_residual<bfloat>(device float*, device const bfloat*, device const float*, constant ResArgs&, uint2);
template [[host_name("gated_residual_f32")]] kernel void gated_residual<float>(device float*, device const float*, device const float*, constant ResArgs&, uint2);

// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
inline float erf_as(float x) {
  float s = sign(x), t = 1.0f / (1.0f + 0.3275911f * abs(x));
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
  return s * y;
}
// y = act(x + bias): act 0 none, 1 gelu_tanh, 2 silu, 3 gelu (erf). x f32 (GEMM output), y bf16 or f32.
struct BiasArgs { uint L, D, ldx, ldy; uint act; uint has_bias; };
inline float act_fn(float v, uint act) {
  if (act == 1) { float u = 0.7978845608028654f * (v + 0.044715f * v * v * v); return 0.5f * v * (1.0f + precise::tanh(u)); }
  if (act == 2) return v / (1.0f + exp(-v));
  if (act == 3) return 0.5f * v * (1.0f + erf_as(v * 0.7071067811865476f));
  return v;
}
template <typename TY>
kernel void bias_act(device const float* x [[buffer(0)]], device const float* b [[buffer(1)]], device TY* y [[buffer(2)]],
                     constant BiasArgs& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x, t = gid.y;
  if (i >= a.D || t >= a.L) return;
  float v = x[(ulong)t * a.ldx + i] + (a.has_bias ? b[i] : 0.0f);
  y[(ulong)t * a.ldy + i] = TY(act_fn(v, a.act));
}
template [[host_name("bias_act_bf16")]] kernel void bias_act<bfloat>(device const float*, device const float*, device bfloat*, constant BiasArgs&, uint2);
template [[host_name("bias_act_f32")]] kernel void bias_act<float>(device const float*, device const float*, device float*, constant BiasArgs&, uint2);

// Copy rows (with strides), converting type: f32 -> bf16, bf16 -> f32, bf16 -> bf16.
struct CopyArgs { uint L, D, ldx, ldy; };
template <typename TX, typename TY>
kernel void copy2d(device const TX* x [[buffer(0)]], device TY* y [[buffer(1)]], constant CopyArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.D || gid.y >= a.L) return;
  y[(ulong)gid.y * a.ldy + gid.x] = TY(float(x[(ulong)gid.y * a.ldx + gid.x]));
}
template [[host_name("copy_f32_bf16")]] kernel void copy2d<float, bfloat>(device const float*, device bfloat*, constant CopyArgs&, uint2);
template [[host_name("copy_bf16_f32")]] kernel void copy2d<bfloat, float>(device const bfloat*, device float*, constant CopyArgs&, uint2);
template [[host_name("copy_bf16_bf16")]] kernel void copy2d<bfloat, bfloat>(device const bfloat*, device bfloat*, constant CopyArgs&, uint2);
template [[host_name("copy_f32_f32")]] kernel void copy2d<float, float>(device const float*, device float*, constant CopyArgs&, uint2);

// ---- fused row kernels for the int8 DiT path (one threadgroup of up to 1024 threads per row;
// each thread keeps its slice of the row in registers, so the row is read once).

inline float block_max(float v, threadgroup float* red, uint tid, uint nt) {
  v = simd_max(v);
  if ((tid & 31) == 0) red[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (uint i = 0; i < (nt + 31) / 32; ++i) s = max(s, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

struct FuseArgs {
  uint D, ldx, ldy, ldo;
  float eps;
  uint res;  // 1: x += gate * y first (x is written back)
  uint q8;   // 1: output int8 with a per-row scale (absmax / 127); 0: bf16
};

constant constexpr int FVPT = 8;

// x [+= gate*y]; out = LayerNorm(x) (no affine) * (1 + scale), bf16-rounded like the pipeline,
// then optionally quantized for the next int8 linear.
kernel void res_ln(device float* x [[buffer(0)]], device const bfloat* y [[buffer(1)]], device const float* gate [[buffer(2)]],
                   device const float* scale [[buffer(3)]], device bfloat* ob [[buffer(4)]], device int8_t* oq [[buffer(5)]],
                   device float* sx [[buffer(6)]], constant FuseArgs& a [[buffer(7)]],
                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device float* xr = x + (ulong)row * a.ldx;
  device const bfloat* yr = y + (ulong)row * a.ldy;
  float v[FVPT];
  float s = 0;
#pragma unroll
  for (int j = 0; j < FVPT; ++j) {
    uint i = tid + j * nt;
    v[j] = 0;
    if (i < a.D) {
      float t = xr[i];
      if (a.res) { t += gate[i] * float(yr[i]); xr[i] = t; }
      v[j] = t;
      s += t;
    }
  }
  const float mu = block_sum(s, red, tid, nt) / a.D;
  float ss = 0;
#pragma unroll
  for (int j = 0; j < FVPT; ++j) if (tid + j * nt < a.D) { float d = v[j] - mu; ss += d * d; }
  const float r = rsqrt(block_sum(ss, red, tid, nt) / a.D + a.eps);
  float m = 0;
#pragma unroll
  for (int j = 0; j < FVPT; ++j) {
    uint i = tid + j * nt;
    if (i < a.D) {
      float n = float(bfloat(float(bfloat((v[j] - mu) * r)) * (1.0f + scale[i])));
      v[j] = n;
      m = max(m, abs(n));
    }
  }
  if (!a.q8) {
#pragma unroll
    for (int j = 0; j < FVPT; ++j) { uint i = tid + j * nt; if (i < a.D) ob[(ulong)row * a.ldo + i] = bfloat(v[j]); }
    return;
  }
  m = block_max(m, red, tid, nt);
  const float sc = m > 0 ? m / 127.0f : 1.0f, inv = 1.0f / sc;
#pragma unroll
  for (int j = 0; j < FVPT; ++j) { uint i = tid + j * nt; if (i < a.D) oq[(ulong)row * a.ldo + i] = int8_t(clamp(rint(v[j] * inv), -127.0f, 127.0f)); }
  if (tid == 0) sx[row] = sc;
}

struct SQArgs { uint D, ldx, ldo; uint q8; };
constant constexpr int SVPT = 16;

// out = silu(g) * u over [g | u] rows (bf16-rounded like the pipeline), optionally int8-quantized.
kernel void silu_mul_q(device const bfloat* gu [[buffer(0)]], device bfloat* ob [[buffer(1)]], device int8_t* oq [[buffer(2)]],
                       device float* sx [[buffer(3)]], constant SQArgs& a [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device const bfloat* g = gu + (ulong)row * a.ldx;
  float v[SVPT];
  float m = 0;
#pragma unroll
  for (int j = 0; j < SVPT; ++j) {
    uint i = tid + j * nt;
    v[j] = 0;
    if (i < a.D) {
      float gv = float(g[i]), uv = float(g[a.D + i]);
      gv = float(bfloat(gv / (1.0f + fast::exp(-gv))));
      float n = float(bfloat(gv * uv));
      v[j] = n;
      m = max(m, abs(n));
    }
  }
  if (!a.q8) {
#pragma unroll
    for (int j = 0; j < SVPT; ++j) { uint i = tid + j * nt; if (i < a.D) ob[(ulong)row * a.ldo + i] = bfloat(v[j]); }
    return;
  }
  m = block_max(m, red, tid, nt);
  const float sc = m > 0 ? m / 127.0f : 1.0f, inv = 1.0f / sc;
#pragma unroll
  for (int j = 0; j < SVPT; ++j) { uint i = tid + j * nt; if (i < a.D) oq[(ulong)row * a.ldo + i] = int8_t(clamp(rint(v[j] * inv), -127.0f, 127.0f)); }
  if (tid == 0) sx[row] = sc;
}

struct RopeHalfArgs { uint L, ld, heads, stride, nh; };

// In place over `heads` heads (each `stride` elements apart) of a token-major bf16 buffer:
// rotate_half RoPE on the first 2*nh dims, pairs (j, j + nh), angle table [L, nh].
kernel void rope_half(device bfloat* x [[buffer(0)]], device const float* cs [[buffer(1)]], device const float* sn [[buffer(2)]],
                      constant RopeHalfArgs& a [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
  uint j = gid.x, h = gid.y, t = gid.z;
  if (j >= a.nh || h >= a.heads || t >= a.L) return;
  device bfloat* p = x + (ulong)t * a.ld + h * a.stride;
  float c = cs[(ulong)t * a.nh + j], s = sn[(ulong)t * a.nh + j];
  float x1 = float(p[j]), x2 = float(p[j + a.nh]);
  p[j] = bfloat(x1 * c - x2 * s);
  p[j + a.nh] = bfloat(x2 * c + x1 * s);
}
