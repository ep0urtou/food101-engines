/* Single-image TinyNet-C. NHWC, output channels padded to 8. No libc or JS
 * imports. */
#include "plan.h"
#include <wasm_simd128.h>
typedef float vec __attribute__((vector_size(16)));
#define EXPORT(s) __attribute__((export_name(s)))
#define KERNEL __attribute__((noinline))
static float input[3 * 224 * 224], weights[NWEIGHTS], a[BASE], b[BASE],
    expanded[EXPANDED];
static float depth[DEPTH], padded[PADDED], pooled[CHANNELS], hidden[CHANNELS],
    gate[CHANNELS];
static float scores[104];

EXPORT("input") float *input_ptr(void) { return input; }
EXPORT("pooled") float *pooled_ptr(void) { return pooled; }
EXPORT("scores") float *scores_ptr(void) { return scores; }

static inline vec load(const float *p) { return (vec)wasm_v128_load(p); }
static inline void store(float *p, vec v) { wasm_v128_store(p, (v128_t)v); }
static inline vec splat(float x) { return (vec)wasm_f32x4_splat(x); }

/* exp(-x) by range reduction to [-log(2)/2,log(2)/2] and degree-7 polynomial.
 */
static inline vec sigmoid(vec x) {
  vec y = (vec)wasm_f32x4_pmin(splat(80), wasm_f32x4_pmax(splat(-80), -x));
  vec n = (vec)wasm_f32x4_nearest(y * splat(1.4426950408889634f));
  vec r = (y - n * splat(0.693359375f)) + n * splat(0.00021219444005469f);
  vec p = splat(1.f / 5040.f);
  p = p * r + splat(1.f / 720.f);
  p = p * r + splat(1.f / 120.f);
  p = p * r + splat(1.f / 24.f);
  p = p * r + splat(1.f / 6.f);
  p = p * r + splat(.5f);
  p = p * r + splat(1);
  p = p * r + splat(1);
  v128_t power = wasm_i32x4_shl(
      wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
  return splat(1) / (splat(1) + p * (vec)power);
}
static KERNEL void silu(float *x, int count) {
  for (int i = 0; i < count; i += 4) {
    vec z = load(x + i);
    store(x + i, z * sigmoid(z));
  }
}
/* Decode INT8 once at startup. The generated plan contains checked offsets and
 * shapes. */
static KERNEL void unpack(int src, int dst, int rows, int cols, int pitch,
                          int kind) {
  const signed char *q = (const signed char *)(payload + src);
  const float *scale =
      (const float *)(payload + src + ((rows * cols + 3) & ~3));
  float *out = weights + dst;
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < cols; c++) {
      int pos = kind == 0   ? (r / 8) * pitch * 8 + c * 8 + r % 8
                : kind == 1 ? c * pitch + r
                            : r * pitch + c;
      out[pos] = q[r * cols + c] * scale[r];
    }
  }
}
/* 4 spatial positions by 8 output channels. Position buffers have 3 guard rows.
 */
static KERNEL void pointwise(const float *restrict x, float *restrict dst,
                             int pixels, int in, int out,
                             const float *restrict w, const float *bias) {
  for (int p = 0; p < pixels; p += 4, x += 4 * in, dst += 4 * out) {
    for (int j = 0; j < out; j += 8) {
      const float *k = w + j * in;
      vec l0 = splat(0), h0 = splat(0);
      vec l1 = l0, h1 = h0, l2 = l0, h2 = h0, l3 = l0, h3 = h0;
      for (int i = 0; i < in; i++, k += 8) {
        vec u = load(k), v = load(k + 4);
        vec s = splat(x[i]);
        l0 += s * u;
        h0 += s * v;
        s = splat(x[in + i]);
        l1 += s * u;
        h1 += s * v;
        s = splat(x[2 * in + i]);
        l2 += s * u;
        h2 += s * v;
        s = splat(x[3 * in + i]);
        l3 += s * u;
        h3 += s * v;
      }
      vec u = load(bias + j), v = load(bias + j + 4);
      l0 += u;
      l1 += u;
      l2 += u;
      l3 += u;
      h0 += v;
      h1 += v;
      h2 += v;
      h3 += v;
      float *t = dst + j;
      store(t, l0);
      store(t + 4, h0);
      store(t + out, l1);
      store(t + out + 4, h1);
      store(t + 2 * out, l2);
      store(t + 2 * out + 4, h2);
      store(t + 3 * out, l3);
      store(t + 3 * out + 4, h3);
    }
  }
}
static KERNEL void patches(void) {
  // Input is NCHW. The stem uses stride two with one pixel of zero padding.
  float *d = expanded;
  for (int y = 0; y < 224; y += 2)
    for (int x = 0; x < 224; x += 2)
      for (int c = 0; c < 3; c++)
        for (int j = y - 1; j <= y + 1; j++)
          for (int i = x - 1; i <= x + 1; i++)
            *d++ = (i < 0 || j < 0) ? 0 : input[(c * 224 + j) * 224 + i];
}
static KERNEL void spatial(const float *src, int size, int channels, int kernel,
                           int stride, const float *w, const float *bias) {
  int pad = kernel / 2, pitch = (size + pad * 2) * channels;
  __builtin_memset(padded, 0, sizeof(float) * pitch * (size + 2 * pad));
  for (int i = 0; i < size; i++)
    __builtin_memcpy(padded + (i + pad) * pitch + pad * channels,
                     src + i * size * channels,
                     sizeof(float) * size * channels);
  float *d = depth;
  for (int y = 0; y < size; y += stride)
    for (int x = 0; x < size; x += stride) {
      for (int c = 0; c < channels; c += 8, d += 8) {
        vec l = splat(0), h = splat(0);
        const float *k = w + c;
        for (int i = 0; i < kernel; i++) {
          const float *row = padded + (y + i) * pitch + x * channels + c;
          for (int j = 0; j < kernel; j++, row += channels, k += channels) {
            l += load(row) * load(k);
            h += load(row + 4) * load(k + 4);
          }
        }
        store(d, l + load(bias + c));
        store(d + 4, h + load(bias + c + 4));
      }
    }
}
static KERNEL void pool(const float *x, int pixels, int channels) {
  // Sum adjacent 8-channel groups in short lanes to bound rounding error on
  // large maps.
  for (int c = 0; c < channels; c += 8) {
    vec total0 = splat(0), total1 = splat(0);
    for (int p = 0; p < pixels; p += 64) {
      vec l = splat(0), h = splat(0);
      int end = (p + 64 < pixels) ? p + 64 : pixels;
      for (int i = p; i < end; i++) {
        l += load(x + i * channels + c);
        h += load(x + i * channels + c + 4);
      }
      total0 += l;
      total1 += h;
    }
    store(pooled + c, total0 / splat(pixels));
    store(pooled + c + 4, total1 / splat(pixels));
  }
}
static KERNEL void dense(const float *x, float *dst, int in, int out,
                         const float *w, const float *bias) {
  for (int j = 0; j < out; j++, w += in) {
    vec s = splat(0);
    for (int i = 0; i < in; i += 4)
      s += load(w + i) * load(x + i);
    dst[j] = bias[j] + (s[0] + s[1]) + (s[2] + s[3]);
  }
}
static KERNEL void excite(int pixels, int channels, int reduced,
                          const float *w1, const float *b1, const float *w2,
                          const float *b2) {
  pool(depth, pixels, channels);
  dense(pooled, hidden, channels, reduced, w1, b1);
  silu(hidden, reduced);
  dense(hidden, gate, reduced, channels, w2, b2);
  for (int c = 0; c < channels; c += 4)
    store(gate + c, sigmoid(load(gate + c)));
  for (int p = 0; p < pixels; p++) {
    float *d = depth + p * channels;
    for (int c = 0; c < channels; c += 4)
      store(d + c, load(d + c) * load(gate + c));
  }
}
static KERNEL void residual(float *dst, const float *src, int count) {
  for (int i = 0; i < count; i += 4)
    store(dst + i, load(dst + i) + load(src + i));
}
#include "network.h"
