// vi: set expandtab shiftwidth=4 softtabstop=4:

/*
 * === UCSF ChimeraX Copyright ===
 * Copyright 2022-2025 Regents of the University of California. All rights
 * reserved. The ChimeraX application is provided pursuant to the ChimeraX
 * license agreement, which covers academic and commercial uses. For more
 * details, see <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
 *
 * This particular file is part of the ChimeraX library. You can also
 * redistribute and/or modify it under the terms of the GNU Lesser General
 * Public License version 2.1 as published by the Free Software Foundation.
 * For more details, see
 * <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
 *
 * THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
 * EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
 * LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
 * VERSION 2.1
 *
 * This notice must be embedded in or attached to all copies, including partial
 * copies, of the software or any revisions or derivations thereof.
 * === UCSF ChimeraX Copyright ===
 */

// ----------------------------------------------------------------------------
// High-performance, bit-packed Flying Edges isosurface extraction.
// Based on Schroeder, Maynard, Geveci (2015) "Flying Edges: A High-Performance
// Scalable Isocontouring Algorithm", extended with:
//   - 1-bit-per-voxel bit-packed classification (8x less memory than byte/edge)
//   - Single-pass SIMD Pass 1 (NEON / AVX2 / SSE2) with exact integer thresholds
//   - Contention-free, bitwise-popcount Pass 2 (no thread-local buffers/critical)
//   - Decoupled sequential axis-stream vertex/normal emission + pure-integer
//     active-bitmask triangle generation in Pass 4
//   - Watertight, manifold, shared-vertex parallel boundary cap generation
// ----------------------------------------------------------------------------

#ifndef FLYING_EDGES_HEADER_INCLUDED
#define FLYING_EDGES_HEADER_INCLUDED

#include "../_map/contourdata.h" // For triangle_table
#include "../_map/index_types.h" // For VIndex, TIndex, AIndex, GIndex

// Abstract base class for contour surface output.
// Duplicated here so _flying_edges is independent of _map at the class level.
class Contour_Surface
{
 public:
  virtual ~Contour_Surface() {}
  virtual VIndex vertex_count() = 0;
  virtual TIndex triangle_count() = 0;
  virtual void geometry(float *vertex_xyz, VIndex *triangle_vertex_indices) = 0;
  virtual void normals(float *normals) = 0;
  virtual void geometry_with_normals(float *vertex_xyz, VIndex *triangle_vertex_indices,
                                     float *normals_xyz) {
    geometry(vertex_xyz, triangle_vertex_indices);
    normals(normals_xyz);
  }
};

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define FE_HAVE_NEON64 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define FE_HAVE_AVX2 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FE_HAVE_SSE2 1
#endif

namespace FlyingEdges {

// ----------------------------------------------------------------------------
// Portable 64-bit bit manipulation helpers
// ----------------------------------------------------------------------------
static inline uint32_t fe_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_popcountll(x));
#elif defined(_MSC_VER) && (defined(__POPCNT__) || defined(__AVX__))
  return static_cast<uint32_t>(__popcnt64(x));
#else
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return static_cast<uint32_t>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) *
                                0x0101010101010101ULL) >> 56);
#endif
}

static inline uint32_t fe_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_ctzll(x));
#elif defined(_MSC_VER)
  unsigned long idx;
  _BitScanForward64(&idx, x);
  return static_cast<uint32_t>(idx);
#else
  uint32_t n = 0;
  if ((x & 0xFFFFFFFFULL) == 0) { n += 32; x >>= 32; }
  if ((x & 0xFFFFULL) == 0) { n += 16; x >>= 16; }
  if ((x & 0xFFULL) == 0) { n += 8; x >>= 8; }
  if ((x & 0xFULL) == 0) { n += 4; x >>= 4; }
  if ((x & 0x3ULL) == 0) { n += 2; x >>= 2; }
  if ((x & 0x1ULL) == 0) { n += 1; }
  return n;
#endif
}

// ----------------------------------------------------------------------------
// Shared static Flying Edges case tables (initialized once, thread-safe in C++11)
// ----------------------------------------------------------------------------
struct EdgeCaseEntry {
  uint16_t use_mask;
  uint8_t num_tris;
  uint8_t edges[17]; // 15 edge indices + 2 pad -> 20 bytes total
};

struct CaseTables {
  // Single-lookup entry for Pass 4 (use_mask + num_tris + edges in same cache line)
  EdgeCaseEntry entries[256];
  // Compact 256-byte table for Pass 2 triangle counting (4 cache lines)
  uint8_t num_tris[256];

  CaseTables() {
    std::memset(entries, 0, sizeof(entries));
    std::memset(num_tris, 0, sizeof(num_tris));

    static const unsigned char MCtoFE[12] = {0, 5, 1, 4, 2, 7, 3, 6, 8, 9, 11, 10};
    static const int vertMap[8] = {0, 1, 3, 2, 4, 5, 7, 6};

    for (int eCase = 0; eCase < 256; ++eCase) {
      int mcCase = 0;
      for (int ii = 0; ii < 8; ++ii) {
        if (eCase & (1 << vertMap[ii])) {
          mcCase |= (1 << ii);
        }
      }
      const int *edges = triangle_table[mcCase];
      int nt = 0;
      uint16_t mask = 0;
      uint8_t *dst = entries[eCase].edges;
      for (int t = 0; edges[t] != -1; t += 3) {
        uint8_t e0 = MCtoFE[edges[t]];
        uint8_t e1 = MCtoFE[edges[t + 1]];
        uint8_t e2 = MCtoFE[edges[t + 2]];
        dst[0] = e0;
        dst[1] = e1;
        dst[2] = e2;
        dst += 3;
        mask |= static_cast<uint16_t>((1u << e0) | (1u << e1) | (1u << e2));
        nt++;
      }
      entries[eCase].use_mask = mask;
      entries[eCase].num_tris = static_cast<uint8_t>(nt);
      num_tris[eCase] = static_cast<uint8_t>(nt);
    }
  }
};

static inline const CaseTables &get_case_tables() {
  static const CaseTables tables;
  return tables;
}

// Canonical 2D cap triangle table matching _map/contourdata.cpp cap_triangle_table.
// Local indices: 0..3 = edges (E0..E3), 4..7 = corners (C0..C3).
struct CapCaseTable {
  unsigned char cases[16][10];
};

static inline const CapCaseTable &get_cap_table() {
  static const CapCaseTable tbl = {{
      {0, 0,0,0, 0,0,0, 0,0,0},
      {1, 0,4,3, 0,0,0, 0,0,0},
      {1, 1,5,0, 0,0,0, 0,0,0},
      {2, 5,4,1, 1,4,3, 0,0,0},
      {1, 2,6,1, 0,0,0, 0,0,0},
      {2, 0,4,3, 2,6,1, 0,0,0},
      {2, 6,5,2, 2,5,0, 0,0,0},
      {3, 3,5,4, 2,5,3, 6,5,2},
      {1, 3,7,2, 0,0,0, 0,0,0},
      {2, 4,7,0, 0,7,2, 0,0,0},
      {2, 1,5,0, 3,7,2, 0,0,0},
      {3, 5,4,1, 1,4,2, 2,4,7},
      {2, 7,6,3, 3,6,1, 0,0,0},
      {3, 4,7,0, 0,7,1, 1,7,6},
      {3, 0,6,5, 3,6,0, 7,6,3},
      {2, 5,4,6, 6,4,7, 0,0,0}
  }};
  return tbl;
}

// ----------------------------------------------------------------------------
// Threshold classification helpers (exact for all 11 numeric types)
// ----------------------------------------------------------------------------
enum ThresholdRangeMode { ThreshNormal = 0, ThreshAllAbove = 1, ThreshAllBelow = 2 };

template <class T, bool IsSmallInt = (std::is_integral<T>::value && sizeof(T) <= 2)>
struct ThresholdClassifier;

template <class T>
struct ThresholdClassifier<T, true> {
  ThresholdRangeMode mode;
  T ithresh;

  explicit ThresholdClassifier(float threshold) : mode(ThreshNormal), ithresh(0) {
    if (std::isnan(threshold)) {
      mode = ThreshAllBelow;
    } else if (threshold <= static_cast<float>(std::numeric_limits<T>::min())) {
      mode = ThreshAllAbove;
    } else if (threshold > static_cast<float>(std::numeric_limits<T>::max())) {
      mode = ThreshAllBelow;
    } else {
      ithresh = static_cast<T>(std::ceil(threshold));
    }
  }

  inline bool above(T v) const { return v >= ithresh; }
};

template <class T>
struct ThresholdClassifier<T, false> {
  ThresholdRangeMode mode;
  float fthresh;
  double dthresh;

  explicit ThresholdClassifier(float threshold)
      : mode(ThreshNormal), fthresh(threshold), dthresh(static_cast<double>(threshold)) {
    if (std::isnan(threshold)) {
      mode = ThreshAllBelow;
    }
  }

  inline bool above(T v) const {
    return above_impl(v, std::is_same<T, double>());
  }

 private:
  inline bool above_impl(double v, std::true_type) const { return v >= dthresh; }
  inline bool above_impl(T v, std::false_type) const {
    return static_cast<float>(v) >= fthresh;
  }
};

// ----------------------------------------------------------------------------
// SIMD row classification into 64-bit word bitmasks (contiguous xstride == 1)
// ----------------------------------------------------------------------------
#if defined(FE_HAVE_NEON64)
static inline uint64_t neon_pack64_u8(uint8x16_t m0, uint8x16_t m1,
                                      uint8x16_t m2, uint8x16_t m3) {
  static const uint8_t weights_arr[16] = {
      1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t w = vld1q_u8(weights_arr);
  uint8x16_t b0 = vandq_u8(m0, w);
  uint8x16_t b1 = vandq_u8(m1, w);
  uint8x16_t b2 = vandq_u8(m2, w);
  uint8x16_t b3 = vandq_u8(m3, w);
  uint8x16_t t0 = vpaddq_u8(b0, b1);
  uint8x16_t t1 = vpaddq_u8(b2, b3);
  uint8x16_t t2 = vpaddq_u8(t0, t1);
  uint8x16_t t3 = vpaddq_u8(t2, t2);
  return vgetq_lane_u64(vreinterpretq_u64_u8(t3), 0);
}

static inline uint64_t classify64_contig(const float *p,
                                         const ThresholdClassifier<float> &cls) {
  const float32x4_t vt = vdupq_n_f32(cls.fthresh);
  auto cmp16 = [&](const float *q) -> uint8x16_t {
    uint32x4_t c0 = vcgeq_f32(vld1q_f32(q + 0), vt);
    uint32x4_t c1 = vcgeq_f32(vld1q_f32(q + 4), vt);
    uint32x4_t c2 = vcgeq_f32(vld1q_f32(q + 8), vt);
    uint32x4_t c3 = vcgeq_f32(vld1q_f32(q + 12), vt);
    uint16x8_t m01 = vcombine_u16(vmovn_u32(c0), vmovn_u32(c1));
    uint16x8_t m23 = vcombine_u16(vmovn_u32(c2), vmovn_u32(c3));
    return vcombine_u8(vmovn_u16(m01), vmovn_u16(m23));
  };
  return neon_pack64_u8(cmp16(p), cmp16(p + 16), cmp16(p + 32), cmp16(p + 48));
}

static inline uint64_t classify64_contig(const unsigned char *p,
                                         const ThresholdClassifier<unsigned char> &cls) {
  const uint8x16_t vt = vdupq_n_u8(cls.ithresh);
  return neon_pack64_u8(vcgeq_u8(vld1q_u8(p + 0), vt),
                        vcgeq_u8(vld1q_u8(p + 16), vt),
                        vcgeq_u8(vld1q_u8(p + 32), vt),
                        vcgeq_u8(vld1q_u8(p + 48), vt));
}

static inline uint64_t classify64_contig(const signed char *p,
                                         const ThresholdClassifier<signed char> &cls) {
  const int8x16_t vt = vdupq_n_s8(cls.ithresh);
  return neon_pack64_u8(vcgeq_s8(vld1q_s8(p + 0), vt),
                        vcgeq_s8(vld1q_s8(p + 16), vt),
                        vcgeq_s8(vld1q_s8(p + 32), vt),
                        vcgeq_s8(vld1q_s8(p + 48), vt));
}

static inline uint64_t classify64_contig(const short *p,
                                         const ThresholdClassifier<short> &cls) {
  const int16x8_t vt = vdupq_n_s16(cls.ithresh);
  auto cmp16 = [&](const short *q) -> uint8x16_t {
    uint16x8_t c0 = vcgeq_s16(vld1q_s16(q + 0), vt);
    uint16x8_t c1 = vcgeq_s16(vld1q_s16(q + 8), vt);
    return vcombine_u8(vmovn_u16(c0), vmovn_u16(c1));
  };
  return neon_pack64_u8(cmp16(p), cmp16(p + 16), cmp16(p + 32), cmp16(p + 48));
}

static inline uint64_t classify64_contig(const unsigned short *p,
                                         const ThresholdClassifier<unsigned short> &cls) {
  const uint16x8_t vt = vdupq_n_u16(cls.ithresh);
  auto cmp16 = [&](const unsigned short *q) -> uint8x16_t {
    uint16x8_t c0 = vcgeq_u16(vld1q_u16(q + 0), vt);
    uint16x8_t c1 = vcgeq_u16(vld1q_u16(q + 8), vt);
    return vcombine_u8(vmovn_u16(c0), vmovn_u16(c1));
  };
  return neon_pack64_u8(cmp16(p), cmp16(p + 16), cmp16(p + 32), cmp16(p + 48));
}
#elif defined(FE_HAVE_AVX2)
static inline uint64_t classify64_contig(const float *p,
                                         const ThresholdClassifier<float> &cls) {
  const __m256 vt = _mm256_set1_ps(cls.fthresh);
  uint64_t w = 0;
  for (int c = 0; c < 8; ++c) {
    __m256 cmp = _mm256_cmp_ps(_mm256_loadu_ps(p + c * 8), vt, _CMP_GE_OQ);
    w |= static_cast<uint64_t>(static_cast<uint32_t>(_mm256_movemask_ps(cmp))) << (c * 8);
  }
  return w;
}
#elif defined(FE_HAVE_SSE2)
static inline uint64_t classify64_contig(const float *p,
                                         const ThresholdClassifier<float> &cls) {
  const __m128 vt = _mm_set1_ps(cls.fthresh);
  uint64_t w = 0;
  for (int c = 0; c < 16; ++c) {
    __m128 cmp = _mm_cmpge_ps(_mm_loadu_ps(p + c * 4), vt);
    w |= static_cast<uint64_t>(static_cast<uint32_t>(_mm_movemask_ps(cmp))) << (c * 4);
  }
  return w;
}
#endif

template <class T>
static inline uint64_t classify64_contig(const T *p,
                                         const ThresholdClassifier<T> &cls) {
  uint64_t w = 0;
  for (int b = 0; b < 64; ++b) {
    if (cls.above(p[b])) w |= (uint64_t(1) << b);
  }
  return w;
}

// ----------------------------------------------------------------------------
// Edge interpolation parameter t in [0, 1]
// ----------------------------------------------------------------------------
static inline float compute_edge_t(float s0, float s1, float threshold) {
  float diff = s1 - s0;
  float t = (diff != 0.0f) ? (threshold - s0) / diff : 0.5f;
  return std::fmax(0.0f, std::fmin(1.0f, t));
}

template <class Data_Type>
static inline float compute_edge_t(Data_Type s0, Data_Type s1, float threshold) {
  double d0 = static_cast<double>(s0);
  double d1 = static_cast<double>(s1);
  double diff = d1 - d0;
  float t = (diff != 0.0) ? static_cast<float>((static_cast<double>(threshold) - d0) / diff) : 0.5f;
  return std::fmax(0.0f, std::fmin(1.0f, t));
}

// ----------------------------------------------------------------------------
// Main Flying Edges surface extractor (with integrated manifold cap faces)
// ----------------------------------------------------------------------------
template <class Data_Type>
class FlyingEdgesSurface {
 public:
  FlyingEdgesSurface(const Data_Type *grid, const AIndex size[3],
                     const GIndex stride[3], float threshold,
                     bool cap_faces = false)
      : grid(grid),
        threshold(threshold),
        do_cap_faces(cap_faces),
        words_per_row(0),
        edge_words(0),
        iso_vertices(0),
        iso_triangles(0),
        total_vertices(0),
        total_triangles(0) {
    for (int i = 0; i < 3; ++i) {
      this->size[i] = size[i];
      this->stride[i] = stride[i];
    }

    if (size[0] < 2 || size[1] < 2 || size[2] < 2) {
      return;
    }

    words_per_row = (static_cast<size_t>(size[0]) + 63u) >> 6;
    edge_words = (static_cast<size_t>(size[0] - 1) + 63u) >> 6;

    (void)get_case_tables();
    if (do_cap_faces) {
      (void)get_cap_table();
    }

    pass1_and_pass2();
    pass3_prefix_sum();
  }

  ~FlyingEdgesSurface() {}

  VIndex vertex_count() const { return total_vertices; }
  TIndex triangle_count() const { return total_triangles; }

  void generate(float *vertex_xyz, VIndex *triangle_vertex_indices) {
    if (total_vertices > 0 || total_triangles > 0) {
      if (stride[0] == 1) {
        pass4_generate<false, true>(vertex_xyz, triangle_vertex_indices, nullptr);
      } else {
        pass4_generate<false, false>(vertex_xyz, triangle_vertex_indices, nullptr);
      }
    }
  }

  void generate_with_normals(float *vertex_xyz, VIndex *triangle_vertex_indices,
                             float *normals_xyz) {
    if (total_vertices > 0 || total_triangles > 0) {
      if (stride[0] == 1) {
        pass4_generate<true, true>(vertex_xyz, triangle_vertex_indices, normals_xyz);
      } else {
        pass4_generate<true, false>(vertex_xyz, triangle_vertex_indices, normals_xyz);
      }
    }
  }

  void geometry(float *vertex_xyz, VIndex *triangle_vertex_indices) {
    generate(vertex_xyz, triangle_vertex_indices);
  }

  void normals(float *normals_xyz, const float *vertex_xyz) {
    if (total_vertices <= 0) return;
    const int64_t nv = static_cast<int64_t>(total_vertices);
    #pragma omp parallel for schedule(static) if (nv >= 4096)
    for (int64_t v = 0; v < nv; ++v) {
      const size_t base = static_cast<size_t>(v) * 3u;
      float g[3];
      compute_gradient_pos(vertex_xyz[base], vertex_xyz[base + 1], vertex_xyz[base + 2], g);
      write_normalized_neg_grad(g[0], g[1], g[2], &normals_xyz[base]);
    }
  }

 private:
  const Data_Type *grid;
  AIndex size[3];
  GIndex stride[3];
  float threshold;
  bool do_cap_faces;

  size_t words_per_row;
  size_t edge_words;

  // Per-x-row metadata (length = ny * nz + 1, sentinel at the end).
  // x_wmin and x_wmax are written ONLY in Pass 1 and read-only afterwards.
  struct EdgeMetaData {
    VIndex x_ints;
    VIndex y_ints;
    VIndex z_ints;
    VIndex cap_v;
    TIndex num_tris;
    uint32_t x_wmin;
    uint32_t x_wmax;
  };

  std::unique_ptr<uint64_t[]> x_bits;
  std::unique_ptr<uint8_t[]> row_state; // 0=all below, 1=all above, 2=mixed
  std::unique_ptr<EdgeMetaData[]> edge_meta_data;

  std::vector<TIndex> cap_f0_tris; // k=0, length ny
  std::vector<TIndex> cap_f5_tris; // k=nz-1, length ny
  std::vector<TIndex> cap_f1_tris; // j=0, length nz
  std::vector<TIndex> cap_f3_tris; // j=ny-1, length nz
  std::vector<TIndex> cap_f4_tris; // i=0, length nz
  std::vector<TIndex> cap_f2_tris; // i=nx-1, length nz

  VIndex iso_vertices;
  TIndex iso_triangles;
  VIndex total_vertices;
  TIndex total_triangles;

  static inline void write_normalized_neg_grad(float gx, float gy, float gz, float *out) {
    float len2 = gx * gx + gy * gy + gz * gz;
    if (len2 > 0.0f) {
      float inv = -1.0f / std::sqrt(len2);
      out[0] = gx * inv;
      out[1] = gy * inv;
      out[2] = gz * inv;
    } else {
      out[0] = 0.0f;
      out[1] = 0.0f;
      out[2] = 1.0f;
    }
  }

  static inline uint64_t last_word_mask(size_t count, size_t words) {
    size_t rem = count - (words - 1) * 64u;
    return (rem >= 64u) ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1u);
  }

  inline TIndex count_cap_xstrip(size_t rowA, size_t rowB, uint64_t last_emask) const {
    const uint8_t sA = row_state[rowA];
    const uint8_t sB = row_state[rowB];
    if ((sA | sB) == 0) return 0;
    if ((sA & sB) == 1) return static_cast<TIndex>(size[0] - 1) * 2;

    const uint64_t *bA = &x_bits[rowA * words_per_row];
    const uint64_t *bB = &x_bits[rowB * words_per_row];
    TIndex tris = 0;
    for (size_t w = 0; w < edge_words; ++w) {
      const uint64_t emask = (w + 1 == edge_words) ? last_emask : ~uint64_t(0);
      const uint64_t wA = bA[w];
      const uint64_t wB = bB[w];
      const uint64_t nA = (w + 1 < words_per_row) ? (bA[w + 1] & 1ULL) : 0ULL;
      const uint64_t nB = (w + 1 < words_per_row) ? (bB[w + 1] & 1ULL) : 0ULL;
      if ((wA | wB | nA | nB) == 0) continue;
      const uint64_t a0 = wA & emask;
      const uint64_t a1 = ((wA >> 1) | (nA << 63)) & emask;
      const uint64_t b0 = wB & emask;
      const uint64_t b1 = ((wB >> 1) | (nB << 63)) & emask;
      const uint64_t all4 = a0 & a1 & b0 & b1;
      tris += static_cast<TIndex>(fe_popcount64(a0) + fe_popcount64(a1) +
                                  fe_popcount64(b0) + fe_popcount64(b1) -
                                  2u * fe_popcount64(all4));
    }
    return tris;
  }

  inline bool compute_voxel_row_trim(size_t r0, size_t r1, size_t r2, size_t r3,
                                     size_t last_word_idx, uint32_t last_bit_shift,
                                     size_t &wL, size_t &wR) const {
    const uint8_t s0 = row_state[r0];
    const uint8_t s1 = row_state[r1];
    const uint8_t s2 = row_state[r2];
    const uint8_t s3 = row_state[r3];
    const uint8_t or_s = s0 | s1 | s2 | s3;
    if (or_s == 0) return false;
    if ((s0 & s1 & s2 & s3) == 1) return false;

    if ((or_s & 2u) == 0) {
      wL = 0;
      wR = edge_words;
      return true;
    }

    const EdgeMetaData &m0 = edge_meta_data[r0];
    const EdgeMetaData &m1 = edge_meta_data[r1];
    const EdgeMetaData &m2 = edge_meta_data[r2];
    const EdgeMetaData &m3 = edge_meta_data[r3];

    uint32_t l = m0.x_wmin;
    if (m1.x_wmin < l) l = m1.x_wmin;
    if (m2.x_wmin < l) l = m2.x_wmin;
    if (m3.x_wmin < l) l = m3.x_wmin;

    uint32_t r = m0.x_wmax;
    if (m1.x_wmax > r) r = m1.x_wmax;
    if (m2.x_wmax > r) r = m2.x_wmax;
    if (m3.x_wmax > r) r = m3.x_wmax;

    if (l > 0) {
      uint64_t b0 = x_bits[r0 * words_per_row] & 1ULL;
      uint64_t b1 = x_bits[r1 * words_per_row] & 1ULL;
      uint64_t b2 = x_bits[r2 * words_per_row] & 1ULL;
      uint64_t b3 = x_bits[r3 * words_per_row] & 1ULL;
      if (b0 != b1 || b0 != b2 || b0 != b3) l = 0;
    }
    if (r < edge_words) {
      uint64_t b0 = (x_bits[r0 * words_per_row + last_word_idx] >> last_bit_shift) & 1ULL;
      uint64_t b1 = (x_bits[r1 * words_per_row + last_word_idx] >> last_bit_shift) & 1ULL;
      uint64_t b2 = (x_bits[r2 * words_per_row + last_word_idx] >> last_bit_shift) & 1ULL;
      uint64_t b3 = (x_bits[r3 * words_per_row + last_word_idx] >> last_bit_shift) & 1ULL;
      if (b0 != b1 || b0 != b2 || b0 != b3) r = static_cast<uint32_t>(edge_words);
    }

    wL = l;
    wR = r;
    return wL < wR;
  }

  // --------------------------------------------------------------------------
  // Fused Pass 1 + Pass 2 inside a single OpenMP parallel region
  // --------------------------------------------------------------------------
  void pass1_and_pass2() {
    const AIndex nx = size[0], ny = size[1], nz = size[2];
    const size_t num_x_rows = static_cast<size_t>(ny) * static_cast<size_t>(nz);
    const size_t total_words = num_x_rows * words_per_row;
    const size_t total_voxels = static_cast<size_t>(nx) * num_x_rows;

    x_bits.reset(new uint64_t[total_words]);
    row_state.reset(new uint8_t[num_x_rows]);
    edge_meta_data.reset(new EdgeMetaData[num_x_rows + 1]);

    if (do_cap_faces) {
      cap_f0_tris.assign(ny, 0);
      cap_f5_tris.assign(ny, 0);
      cap_f1_tris.assign(nz, 0);
      cap_f3_tris.assign(nz, 0);
      cap_f4_tris.assign(nz, 0);
      cap_f2_tris.assign(nz, 0);
    }

    const GIndex xstride = stride[0];
    const GIndex ystride = stride[1];
    const GIndex zstride = stride[2];
    const bool contig_x = (xstride == 1);

    const ThresholdClassifier<Data_Type> cls(threshold);
    const uint64_t last_vmask = last_word_mask(nx, words_per_row);
    const uint64_t last_emask = last_word_mask(nx - 1, edge_words);
    const size_t last_w = words_per_row - 1;
    const uint32_t last_bit_shift = static_cast<uint32_t>((nx - 1) & 63u);
    const size_t full_words = static_cast<size_t>(nx) >> 6;
    const size_t rem_verts = static_cast<size_t>(nx) & 63u;

    const uint8_t *num_tris_tbl = get_case_tables().num_tris;
    const bool use_parallel = (nz >= 8 && total_voxels >= 32768);

    #pragma omp parallel if (use_parallel)
    {
      // ===================== PASS 1: Single-pass SIMD classification =====================
      #pragma omp for schedule(dynamic, 2)
      for (int64_t k = 0; k < static_cast<int64_t>(nz); ++k) {
        const bool z_bnd = (k == 0 || k == static_cast<int64_t>(nz - 1));
        const Data_Type *slice_ptr = grid + static_cast<GIndex>(k) * zstride;

        for (AIndex j = 0; j < ny; ++j) {
          const size_t row_index = static_cast<size_t>(k) * ny + j;
          uint64_t *rbits = &x_bits[row_index * words_per_row];
          EdgeMetaData &meta = edge_meta_data[row_index];
          meta.y_ints = 0;
          meta.z_ints = 0;
          meta.num_tris = 0;
          meta.cap_v = 0;

          if (cls.mode != ThreshNormal) {
            const uint64_t fill = (cls.mode == ThreshAllAbove) ? ~uint64_t(0) : 0ULL;
            for (size_t w = 0; w < words_per_row; ++w) {
              rbits[w] = (w == last_w) ? (fill & last_vmask) : fill;
            }
            meta.x_ints = 0;
            meta.x_wmin = static_cast<uint32_t>(edge_words);
            meta.x_wmax = 0;
            row_state[row_index] = (cls.mode == ThreshAllAbove) ? 1 : 0;
            if (do_cap_faces && cls.mode == ThreshAllAbove) {
              const bool full_bnd = z_bnd || (j == 0 || j == ny - 1);
              meta.cap_v = full_bnd ? static_cast<VIndex>(nx) : 2;
            }
            continue;
          }

          const Data_Type *row_ptr = slice_ptr + static_cast<GIndex>(j) * ystride;
          const bool full_bnd = do_cap_faces && (z_bnd || (j == 0 || j == ny - 1));

          VIndex x_ints = 0;
          VIndex cap_v = 0;
          uint32_t wmin = static_cast<uint32_t>(edge_words);
          uint32_t wmax = 0;
          uint64_t prev_w = 0;

          auto finish_prev_word = [&](size_t pw, uint64_t cur_bit0) {
            const uint64_t shifted = (prev_w >> 1) | (cur_bit0 << 63);
            const uint64_t emask = (pw + 1 == edge_words) ? last_emask : ~uint64_t(0);
            const uint64_t cuts = (prev_w ^ shifted) & emask;
            if (cuts != 0) {
              x_ints += static_cast<VIndex>(fe_popcount64(cuts));
              if (pw < wmin) wmin = static_cast<uint32_t>(pw);
              wmax = static_cast<uint32_t>(pw + 1);
            }
          };

          uint64_t first_word = 0;

          if (contig_x) {
            if (full_words > 0) {
              first_word = classify64_contig(row_ptr, cls);
              rbits[0] = first_word;
              if (full_bnd) cap_v += static_cast<VIndex>(fe_popcount64(first_word));
              prev_w = first_word;
              for (size_t w = 1; w < full_words; ++w) {
                const uint64_t cur = classify64_contig(row_ptr + w * 64u, cls);
                rbits[w] = cur;
                finish_prev_word(w - 1, cur & 1ULL);
                if (full_bnd) cap_v += static_cast<VIndex>(fe_popcount64(cur));
                prev_w = cur;
              }
            }
            if (rem_verts > 0) {
              const Data_Type *tail = row_ptr + full_words * 64u;
              uint64_t cur = 0;
              for (size_t b = 0; b < rem_verts; ++b) {
                if (cls.above(tail[b])) cur |= (uint64_t(1) << b);
              }
              rbits[full_words] = cur;
              if (full_words == 0) first_word = cur;
              else finish_prev_word(full_words - 1, cur & 1ULL);
              if (full_bnd) cap_v += static_cast<VIndex>(fe_popcount64(cur));
              prev_w = cur;
            }
          } else {
            for (size_t w = 0; w < full_words; ++w) {
              const Data_Type *chunk = row_ptr + static_cast<GIndex>(w * 64u) * xstride;
              uint64_t cur = 0;
              for (size_t b = 0; b < 64u; ++b) {
                if (cls.above(chunk[static_cast<GIndex>(b) * xstride])) {
                  cur |= (uint64_t(1) << b);
                }
              }
              rbits[w] = cur;
              if (w == 0) first_word = cur;
              else finish_prev_word(w - 1, cur & 1ULL);
              if (full_bnd) cap_v += static_cast<VIndex>(fe_popcount64(cur));
              prev_w = cur;
            }
            if (rem_verts > 0) {
              const Data_Type *tail = row_ptr + static_cast<GIndex>(full_words * 64u) * xstride;
              uint64_t cur = 0;
              for (size_t b = 0; b < rem_verts; ++b) {
                if (cls.above(tail[static_cast<GIndex>(b) * xstride])) {
                  cur |= (uint64_t(1) << b);
                }
              }
              rbits[full_words] = cur;
              if (full_words == 0) first_word = cur;
              else finish_prev_word(full_words - 1, cur & 1ULL);
              if (full_bnd) cap_v += static_cast<VIndex>(fe_popcount64(cur));
              prev_w = cur;
            }
          }

          const uint64_t final_word = prev_w;
          if (words_per_row == edge_words) {
            finish_prev_word(edge_words - 1, 0ULL);
          }

          meta.x_ints = x_ints;
          meta.x_wmin = wmin;
          meta.x_wmax = wmax;
          const uint8_t st = (x_ints > 0) ? 2u : static_cast<uint8_t>(first_word & 1ULL);
          row_state[row_index] = st;

          if (do_cap_faces) {
            if (full_bnd) {
              meta.cap_v = cap_v;
            } else if (st != 0) {
              VIndex first_v = static_cast<VIndex>(first_word & 1ULL);
              VIndex last_v = static_cast<VIndex>((final_word >> last_bit_shift) & 1ULL);
              meta.cap_v = first_v + last_v;
            }
          }
        }
      }
      // Implicit barrier at end of Pass 1

      // ===================== PASS 2: Count Y/Z cuts & triangles =====================
      #pragma omp for schedule(dynamic, 2)
      for (int64_t k = 0; k < static_cast<int64_t>(nz); ++k) {
        const bool has_k1 = (k < static_cast<int64_t>(nz - 1));

        for (AIndex j = 0; j < ny; ++j) {
          const size_t r0 = static_cast<size_t>(k) * ny + j;
          const uint8_t s0 = row_state[r0];
          const uint64_t *b0 = &x_bits[r0 * words_per_row];

          // 1. Count Y-cuts between (j, k) and (j+1, k)
          if (j + 1 < ny) {
            const size_t r1 = r0 + 1;
            const uint8_t s1 = row_state[r1];
            if ((s0 | s1) == 0 || (s0 & s1) == 1) {
              // 0 Y-cuts
            } else if (((s0 | s1) & 2u) == 0) {
              edge_meta_data[r0].y_ints = static_cast<VIndex>(nx);
            } else {
              const uint64_t *b1 = &x_bits[r1 * words_per_row];
              VIndex yc = 0;
              for (size_t w = 0; w < words_per_row; ++w) {
                yc += static_cast<VIndex>(fe_popcount64(b0[w] ^ b1[w]));
              }
              edge_meta_data[r0].y_ints = yc;
            }
          }

          // 2. Count Z-cuts between (j, k) and (j, k+1)
          if (has_k1) {
            const size_t r2 = r0 + ny;
            const uint8_t s2 = row_state[r2];
            if ((s0 | s2) == 0 || (s0 & s2) == 1) {
              // 0 Z-cuts
            } else if (((s0 | s2) & 2u) == 0) {
              edge_meta_data[r0].z_ints = static_cast<VIndex>(nx);
            } else {
              const uint64_t *b2 = &x_bits[r2 * words_per_row];
              VIndex zc = 0;
              for (size_t w = 0; w < words_per_row; ++w) {
                zc += static_cast<VIndex>(fe_popcount64(b0[w] ^ b2[w]));
              }
              edge_meta_data[r0].z_ints = zc;
            }
          }

          // 3. Count isosurface triangles for voxel row (j, k)
          if (has_k1 && j + 1 < ny) {
            const size_t r1 = r0 + 1;
            const size_t r2 = r0 + ny;
            const size_t r3 = r2 + 1;
            size_t wL = 0, wR = 0;
            if (compute_voxel_row_trim(r0, r1, r2, r3, last_w, last_bit_shift, wL, wR)) {
              const uint64_t *b1 = &x_bits[r1 * words_per_row];
              const uint64_t *b2 = &x_bits[r2 * words_per_row];
              const uint64_t *b3 = &x_bits[r3 * words_per_row];

              TIndex tris = 0;
              for (size_t w = wL; w < wR; ++w) {
                const uint64_t lo0 = b0[w], lo1 = b1[w], lo2 = b2[w], lo3 = b3[w];
                const uint64_t n0 = (w + 1 < words_per_row) ? (b0[w + 1] & 1ULL) : 0ULL;
                const uint64_t n1 = (w + 1 < words_per_row) ? (b1[w + 1] & 1ULL) : 0ULL;
                const uint64_t n2 = (w + 1 < words_per_row) ? (b2[w + 1] & 1ULL) : 0ULL;
                const uint64_t n3 = (w + 1 < words_per_row) ? (b3[w + 1] & 1ULL) : 0ULL;

                const uint64_t hi0 = (lo0 >> 1) | (n0 << 63);
                const uint64_t hi1 = (lo1 >> 1) | (n1 << 63);
                const uint64_t hi2 = (lo2 >> 1) | (n2 << 63);
                const uint64_t hi3 = (lo3 >> 1) | (n3 << 63);

                const uint64_t all_above = lo0 & lo1 & lo2 & lo3 & hi0 & hi1 & hi2 & hi3;
                const uint64_t all_below = ~(lo0 | lo1 | lo2 | lo3 | hi0 | hi1 | hi2 | hi3);
                const uint64_t emask = (w + 1 == edge_words) ? last_emask : ~uint64_t(0);
                uint64_t active = ~(all_above | all_below) & emask;
                if (active == 0) continue;

                uint64_t active_lo = active & ~(uint64_t(1) << 63);
                while (active_lo != 0) {
                  const uint32_t bit = fe_ctz64(active_lo);
                  active_lo &= active_lo - 1;
                  const uint32_t eCase =
                      static_cast<uint32_t>((lo0 >> bit) & 3ULL) |
                      static_cast<uint32_t>(((lo1 >> bit) & 3ULL) << 2) |
                      static_cast<uint32_t>(((lo2 >> bit) & 3ULL) << 4) |
                      static_cast<uint32_t>(((lo3 >> bit) & 3ULL) << 6);
                  tris += num_tris_tbl[eCase];
                }
                if (active >> 63) {
                  const uint32_t eCase =
                      static_cast<uint32_t>((lo0 >> 63) | (n0 << 1)) |
                      static_cast<uint32_t>(((lo1 >> 63) | (n1 << 1)) << 2) |
                      static_cast<uint32_t>(((lo2 >> 63) | (n2 << 1)) << 4) |
                      static_cast<uint32_t>(((lo3 >> 63) | (n3 << 1)) << 6);
                  tris += num_tris_tbl[eCase];
                }
              }
              edge_meta_data[r0].num_tris = tris;
            }
          }
        }

        // 4. Count cap triangles for this slice k
        if (do_cap_faces) {
          if (k == 0) {
            for (AIndex j = 0; j < ny - 1; ++j) {
              cap_f0_tris[j] = count_cap_xstrip(j, j + 1, last_emask);
            }
          }
          if (k == static_cast<int64_t>(nz - 1)) {
            const size_t base = static_cast<size_t>(nz - 1) * ny;
            for (AIndex j = 0; j < ny - 1; ++j) {
              cap_f5_tris[j] = count_cap_xstrip(base + j, base + j + 1, last_emask);
            }
          }
          if (has_k1) {
            const size_t rk0 = static_cast<size_t>(k) * ny;
            const size_t rk1 = rk0 + ny;
            cap_f1_tris[k] = count_cap_xstrip(rk0, rk1, last_emask);
            cap_f3_tris[k] = count_cap_xstrip(rk0 + (ny - 1), rk1 + (ny - 1), last_emask);

            TIndex f4_tris = 0, f2_tris = 0;
            static const unsigned char cap_nt[16] = {
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 2};
            for (AIndex j = 0; j < ny - 1; ++j) {
              const size_t r0 = rk0 + j;
              const size_t r1 = r0 + 1;
              const size_t r2 = rk1 + j;
              const size_t r3 = r2 + 1;
              if ((row_state[r0] | row_state[r1] | row_state[r2] | row_state[r3]) == 0)
                continue;
              uint32_t m4 =
                  static_cast<uint32_t>((x_bits[r1 * words_per_row] & 1ULL)) |
                  static_cast<uint32_t>((x_bits[r3 * words_per_row] & 1ULL) << 1) |
                  static_cast<uint32_t>((x_bits[r2 * words_per_row] & 1ULL) << 2) |
                  static_cast<uint32_t>((x_bits[r0 * words_per_row] & 1ULL) << 3);
              f4_tris += cap_nt[m4];

              uint32_t m2 =
                  static_cast<uint32_t>((x_bits[r0 * words_per_row + last_w] >> last_bit_shift) & 1ULL) |
                  static_cast<uint32_t>(((x_bits[r2 * words_per_row + last_w] >> last_bit_shift) & 1ULL) << 1) |
                  static_cast<uint32_t>(((x_bits[r3 * words_per_row + last_w] >> last_bit_shift) & 1ULL) << 2) |
                  static_cast<uint32_t>(((x_bits[r1 * words_per_row + last_w] >> last_bit_shift) & 1ULL) << 3);
              f2_tris += cap_nt[m2];
            }
            cap_f4_tris[k] = f4_tris;
            cap_f2_tris[k] = f2_tris;
          }
        }
      }
    } // end omp parallel
  }

  // --------------------------------------------------------------------------
  // PASS 3: Prefix sum to compute vertex and triangle offsets (with sentinel)
  // --------------------------------------------------------------------------
  void pass3_prefix_sum() {
    const AIndex ny = size[1], nz = size[2];
    const size_t num_x_rows = static_cast<size_t>(ny) * static_cast<size_t>(nz);

    VIndex v_acc = 0;
    TIndex t_acc = 0;
    EdgeMetaData *emd = edge_meta_data.get();

    for (size_t r = 0; r < num_x_rows; ++r) {
      const VIndex nx_pts = emd[r].x_ints;
      const VIndex ny_pts = emd[r].y_ints;
      const VIndex nz_pts = emd[r].z_ints;
      const TIndex nt = emd[r].num_tris;

      emd[r].x_ints = v_acc;
      emd[r].y_ints = v_acc + nx_pts;
      emd[r].z_ints = v_acc + nx_pts + ny_pts;
      emd[r].num_tris = t_acc;

      v_acc += nx_pts + ny_pts + nz_pts;
      t_acc += nt;
    }

    emd[num_x_rows].x_ints = v_acc;
    emd[num_x_rows].y_ints = v_acc;
    emd[num_x_rows].z_ints = v_acc;
    emd[num_x_rows].num_tris = t_acc;
    emd[num_x_rows].x_wmin = 0;
    emd[num_x_rows].x_wmax = 0;

    iso_vertices = v_acc;
    iso_triangles = t_acc;

    if (do_cap_faces) {
      VIndex cv_acc = v_acc;
      for (size_t r = 0; r < num_x_rows; ++r) {
        const VIndex cv = emd[r].cap_v;
        emd[r].cap_v = cv_acc;
        cv_acc += cv;
      }
      emd[num_x_rows].cap_v = cv_acc;
      total_vertices = cv_acc;

      auto scan_tris = [&](std::vector<TIndex> &vec, size_t n) {
        for (size_t idx = 0; idx < n; ++idx) {
          TIndex c = vec[idx];
          vec[idx] = t_acc;
          t_acc += c;
        }
        vec[n] = t_acc;
      };
      scan_tris(cap_f0_tris, ny - 1);
      scan_tris(cap_f5_tris, ny - 1);
      scan_tris(cap_f1_tris, nz - 1);
      scan_tris(cap_f3_tris, nz - 1);
      scan_tris(cap_f4_tris, nz - 1);
      scan_tris(cap_f2_tris, nz - 1);
      total_triangles = t_acc;
    } else {
      emd[num_x_rows].cap_v = v_acc;
      total_vertices = iso_vertices;
      total_triangles = iso_triangles;
    }
  }

  // --------------------------------------------------------------------------
  // Gradient & axis-edge vertex emitters
  // --------------------------------------------------------------------------
  inline void compute_gradient_pos(float x, float y, float z, float *gradient) const {
    const float pos[3] = {x, y, z};
    for (int a = 0; a < 3; ++a) {
      gradient[a] = (pos[a] == 0.0f ? 1.0f : (pos[a] == static_cast<float>(size[a] - 1) ? -1.0f : 0.0f));
    }
    if (gradient[0] == 0.0f && gradient[1] == 0.0f && gradient[2] == 0.0f) {
      AIndex i[3] = {static_cast<AIndex>(pos[0]), static_cast<AIndex>(pos[1]),
                     static_cast<AIndex>(pos[2])};
      const Data_Type *ga = grid + stride[0] * static_cast<GIndex>(i[0]) +
                            stride[1] * static_cast<GIndex>(i[1]) +
                            stride[2] * static_cast<GIndex>(i[2]);
      const Data_Type *gb = ga;
      AIndex off[3] = {0, 0, 0};
      float fb = 0.0f;
      for (int a = 0; a < 3; ++a) {
        if ((fb = pos[a] - static_cast<float>(i[a])) > 0.0f) {
          off[a] = 1;
          gb = ga + stride[a];
          break;
        }
      }
      const float fa = 1.0f - fb;
      for (int a = 0; a < 3; ++a) {
        const GIndex s = stride[a];
        const AIndex ia = i[a], ib = ia + off[a];
        const float ga_diff = (ia == 0)
            ? 2.0f * (static_cast<float>(ga[s]) - static_cast<float>(ga[0]))
            : (ia == size[a] - 1)
                ? 2.0f * (static_cast<float>(ga[0]) - static_cast<float>(ga[-s]))
                : (static_cast<float>(ga[s]) - static_cast<float>(ga[-s]));
        const float gb_diff = (ib == 0)
            ? 2.0f * (static_cast<float>(gb[s]) - static_cast<float>(gb[0]))
            : (ib == size[a] - 1)
                ? 2.0f * (static_cast<float>(gb[0]) - static_cast<float>(gb[-s]))
                : (static_cast<float>(gb[s]) - static_cast<float>(gb[-s]));
        gradient[a] = fa * ga_diff + fb * gb_diff;
      }
    }
  }

  template <int Axis, bool ContigX>
  inline void emit_interior_axis_normal(const Data_Type *ga, const Data_Type *gb,
                                        Data_Type s0, Data_Type s1, float t,
                                        GIndex xs_dyn, GIndex ys, GIndex zs,
                                        float *nout) const {
    const GIndex xs = ContigX ? static_cast<GIndex>(1) : xs_dyn;
    const float fa = 1.0f - t;
    const float fb = t;
    const float fs0 = static_cast<float>(s0);
    const float fs1 = static_cast<float>(s1);

    float gx, gy, gz;
    if (Axis == 0) {
      gx = fa * (fs1 - static_cast<float>(ga[-xs])) + fb * (static_cast<float>(gb[xs]) - fs0);
      gy = fa * (static_cast<float>(ga[ys]) - static_cast<float>(ga[-ys])) +
           fb * (static_cast<float>(gb[ys]) - static_cast<float>(gb[-ys]));
      gz = fa * (static_cast<float>(ga[zs]) - static_cast<float>(ga[-zs])) +
           fb * (static_cast<float>(gb[zs]) - static_cast<float>(gb[-zs]));
    } else if (Axis == 1) {
      gx = fa * (static_cast<float>(ga[xs]) - static_cast<float>(ga[-xs])) +
           fb * (static_cast<float>(gb[xs]) - static_cast<float>(gb[-xs]));
      gy = fa * (fs1 - static_cast<float>(ga[-ys])) + fb * (static_cast<float>(gb[ys]) - fs0);
      gz = fa * (static_cast<float>(ga[zs]) - static_cast<float>(ga[-zs])) +
           fb * (static_cast<float>(gb[zs]) - static_cast<float>(gb[-zs]));
    } else {
      gx = fa * (static_cast<float>(ga[xs]) - static_cast<float>(ga[-xs])) +
           fb * (static_cast<float>(gb[xs]) - static_cast<float>(gb[-xs]));
      gy = fa * (static_cast<float>(ga[ys]) - static_cast<float>(ga[-ys])) +
           fb * (static_cast<float>(gb[ys]) - static_cast<float>(gb[-ys]));
      gz = fa * (fs1 - static_cast<float>(ga[-zs])) + fb * (static_cast<float>(gb[zs]) - fs0);
    }
    write_normalized_neg_grad(gx, gy, gz, nout);
  }

  template <int Axis>
  inline void emit_boundary_axis_normal(const Data_Type *ga, const Data_Type *gb,
                                        AIndex i, AIndex j, AIndex k,
                                        float x, float y, float z, float t,
                                        float *nout) const {
    const float gx_b = (x == 0.0f ? 1.0f : (x == static_cast<float>(size[0] - 1) ? -1.0f : 0.0f));
    const float gy_b = (y == 0.0f ? 1.0f : (y == static_cast<float>(size[1] - 1) ? -1.0f : 0.0f));
    const float gz_b = (z == 0.0f ? 1.0f : (z == static_cast<float>(size[2] - 1) ? -1.0f : 0.0f));
    if (gx_b != 0.0f || gy_b != 0.0f || gz_b != 0.0f) {
      write_normalized_neg_grad(gx_b, gy_b, gz_b, nout);
      return;
    }

    const float fa = 1.0f - t;
    const float fb = t;
    const AIndex ia_arr[3] = {i, j, k};
    float g[3];
    for (int a = 0; a < 3; ++a) {
      const GIndex s = stride[a];
      const AIndex ia = ia_arr[a];
      const AIndex ib = ia + (a == Axis ? 1u : 0u);
      const float ga_diff = (ia == 0)
          ? 2.0f * (static_cast<float>(ga[s]) - static_cast<float>(ga[0]))
          : (ia == size[a] - 1)
              ? 2.0f * (static_cast<float>(ga[0]) - static_cast<float>(ga[-s]))
              : (static_cast<float>(ga[s]) - static_cast<float>(ga[-s]));
      const float gb_diff = (ib == 0)
          ? 2.0f * (static_cast<float>(gb[s]) - static_cast<float>(gb[0]))
          : (ib == size[a] - 1)
              ? 2.0f * (static_cast<float>(gb[0]) - static_cast<float>(gb[-s]))
              : (static_cast<float>(gb[s]) - static_cast<float>(gb[-s]));
      g[a] = fa * ga_diff + fb * gb_diff;
    }
    write_normalized_neg_grad(g[0], g[1], g[2], nout);
  }

  static inline void emit_and_advance_voxel(uint32_t eCase, const CaseTables &tables,
                                            VIndex *eIds, VIndex *&tri_ptr) {
    const EdgeCaseEntry &entry = tables.entries[eCase];
    const int nt = entry.num_tris;
    const uint8_t *ep = entry.edges;
    tri_ptr[0] = eIds[ep[0]];
    tri_ptr[1] = eIds[ep[1]];
    tri_ptr[2] = eIds[ep[2]];
    if (nt >= 2) {
      tri_ptr[3] = eIds[ep[3]];
      tri_ptr[4] = eIds[ep[4]];
      tri_ptr[5] = eIds[ep[5]];
      if (nt >= 3) {
        tri_ptr[6] = eIds[ep[6]];
        tri_ptr[7] = eIds[ep[7]];
        tri_ptr[8] = eIds[ep[8]];
        if (nt >= 4) {
          tri_ptr[9] = eIds[ep[9]];
          tri_ptr[10] = eIds[ep[10]];
          tri_ptr[11] = eIds[ep[11]];
          if (nt == 5) {
            tri_ptr[12] = eIds[ep[12]];
            tri_ptr[13] = eIds[ep[13]];
            tri_ptr[14] = eIds[ep[14]];
          }
        }
      }
    }
    tri_ptr += nt * 3;

    const uint32_t mask = entry.use_mask;
    eIds[0] += (mask >> 0) & 1u;
    eIds[1] += (mask >> 1) & 1u;
    eIds[2] += (mask >> 2) & 1u;
    eIds[3] += (mask >> 3) & 1u;

    eIds[4] += (mask >> 4) & 1u;
    eIds[5] = eIds[4] + ((mask >> 5) & 1u);
    eIds[6] += (mask >> 6) & 1u;
    eIds[7] = eIds[6] + ((mask >> 7) & 1u);

    eIds[8] += (mask >> 8) & 1u;
    eIds[9] = eIds[8] + ((mask >> 9) & 1u);
    eIds[10] += (mask >> 10) & 1u;
    eIds[11] = eIds[10] + ((mask >> 11) & 1u);
  }

  template <int FaceKind>
  inline void emit_cap_xstrip(size_t rowA, size_t rowB, VIndex *tri_ptr,
                              uint64_t last_emask) const {
    const EdgeMetaData &mA = edge_meta_data[rowA];
    const EdgeMetaData &mB = edge_meta_data[rowB];
    const uint64_t *bA = &x_bits[rowA * words_per_row];
    const uint64_t *bB = &x_bits[rowB * words_per_row];

    VIndex eXA = mA.x_ints;
    VIndex eXB = mB.x_ints;
    VIndex eCross = (FaceKind == 0 || FaceKind == 5) ? mA.y_ints : mA.z_ints;
    VIndex cA = mA.cap_v;
    VIndex cB = mB.cap_v;

    const CapCaseTable &ctbl = get_cap_table();

    for (size_t w = 0; w < edge_words; ++w) {
      const uint64_t emask = (w + 1 == edge_words) ? last_emask : ~uint64_t(0);
      const uint64_t wA = bA[w];
      const uint64_t wB = bB[w];
      const uint64_t nA = (w + 1 < words_per_row) ? (bA[w + 1] & 1ULL) : 0ULL;
      const uint64_t nB = (w + 1 < words_per_row) ? (bB[w + 1] & 1ULL) : 0ULL;

      if ((wA | wB | nA | nB) == 0) continue;

      const uint32_t ncells = (w + 1 == edge_words)
          ? static_cast<uint32_t>((size[0] - 1) - w * 64u)
          : 64u;

      if ((wA & emask) == emask && (wB & emask) == emask &&
          (((wA >> 1) | (nA << 63)) & emask) == emask &&
          (((wB >> 1) | (nB << 63)) & emask) == emask) {
        for (uint32_t b = 0; b < ncells; ++b) {
          VIndex v0, v1, v2, v3;
          if (FaceKind == 0) {
            v0 = cA; v1 = cA + 1; v2 = cB + 1; v3 = cB;
          } else if (FaceKind == 5 || FaceKind == 1) {
            v0 = cA; v1 = cB; v2 = cB + 1; v3 = cA + 1;
          } else {
            v0 = cA + 1; v1 = cB + 1; v2 = cB; v3 = cA;
          }
          tri_ptr[0] = v1; tri_ptr[1] = v0; tri_ptr[2] = v2;
          tri_ptr[3] = v2; tri_ptr[4] = v0; tri_ptr[5] = v3;
          tri_ptr += 6;
          cA++;
          cB++;
        }
        continue;
      }

      const uint64_t hiA = (wA >> 1) | (nA << 63);
      const uint64_t hiB = (wB >> 1) | (nB << 63);

      for (uint32_t b = 0; b < ncells; ++b) {
        const uint32_t a0 = static_cast<uint32_t>((wA >> b) & 1ULL);
        const uint32_t a1 = static_cast<uint32_t>((hiA >> b) & 1ULL);
        const uint32_t b0 = static_cast<uint32_t>((wB >> b) & 1ULL);
        const uint32_t b1 = static_cast<uint32_t>((hiB >> b) & 1ULL);

        if ((a0 | a1 | b0 | b1) != 0) {
          VIndex local[8];
          uint32_t fbits;
          const uint32_t cross0 = a0 ^ b0;
          if (FaceKind == 0) {
            fbits = a0 | (a1 << 1) | (b1 << 2) | (b0 << 3);
            local[0] = eXA;
            local[1] = eCross + cross0;
            local[2] = eXB;
            local[3] = eCross;
            local[4] = cA;
            local[5] = cA + a0;
            local[6] = cB + b0;
            local[7] = cB;
          } else if (FaceKind == 5 || FaceKind == 1) {
            fbits = a0 | (b0 << 1) | (b1 << 2) | (a1 << 3);
            local[0] = eCross;
            local[1] = eXB;
            local[2] = eCross + cross0;
            local[3] = eXA;
            local[4] = cA;
            local[5] = cB;
            local[6] = cB + b0;
            local[7] = cA + a0;
          } else {
            fbits = a1 | (b1 << 1) | (b0 << 2) | (a0 << 3);
            local[0] = eCross + cross0;
            local[1] = eXB;
            local[2] = eCross;
            local[3] = eXA;
            local[4] = cA + a0;
            local[5] = cB + b0;
            local[6] = cB;
            local[7] = cA;
          }
          const unsigned char *tc = ctbl.cases[fbits];
          const int nt = tc[0];
          for (int t = 0; t < nt; ++t) {
            tri_ptr[0] = local[tc[1 + t * 3]];
            tri_ptr[1] = local[tc[2 + t * 3]];
            tri_ptr[2] = local[tc[3 + t * 3]];
            tri_ptr += 3;
          }
          eXA += (a0 ^ a1);
          eXB += (b0 ^ b1);
          eCross += cross0;
          cA += a0;
          cB += b0;
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // PASS 4: Decoupled sequential vertex/normal streams + pure-integer triangles
  // --------------------------------------------------------------------------
  template <bool ComputeNormals, bool ContigX>
  void pass4_generate(float *output_vertices, VIndex *output_triangles,
                      float *output_normals) const {
    const AIndex nx = size[0], ny = size[1], nz = size[2];
    const GIndex xs = ContigX ? static_cast<GIndex>(1) : stride[0];
    const GIndex ys = stride[1];
    const GIndex zs = stride[2];

    const CaseTables &tables = get_case_tables();
    const uint64_t last_emask = last_word_mask(nx - 1, edge_words);
    const size_t last_w = words_per_row - 1;
    const uint32_t last_bit_shift = static_cast<uint32_t>((nx - 1) & 63u);

    const bool use_parallel = (nz >= 8 && (total_vertices >= 2048 || total_triangles >= 4096));

    #pragma omp parallel if (use_parallel)
    {
      // ===================== 4A: Isosurface vertices, normals & triangles =====================
      if (iso_vertices > 0 || iso_triangles > 0) {
        #pragma omp for schedule(dynamic, 1) nowait
        for (int64_t k = 0; k < static_cast<int64_t>(nz); ++k) {
          const size_t slice_base = static_cast<size_t>(k) * ny;
          const bool has_k1 = (k < static_cast<int64_t>(nz - 1));
          const bool slice_has_verts =
              (edge_meta_data[slice_base].x_ints < edge_meta_data[slice_base + ny].x_ints);
          const bool slice_has_tris =
              has_k1 && (edge_meta_data[slice_base].num_tris <
                         edge_meta_data[slice_base + ny].num_tris);
          if (!slice_has_verts && !slice_has_tris) continue;

          const float fk = static_cast<float>(k);
          const bool k_int_xy = (k >= 1 && k <= static_cast<int64_t>(nz - 2));
          const bool k_int_z = (k >= 1 && k <= static_cast<int64_t>(nz - 3));
          const Data_Type *slice_ptr = grid + static_cast<GIndex>(k) * zs;

          for (AIndex j = 0; j < ny; ++j) {
            const size_t r0 = slice_base + j;
            const EdgeMetaData &m0 = edge_meta_data[r0];
            const EdgeMetaData &m_next = edge_meta_data[r0 + 1];
            const uint64_t *b0 = &x_bits[r0 * words_per_row];
            const float fj = static_cast<float>(j);

            // --- 1. Sequential X-vertex stream for row (j, k) ---
            if (m0.x_ints < m0.y_ints) {
              const Data_Type *row_ptr = slice_ptr + static_cast<GIndex>(j) * ys;
              float *vout = output_vertices + static_cast<size_t>(m0.x_ints) * 3u;
              float *nout = ComputeNormals
                  ? (output_normals + static_cast<size_t>(m0.x_ints) * 3u)
                  : nullptr;
              const bool jk_int = k_int_xy && (j >= 1 && j <= ny - 2);
              const size_t w0 = m0.x_wmin;
              const size_t w1 = m0.x_wmax;

              for (size_t w = w0; w < w1; ++w) {
                const uint64_t cur = b0[w];
                const uint64_t nb = (w + 1 < words_per_row) ? (b0[w + 1] & 1ULL) : 0ULL;
                const uint64_t emask = (w + 1 == edge_words) ? last_emask : ~uint64_t(0);
                uint64_t cuts = (cur ^ ((cur >> 1) | (nb << 63))) & emask;
                if (cuts == 0) continue;

                if (ComputeNormals && jk_int && w > 0 && w + 1 < edge_words) {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + xs;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    vout[0] = static_cast<float>(i) + t;
                    vout[1] = fj;
                    vout[2] = fk;
                    vout += 3;
                    emit_interior_axis_normal<0, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                    nout += 3;
                  }
                } else {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + xs;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    const float vx = static_cast<float>(i) + t;
                    vout[0] = vx;
                    vout[1] = fj;
                    vout[2] = fk;
                    vout += 3;
                    if (ComputeNormals) {
                      if (jk_int && i >= 1 && i <= nx - 3) {
                        emit_interior_axis_normal<0, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                      } else {
                        emit_boundary_axis_normal<0>(ga, gb, i, j, static_cast<AIndex>(k),
                                                     vx, fj, fk, t, nout);
                      }
                      nout += 3;
                    }
                  }
                }
              }
            }

            // --- 2. Sequential Y-vertex stream for row (j, k) ---
            if (m0.y_ints < m0.z_ints) {
              const Data_Type *row_ptr = slice_ptr + static_cast<GIndex>(j) * ys;
              const uint64_t *b1 = &x_bits[(r0 + 1) * words_per_row];
              float *vout = output_vertices + static_cast<size_t>(m0.y_ints) * 3u;
              float *nout = ComputeNormals
                  ? (output_normals + static_cast<size_t>(m0.y_ints) * 3u)
                  : nullptr;
              const bool jk_int = k_int_xy && (j >= 1 && j <= ny - 3);

              for (size_t w = 0; w < words_per_row; ++w) {
                uint64_t cuts = b0[w] ^ b1[w];
                if (cuts == 0) continue;

                if (ComputeNormals && jk_int && w > 0 && w + 1 < words_per_row) {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + ys;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    vout[0] = static_cast<float>(i);
                    vout[1] = fj + t;
                    vout[2] = fk;
                    vout += 3;
                    emit_interior_axis_normal<1, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                    nout += 3;
                  }
                } else {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + ys;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    const float fi = static_cast<float>(i);
                    const float vy = fj + t;
                    vout[0] = fi;
                    vout[1] = vy;
                    vout[2] = fk;
                    vout += 3;
                    if (ComputeNormals) {
                      if (jk_int && i >= 1 && i <= nx - 2) {
                        emit_interior_axis_normal<1, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                      } else {
                        emit_boundary_axis_normal<1>(ga, gb, i, j, static_cast<AIndex>(k),
                                                     fi, vy, fk, t, nout);
                      }
                      nout += 3;
                    }
                  }
                }
              }
            }

            // --- 3. Sequential Z-vertex stream for row (j, k) ---
            if (m0.z_ints < m_next.x_ints) {
              const Data_Type *row_ptr = slice_ptr + static_cast<GIndex>(j) * ys;
              const uint64_t *b2 = &x_bits[(r0 + ny) * words_per_row];
              float *vout = output_vertices + static_cast<size_t>(m0.z_ints) * 3u;
              float *nout = ComputeNormals
                  ? (output_normals + static_cast<size_t>(m0.z_ints) * 3u)
                  : nullptr;
              const bool jk_int = k_int_z && (j >= 1 && j <= ny - 2);

              for (size_t w = 0; w < words_per_row; ++w) {
                uint64_t cuts = b0[w] ^ b2[w];
                if (cuts == 0) continue;

                if (ComputeNormals && jk_int && w > 0 && w + 1 < words_per_row) {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + zs;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    vout[0] = static_cast<float>(i);
                    vout[1] = fj;
                    vout[2] = fk + t;
                    vout += 3;
                    emit_interior_axis_normal<2, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                    nout += 3;
                  }
                } else {
                  while (cuts != 0) {
                    const uint32_t bit = fe_ctz64(cuts);
                    cuts &= cuts - 1;
                    const AIndex i = static_cast<AIndex>((w << 6) + bit);
                    const Data_Type *ga = ContigX ? (row_ptr + i) : (row_ptr + static_cast<GIndex>(i) * xs);
                    const Data_Type *gb = ga + zs;
                    const Data_Type s0 = ga[0];
                    const Data_Type s1 = gb[0];
                    const float t = compute_edge_t(s0, s1, threshold);
                    const float fi = static_cast<float>(i);
                    const float vz = fk + t;
                    vout[0] = fi;
                    vout[1] = fj;
                    vout[2] = vz;
                    vout += 3;
                    if (ComputeNormals) {
                      if (jk_int && i >= 1 && i <= nx - 2) {
                        emit_interior_axis_normal<2, ContigX>(ga, gb, s0, s1, t, xs, ys, zs, nout);
                      } else {
                        emit_boundary_axis_normal<2>(ga, gb, i, j, static_cast<AIndex>(k),
                                                     fi, fj, vz, t, nout);
                      }
                      nout += 3;
                    }
                  }
                }
              }
            }

            // --- 4. Pure-integer triangle stream for voxel row (j, k) ---
            if (has_k1 && j + 1 < ny && m0.num_tris < m_next.num_tris) {
              const size_t r1 = r0 + 1;
              const size_t r2 = r0 + ny;
              const size_t r3 = r2 + 1;
              size_t wL = 0, wR = 0;
              if (!compute_voxel_row_trim(r0, r1, r2, r3, last_w, last_bit_shift, wL, wR)) {
                continue;
              }

              const EdgeMetaData &m1 = edge_meta_data[r1];
              const EdgeMetaData &m2 = edge_meta_data[r2];
              const EdgeMetaData &m3 = edge_meta_data[r3];

              const uint64_t *b1 = &x_bits[r1 * words_per_row];
              const uint64_t *b2 = &x_bits[r2 * words_per_row];
              const uint64_t *b3 = &x_bits[r3 * words_per_row];

              VIndex eIds[12];
              eIds[0] = m0.x_ints;
              eIds[1] = m1.x_ints;
              eIds[2] = m2.x_ints;
              eIds[3] = m3.x_ints;
              eIds[4] = m0.y_ints;
              eIds[5] = eIds[4] + static_cast<VIndex>((b0[0] ^ b1[0]) & 1ULL);
              eIds[6] = m2.y_ints;
              eIds[7] = eIds[6] + static_cast<VIndex>((b2[0] ^ b3[0]) & 1ULL);
              eIds[8] = m0.z_ints;
              eIds[9] = eIds[8] + static_cast<VIndex>((b0[0] ^ b2[0]) & 1ULL);
              eIds[10] = m1.z_ints;
              eIds[11] = eIds[10] + static_cast<VIndex>((b1[0] ^ b3[0]) & 1ULL);

              VIndex *tri_ptr = output_triangles + static_cast<size_t>(m0.num_tris) * 3u;

              for (size_t w = wL; w < wR; ++w) {
                const uint64_t lo0 = b0[w], lo1 = b1[w], lo2 = b2[w], lo3 = b3[w];
                const uint64_t n0 = (w + 1 < words_per_row) ? (b0[w + 1] & 1ULL) : 0ULL;
                const uint64_t n1 = (w + 1 < words_per_row) ? (b1[w + 1] & 1ULL) : 0ULL;
                const uint64_t n2 = (w + 1 < words_per_row) ? (b2[w + 1] & 1ULL) : 0ULL;
                const uint64_t n3 = (w + 1 < words_per_row) ? (b3[w + 1] & 1ULL) : 0ULL;

                const uint64_t hi0 = (lo0 >> 1) | (n0 << 63);
                const uint64_t hi1 = (lo1 >> 1) | (n1 << 63);
                const uint64_t hi2 = (lo2 >> 1) | (n2 << 63);
                const uint64_t hi3 = (lo3 >> 1) | (n3 << 63);

                const uint64_t all_above = lo0 & lo1 & lo2 & lo3 & hi0 & hi1 & hi2 & hi3;
                const uint64_t all_below = ~(lo0 | lo1 | lo2 | lo3 | hi0 | hi1 | hi2 | hi3);
                const uint64_t emask = (w + 1 == edge_words) ? last_emask : ~uint64_t(0);
                uint64_t active = ~(all_above | all_below) & emask;
                if (active == 0) continue;

                uint64_t active_lo = active & ~(uint64_t(1) << 63);
                while (active_lo != 0) {
                  const uint32_t bit = fe_ctz64(active_lo);
                  active_lo &= active_lo - 1;
                  const uint32_t eCase =
                      static_cast<uint32_t>((lo0 >> bit) & 3ULL) |
                      static_cast<uint32_t>(((lo1 >> bit) & 3ULL) << 2) |
                      static_cast<uint32_t>(((lo2 >> bit) & 3ULL) << 4) |
                      static_cast<uint32_t>(((lo3 >> bit) & 3ULL) << 6);
                  emit_and_advance_voxel(eCase, tables, eIds, tri_ptr);
                }
                if (active >> 63) {
                  const uint32_t eCase =
                      static_cast<uint32_t>((lo0 >> 63) | (n0 << 1)) |
                      static_cast<uint32_t>(((lo1 >> 63) | (n1 << 1)) << 2) |
                      static_cast<uint32_t>(((lo2 >> 63) | (n2 << 1)) << 4) |
                      static_cast<uint32_t>(((lo3 >> 63) | (n3 << 1)) << 6);
                  emit_and_advance_voxel(eCase, tables, eIds, tri_ptr);
                }
              }
            }
          }
        }
      } // end if (iso_vertices > 0 || iso_triangles > 0)

      // ===================== 4B: Shared-vertex cap corner vertices =====================
      if (do_cap_faces && total_vertices > iso_vertices) {
        #pragma omp for schedule(dynamic, 4) nowait
        for (int64_t k = 0; k < static_cast<int64_t>(nz); ++k) {
          const size_t slice_base = static_cast<size_t>(k) * ny;
          if (edge_meta_data[slice_base].cap_v == edge_meta_data[slice_base + ny].cap_v) {
            continue;
          }
          const bool z_bnd = (k == 0 || k == static_cast<int64_t>(nz - 1));
          const float fz = static_cast<float>(k);
          const float gzb = (k == 0) ? 1.0f : (k == static_cast<int64_t>(nz - 1) ? -1.0f : 0.0f);

          for (AIndex j = 0; j < ny; ++j) {
            const size_t r = slice_base + j;
            VIndex vid = edge_meta_data[r].cap_v;
            if (vid == edge_meta_data[r + 1].cap_v) continue;

            const float fy = static_cast<float>(j);
            const float gyb = (j == 0) ? 1.0f : (j == ny - 1 ? -1.0f : 0.0f);
            const bool full_bnd = z_bnd || (j == 0 || j == ny - 1);
            const uint64_t *rb = &x_bits[r * words_per_row];
            float *vout = output_vertices + static_cast<size_t>(vid) * 3u;
            float *nout = ComputeNormals
                ? (output_normals + static_cast<size_t>(vid) * 3u)
                : nullptr;

            if (full_bnd) {
              for (size_t w = 0; w < words_per_row; ++w) {
                uint64_t bits = rb[w];
                while (bits != 0) {
                  const uint32_t bit = fe_ctz64(bits);
                  bits &= bits - 1;
                  const AIndex i = static_cast<AIndex>((w << 6) + bit);
                  vout[0] = static_cast<float>(i);
                  vout[1] = fy;
                  vout[2] = fz;
                  vout += 3;
                  if (ComputeNormals) {
                    const float gxb = (i == 0) ? 1.0f : (i == nx - 1 ? -1.0f : 0.0f);
                    write_normalized_neg_grad(gxb, gyb, gzb, nout);
                    nout += 3;
                  }
                }
              }
            } else {
              if (rb[0] & 1ULL) {
                vout[0] = 0.0f; vout[1] = fy; vout[2] = fz;
                vout += 3;
                if (ComputeNormals) {
                  nout[0] = -1.0f; nout[1] = 0.0f; nout[2] = 0.0f;
                  nout += 3;
                }
              }
              if ((rb[last_w] >> last_bit_shift) & 1ULL) {
                vout[0] = static_cast<float>(nx - 1); vout[1] = fy; vout[2] = fz;
                if (ComputeNormals) {
                  nout[0] = 1.0f; nout[1] = 0.0f; nout[2] = 0.0f;
                }
              }
            }
          }
        }
      }

      // ===================== 4C: Manifold shared-vertex cap triangles =====================
      if (do_cap_faces && total_triangles > iso_triangles) {
        const CapCaseTable &ctbl = get_cap_table();

        #pragma omp for schedule(dynamic, 4) nowait
        for (int64_t j = 0; j < static_cast<int64_t>(ny - 1); ++j) {
          if (cap_f0_tris[j] < cap_f0_tris[j + 1]) {
            emit_cap_xstrip<0>(static_cast<size_t>(j), static_cast<size_t>(j + 1),
                               output_triangles + static_cast<size_t>(cap_f0_tris[j]) * 3u,
                               last_emask);
          }
          if (cap_f5_tris[j] < cap_f5_tris[j + 1]) {
            const size_t base = static_cast<size_t>(nz - 1) * ny;
            emit_cap_xstrip<5>(base + static_cast<size_t>(j),
                               base + static_cast<size_t>(j + 1),
                               output_triangles + static_cast<size_t>(cap_f5_tris[j]) * 3u,
                               last_emask);
          }
        }

        #pragma omp for schedule(dynamic, 4)
        for (int64_t k = 0; k < static_cast<int64_t>(nz - 1); ++k) {
          const size_t rk0 = static_cast<size_t>(k) * ny;
          const size_t rk1 = rk0 + ny;

          if (cap_f1_tris[k] < cap_f1_tris[k + 1]) {
            emit_cap_xstrip<1>(rk0, rk1,
                               output_triangles + static_cast<size_t>(cap_f1_tris[k]) * 3u,
                               last_emask);
          }
          if (cap_f3_tris[k] < cap_f3_tris[k + 1]) {
            emit_cap_xstrip<3>(rk0 + (ny - 1), rk1 + (ny - 1),
                               output_triangles + static_cast<size_t>(cap_f3_tris[k]) * 3u,
                               last_emask);
          }

          if (cap_f4_tris[k] < cap_f4_tris[k + 1]) {
            VIndex *tp = output_triangles + static_cast<size_t>(cap_f4_tris[k]) * 3u;
            for (AIndex j = 0; j < ny - 1; ++j) {
              const size_t r0 = rk0 + j;
              const size_t r1 = r0 + 1;
              const size_t r2 = rk1 + j;
              const size_t r3 = r2 + 1;
              const uint32_t c0 = static_cast<uint32_t>(x_bits[r1 * words_per_row] & 1ULL);
              const uint32_t c1 = static_cast<uint32_t>(x_bits[r3 * words_per_row] & 1ULL);
              const uint32_t c2 = static_cast<uint32_t>(x_bits[r2 * words_per_row] & 1ULL);
              const uint32_t c3 = static_cast<uint32_t>(x_bits[r0 * words_per_row] & 1ULL);
              const uint32_t fbits = c0 | (c1 << 1) | (c2 << 2) | (c3 << 3);
              if (fbits == 0) continue;

              VIndex local[8] = {
                  edge_meta_data[r1].z_ints,
                  edge_meta_data[r2].y_ints,
                  edge_meta_data[r0].z_ints,
                  edge_meta_data[r0].y_ints,
                  edge_meta_data[r1].cap_v,
                  edge_meta_data[r3].cap_v,
                  edge_meta_data[r2].cap_v,
                  edge_meta_data[r0].cap_v};
              const unsigned char *tc = ctbl.cases[fbits];
              const int nt = tc[0];
              for (int t = 0; t < nt; ++t) {
                tp[0] = local[tc[1 + t * 3]];
                tp[1] = local[tc[2 + t * 3]];
                tp[2] = local[tc[3 + t * 3]];
                tp += 3;
              }
            }
          }

          if (cap_f2_tris[k] < cap_f2_tris[k + 1]) {
            VIndex *tp = output_triangles + static_cast<size_t>(cap_f2_tris[k]) * 3u;
            for (AIndex j = 0; j < ny - 1; ++j) {
              const size_t r0 = rk0 + j;
              const size_t r1 = r0 + 1;
              const size_t r2 = rk1 + j;
              const size_t r3 = r2 + 1;
              const uint32_t c0 = static_cast<uint32_t>((x_bits[r0 * words_per_row + last_w] >> last_bit_shift) & 1ULL);
              const uint32_t c1 = static_cast<uint32_t>((x_bits[r2 * words_per_row + last_w] >> last_bit_shift) & 1ULL);
              const uint32_t c2 = static_cast<uint32_t>((x_bits[r3 * words_per_row + last_w] >> last_bit_shift) & 1ULL);
              const uint32_t c3 = static_cast<uint32_t>((x_bits[r1 * words_per_row + last_w] >> last_bit_shift) & 1ULL);
              const uint32_t fbits = c0 | (c1 << 1) | (c2 << 2) | (c3 << 3);
              if (fbits == 0) continue;

              VIndex local[8] = {
                  edge_meta_data[r0 + 1].x_ints - 1,
                  edge_meta_data[r2].z_ints - 1,
                  edge_meta_data[r1 + 1].x_ints - 1,
                  edge_meta_data[r0].z_ints - 1,
                  edge_meta_data[r0 + 1].cap_v - 1,
                  edge_meta_data[r2 + 1].cap_v - 1,
                  edge_meta_data[r3 + 1].cap_v - 1,
                  edge_meta_data[r1 + 1].cap_v - 1};
              const unsigned char *tc = ctbl.cases[fbits];
              const int nt = tc[0];
              for (int t = 0; t < nt; ++t) {
                tp[0] = local[tc[1 + t * 3]];
                tp[1] = local[tc[2 + t * 3]];
                tp[2] = local[tc[3 + t * 3]];
                tp += 3;
              }
            }
          }
        }
      }
    } // end omp parallel
  }
};

// ----------------------------------------------------------------------------
// Factory wrapper class implementing Contour_Surface
// ----------------------------------------------------------------------------
template <class Data_Type>
class FlyingEdgesSurfaceWrapper : public Contour_Surface {
 public:
  FlyingEdgesSurfaceWrapper(const Data_Type *grid, const AIndex size[3],
                            const GIndex stride[3], float threshold,
                            bool cap_faces)
      : impl(grid, size, stride, threshold, cap_faces),
        last_vertices(nullptr) {}

  virtual ~FlyingEdgesSurfaceWrapper() {}

  virtual VIndex vertex_count() { return impl.vertex_count(); }
  virtual TIndex triangle_count() { return impl.triangle_count(); }

  virtual void geometry(float *vertex_xyz, VIndex *triangle_vertex_indices) {
    impl.generate(vertex_xyz, triangle_vertex_indices);
    last_vertices = vertex_xyz;
  }

  virtual void normals(float *normals_xyz) {
    impl.normals(normals_xyz, last_vertices);
  }

  virtual void geometry_with_normals(float *vertex_xyz,
                                     VIndex *triangle_vertex_indices,
                                     float *normals_xyz) {
    impl.generate_with_normals(vertex_xyz, triangle_vertex_indices, normals_xyz);
    last_vertices = vertex_xyz;
  }

 private:
  FlyingEdgesSurface<Data_Type> impl;
  float *last_vertices;
};

} // namespace FlyingEdges

#endif // FLYING_EDGES_HEADER_INCLUDED
