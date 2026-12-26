#pragma once

#include <flatnav/util/SimdUtils.h>

namespace flatnav::util {

#if defined(USE_AVX512)

static float compute_ip_avx512(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();
  __m512 sum2 = _mm512_setzero_ps();
  __m512 sum3 = _mm512_setzero_ps();

  size_t i = 0;
  for (; i + 64 <= dimension; i += 64) {
    sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(pointer_x + i), _mm512_loadu_ps(pointer_y + i), sum0);
    sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(pointer_x + i + 16), _mm512_loadu_ps(pointer_y + i + 16), sum1);
    sum2 = _mm512_fmadd_ps(_mm512_loadu_ps(pointer_x + i + 32), _mm512_loadu_ps(pointer_y + i + 32), sum2);
    sum3 = _mm512_fmadd_ps(_mm512_loadu_ps(pointer_x + i + 48), _mm512_loadu_ps(pointer_y + i + 48), sum3);
  }
  sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));

  for (; i + 16 <= dimension; i += 16) {
    sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(pointer_x + i), _mm512_loadu_ps(pointer_y + i), sum0);
  }

  if (i < dimension) {
    __mmask16 mask = static_cast<__mmask16>((1u << (dimension - i)) - 1u);
    __m512 vx = _mm512_maskz_loadu_ps(mask, pointer_x + i);
    __m512 vy = _mm512_maskz_loadu_ps(mask, pointer_y + i);
    sum0 = _mm512_fmadd_ps(vx, vy, sum0);
  }

  float total = _mm512_reduce_add_ps(sum0);
  return 1.0f - total;
}

static inline __m512i madd_acc_epi16_ip_avx512(__m512i acc, __m512i a, __m512i b) {
#if defined(USE_AVX512VNNI)
  return _mm512_dpwssd_epi32(acc, a, b);
#else
  return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b));
#endif
}

// Computes the inner product distance (1 - dot) between two int8 vectors using
// AVX512BW.
static float compute_ip_avx512_int8(const void* x, const void* y, const size_t& dimension) {
  const int8_t* pointer_x = static_cast<const int8_t*>(x);
  const int8_t* pointer_y = static_cast<const int8_t*>(y);

  __m512i sum0 = _mm512_setzero_si512();
  __m512i sum1 = _mm512_setzero_si512();
  size_t i = 0;

  for (; i + 64 <= dimension; i += 64) {
    __m512i a0 = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b0 = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    __m512i a1 = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i + 32)));
    __m512i b1 = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i + 32)));

    sum0 = madd_acc_epi16_ip_avx512(sum0, a0, b0);
    sum1 = madd_acc_epi16_ip_avx512(sum1, a1, b1);
  }
  sum0 = _mm512_add_epi32(sum0, sum1);

  if (i + 32 <= dimension) {
    __m512i a = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    sum0 = madd_acc_epi16_ip_avx512(sum0, a, b);
    i += 32;
  }

  int32_t partial_sum = 0;
#if defined(__AVX512VL__) && defined(USE_AVX512BW)
  if (i < dimension) {
    __mmask32 mask = static_cast<__mmask32>((1ull << (dimension - i)) - 1ull);
    __m512i a = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_x + i));
    __m512i b = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_y + i));
    sum0 = madd_acc_epi16_ip_avx512(sum0, a, b);
  }
#else
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }
#endif

  int32_t total = _mm512_reduce_add_epi32(sum0);
  float dot = static_cast<float>(total + partial_sum);
  return 1.0f - dot;
}

// Computes the inner product distance (1 - dot) between two uint8 vectors
// using AVX512BW.
static float compute_ip_avx512_uint8(const void* x, const void* y, const size_t& dimension) {
  const uint8_t* pointer_x = static_cast<const uint8_t*>(x);
  const uint8_t* pointer_y = static_cast<const uint8_t*>(y);

  __m512i sum0 = _mm512_setzero_si512();
  __m512i sum1 = _mm512_setzero_si512();
  size_t i = 0;

  for (; i + 64 <= dimension; i += 64) {
    __m512i a0 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b0 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    __m512i a1 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i + 32)));
    __m512i b1 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i + 32)));

    sum0 = madd_acc_epi16_ip_avx512(sum0, a0, b0);
    sum1 = madd_acc_epi16_ip_avx512(sum1, a1, b1);
  }
  sum0 = _mm512_add_epi32(sum0, sum1);

  if (i + 32 <= dimension) {
    __m512i a = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    sum0 = madd_acc_epi16_ip_avx512(sum0, a, b);
    i += 32;
  }

  int32_t partial_sum = 0;
#if defined(__AVX512VL__) && defined(USE_AVX512BW)
  if (i < dimension) {
    __mmask32 mask = static_cast<__mmask32>((1ull << (dimension - i)) - 1ull);
    __m512i a = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_x + i));
    __m512i b = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_y + i));
    sum0 = madd_acc_epi16_ip_avx512(sum0, a, b);
  }
#else
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }
#endif

  int32_t total = _mm512_reduce_add_epi32(sum0);
  float dot = static_cast<float>(total + partial_sum);
  return 1.0f - dot;
}

#endif  // USE_AVX512

#if defined(USE_AVX)

static inline float hsum256_ps_ip(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_ss(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32_ip(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

static inline __m256 fmadd_ps_ip_avx(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static float compute_ip_avx(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 32 <= dimension; i += 32) {
    sum0 = fmadd_ps_ip_avx(_mm256_loadu_ps(pointer_x + i), _mm256_loadu_ps(pointer_y + i), sum0);
    sum1 = fmadd_ps_ip_avx(_mm256_loadu_ps(pointer_x + i + 8), _mm256_loadu_ps(pointer_y + i + 8), sum1);
    sum2 = fmadd_ps_ip_avx(_mm256_loadu_ps(pointer_x + i + 16), _mm256_loadu_ps(pointer_y + i + 16), sum2);
    sum3 = fmadd_ps_ip_avx(_mm256_loadu_ps(pointer_x + i + 24), _mm256_loadu_ps(pointer_y + i + 24), sum3);
  }
  sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

  for (; i + 8 <= dimension; i += 8) {
    sum0 = fmadd_ps_ip_avx(_mm256_loadu_ps(pointer_x + i), _mm256_loadu_ps(pointer_y + i), sum0);
  }

  float total = hsum256_ps_ip(sum0);
  for (; i < dimension; ++i) {
    total += pointer_x[i] * pointer_y[i];
  }
  return 1.0f - total;
}

static float compute_ip_avx_4aligned(const void* x, const void* y, const size_t& dimension) {

  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  const float* first_chunk_end = pointer_x + (dimension >> 4 << 4);
  const float* second_chunk_end = pointer_x + (dimension >> 2 << 2);

  simd8float32 v1, v2;
  simd8float32 sum(0.0f);

  while (pointer_x != first_chunk_end) {
    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 8;
    pointer_y += 8;
  }

  // TODO: See if we can reduce this to fewer instructions
  simd4float32 aggregate = simd4float32(sum.get_low()) + simd4float32(sum.get_high());
  simd4float32 v1_residual, v2_residual;

  while (pointer_x != second_chunk_end) {
    v1_residual.loadu(pointer_x);
    v2_residual.loadu(pointer_y);
    aggregate += (v1_residual * v2_residual);
    pointer_x += 4;
    pointer_y += 4;
  }

  float total = aggregate.reduce_add();
  return 1.0f - total;
}

// Computes the inner product distance (1 - dot) between two int8 vectors using
// AVX2.
//
// Strategy: load 32 int8 values per
// iteration, split each 256-bit register into its two 128-bit halves, and
// sign-extend each half from 16 x int8 to 16 x int16 in a 256-bit register
// using _mm256_cvtepi8_epi16 (AVX2).
//
// The dot product is accumulated via _mm256_madd_epi16(a_half, b_half), which
// multiplies adjacent int16 pairs and horizontally sums them into int32:
//   (a[0]*b[0] + a[1]*b[1], a[2]*b[2] + a[3]*b[3], ...)
//
// Why not use _mm256_maddubs_epi16? That instruction expects one unsigned and
// one signed operand. For two signed int8 vectors, you'd need to take abs() of
// one and flip the sign of the other — but int8 value -128 cannot be negated
// (it stays -128 due to two's complement), causing incorrect results.
//
// Two separate int32 accumulators (low/high) exploit instruction-level
// parallelism — the CPU can retire independent addition chains in parallel.
//
// Returns 1.0f - dot_product to match the inner product distance convention.
static float compute_ip_avx2_int8(const void* x, const void* y, const size_t& dimension) {
  const int8_t* pointer_x = static_cast<const int8_t*>(x);
  const int8_t* pointer_y = static_cast<const int8_t*>(y);

  __m256i sum0 = _mm256_setzero_si256();
  __m256i sum1 = _mm256_setzero_si256();
  __m256i sum2 = _mm256_setzero_si256();
  __m256i sum3 = _mm256_setzero_si256();
  size_t i = 0;

  for (; i + 64 <= dimension; i += 64) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i + 32));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i + 32));

    sum0 = _mm256_add_epi32(
        sum0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a0)),
                                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0))));
    sum1 = _mm256_add_epi32(
        sum1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a0, 1)),
                                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1))));
    sum2 = _mm256_add_epi32(
        sum2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a1)),
                                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    sum3 = _mm256_add_epi32(
        sum3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a1, 1)),
                                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1))));
  }
  __m256i sum_lo = _mm256_add_epi32(sum0, sum2);
  __m256i sum_hi = _mm256_add_epi32(sum1, sum3);

  if (i + 32 <= dimension) {
    __m256i a_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));

    sum_lo = _mm256_add_epi32(
        sum_lo, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a_i8)),
                                  _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b_i8))));
    sum_hi = _mm256_add_epi32(
        sum_hi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a_i8, 1)),
                                  _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b_i8, 1))));
    i += 32;
  }

  if (i + 16 <= dimension) {
    __m128i a_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i b_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));
    sum_lo = _mm256_add_epi32(
        sum_lo, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_i8), _mm256_cvtepi8_epi16(b_i8)));
    i += 16;
  }

  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }

  float dot = static_cast<float>(hsum256_epi32_ip(_mm256_add_epi32(sum_lo, sum_hi)) + partial_sum);
  return 1.0f - dot;
}

static float compute_ip_avx2_uint8(const void* x, const void* y, const size_t& dimension) {
  const uint8_t* pointer_x = static_cast<const uint8_t*>(x);
  const uint8_t* pointer_y = static_cast<const uint8_t*>(y);

  __m256i sum0 = _mm256_setzero_si256();
  __m256i sum1 = _mm256_setzero_si256();
  __m256i sum2 = _mm256_setzero_si256();
  __m256i sum3 = _mm256_setzero_si256();
  size_t i = 0;

  for (; i + 64 <= dimension; i += 64) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i + 32));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i + 32));

    sum0 = _mm256_add_epi32(
        sum0, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a0)),
                                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b0))));
    sum1 = _mm256_add_epi32(
        sum1, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a0, 1)),
                                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b0, 1))));
    sum2 = _mm256_add_epi32(
        sum2, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a1)),
                                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b1))));
    sum3 = _mm256_add_epi32(
        sum3, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a1, 1)),
                                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b1, 1))));
  }
  __m256i sum_lo = _mm256_add_epi32(sum0, sum2);
  __m256i sum_hi = _mm256_add_epi32(sum1, sum3);

  if (i + 32 <= dimension) {
    __m256i a_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));

    sum_lo = _mm256_add_epi32(
        sum_lo, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a_u8)),
                                  _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b_u8))));
    sum_hi = _mm256_add_epi32(
        sum_hi, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a_u8, 1)),
                                  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b_u8, 1))));
    i += 32;
  }

  if (i + 16 <= dimension) {
    __m128i a_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i b_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));
    sum_lo = _mm256_add_epi32(
        sum_lo, _mm256_madd_epi16(_mm256_cvtepu8_epi16(a_u8), _mm256_cvtepu8_epi16(b_u8)));
    i += 16;
  }

  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }

  float dot = static_cast<float>(hsum256_epi32_ip(_mm256_add_epi32(sum_lo, sum_hi)) + partial_sum);
  return 1.0f - dot;
}

#endif  // USE_AVX

#if defined(USE_SSE)

static float compute_ip_sse(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  const float* end_x = pointer_x + (dimension >> 4 << 4);
  __m128 sum0 = _mm_setzero_ps();
  __m128 sum1 = _mm_setzero_ps();
  __m128 sum2 = _mm_setzero_ps();
  __m128 sum3 = _mm_setzero_ps();

  while (pointer_x != end_x) {
    sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_loadu_ps(pointer_x), _mm_loadu_ps(pointer_y)));
    sum1 = _mm_add_ps(sum1, _mm_mul_ps(_mm_loadu_ps(pointer_x + 4), _mm_loadu_ps(pointer_y + 4)));
    sum2 = _mm_add_ps(sum2, _mm_mul_ps(_mm_loadu_ps(pointer_x + 8), _mm_loadu_ps(pointer_y + 8)));
    sum3 = _mm_add_ps(sum3, _mm_mul_ps(_mm_loadu_ps(pointer_x + 12), _mm_loadu_ps(pointer_y + 12)));
    pointer_x += 16;
    pointer_y += 16;
  }

  __m128 s = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
  s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_ss(s, _mm_movehl_ps(s, s));
  return 1.0f - _mm_cvtss_f32(s);
}

static float compute_ip_sse_4aligned(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);
  const float* first_chunk_end = pointer_x + (dimension >> 4 << 4);
  const float* second_chunk_end = pointer_x + (dimension >> 2 << 2);

  simd4float32 v1, v2;
  simd4float32 sum(0.0f);
  while (pointer_x != first_chunk_end) {
    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 4;
    pointer_y += 4;

    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 4;
    pointer_y += 4;

    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 4;
    pointer_y += 4;

    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 4;
    pointer_y += 4;
  }

  while (pointer_x != second_chunk_end) {
    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    sum += (v1 * v2);
    pointer_x += 4;
    pointer_y += 4;
  }

  float total = sum.reduce_add();
  return 1.0f - total;
}

#if defined(USE_SSE4_1)

// Computes the inner product distance (1 - dot) between two int8 vectors using
// SSE4.1.
//
// Strategy: load 16 int8 values per iteration from each vector. Since
// _mm_cvtepi8_epi16 (SSE4.1) only sign-extends the LOW 8 bytes of a 128-bit
// register, we must process each 16-byte load in two halves:
//   - Low 8 bytes: _mm_cvtepi8_epi16(v) directly
//   - High 8 bytes: _mm_cvtepi8_epi16(_mm_srli_si128(v, 8)) — shift high bytes
//     down first
//
// For each half, _mm_madd_epi16(a_half, b_half) multiplies adjacent int16 pairs
// and sums them into int32: (a[0]*b[0] + a[1]*b[1], a[2]*b[2] + a[3]*b[3]).
//
// Unlike L2, we cannot subtract first and square — for inner product we need
// both vectors independently sign-extended before cross-multiplication.
//
// Returns 1.0f - dot_product to match the inner product distance convention.
static float compute_ip_sse_int8(const void* x, const void* y, const size_t& dimension) {
  const int8_t* pointer_x = static_cast<const int8_t*>(x);
  const int8_t* pointer_y = static_cast<const int8_t*>(y);

  __m128i sum = _mm_setzero_si128();
  size_t aligned_dimension = dimension & ~0xF;  // round down to multiple of 16
  size_t i = 0;

  for (; i < aligned_dimension; i += 16) {
    __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));

    // Low 8 bytes: sign-extend int8 → int16, then multiply-and-add
    __m128i x_lo = _mm_cvtepi8_epi16(vx);
    __m128i y_lo = _mm_cvtepi8_epi16(vy);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(x_lo, y_lo));

    // High 8 bytes: shift down, sign-extend, then multiply-and-add
    __m128i x_hi = _mm_cvtepi8_epi16(_mm_srli_si128(vx, 8));
    __m128i y_hi = _mm_cvtepi8_epi16(_mm_srli_si128(vy, 8));
    sum = _mm_add_epi32(sum, _mm_madd_epi16(x_hi, y_hi));
  }

  // Scalar tail for remaining elements
  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }

  // Horizontal reduction: sum the 4 int32 lanes
  int32_t buffer[4];
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), sum);
  float dot = static_cast<float>(buffer[0] + buffer[1] + buffer[2] + buffer[3] + partial_sum);
  return 1.0f - dot;
}

// Computes the inner product distance (1 - dot) between two uint8 vectors
// using SSE4.1.
//
// Strategy: load 16 uint8 values per iteration, zero-extend each 8-byte half
// from uint8 to int16 via _mm_cvtepu8_epi16 (SSE4.1). The dot product is
// accumulated via _mm_madd_epi16(a_half, b_half).
//
// _mm_cvtepu8_epi16 only zero-extends the LOW 8 bytes of a 128-bit register.
// We process the high 8 bytes by shifting them down with _mm_srli_si128(v, 8)
// before zero-extending.
//
// Returns 1.0f - dot_product to match the inner product distance convention.
static float compute_ip_sse_uint8(const void* x, const void* y, const size_t& dimension) {
  const uint8_t* pointer_x = static_cast<const uint8_t*>(x);
  const uint8_t* pointer_y = static_cast<const uint8_t*>(y);

  __m128i sum = _mm_setzero_si128();
  size_t aligned_dimension = dimension & ~0xF;  // round down to multiple of 16
  size_t i = 0;

  for (; i < aligned_dimension; i += 16) {
    __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));

    // Low 8 bytes: zero-extend uint8 → int16, then multiply-and-add
    __m128i x_lo = _mm_cvtepu8_epi16(vx);
    __m128i y_lo = _mm_cvtepu8_epi16(vy);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(x_lo, y_lo));

    // High 8 bytes: shift down, zero-extend, then multiply-and-add
    __m128i x_hi = _mm_cvtepu8_epi16(_mm_srli_si128(vx, 8));
    __m128i y_hi = _mm_cvtepu8_epi16(_mm_srli_si128(vy, 8));
    sum = _mm_add_epi32(sum, _mm_madd_epi16(x_hi, y_hi));
  }

  // Scalar tail for remaining elements
  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    partial_sum += static_cast<int32_t>(pointer_x[i]) * static_cast<int32_t>(pointer_y[i]);
  }

  // Horizontal reduction: sum the 4 int32 lanes
  int32_t buffer[4];
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), sum);
  float dot = static_cast<float>(buffer[0] + buffer[1] + buffer[2] + buffer[3] + partial_sum);
  return 1.0f - dot;
}

#endif  // USE_SSE4_1

static float compute_ip_sse_residual_16(const void* x, const void* y, const size_t& dimension) {
  size_t aligned_dimension = dimension >> 4 << 4;
  size_t residual_dimension = dimension - aligned_dimension;

  // We need to subtract 1.0f from the result, and then multiply by -1.0f
  // in order to get the actual dot product.
  float first_chunk_sum = compute_ip_sse(x, y, aligned_dimension);
  first_chunk_sum -= 1.0f;
  first_chunk_sum *= -1.0f;

  float residual_sum = 0.0f;
  const float* pointer_x = static_cast<const float*>(x) + aligned_dimension;
  const float* pointer_y = static_cast<const float*>(y) + aligned_dimension;
  for (size_t i = 0; i < residual_dimension; i++) {
    residual_sum += pointer_x[i] * pointer_y[i];
  }
  return 1.0f - (first_chunk_sum + residual_sum);
}

static float compute_ip_sse_residual_4(const void* x, const void* y, const size_t& dimension) {
  size_t aligned_dimension = dimension >> 2 << 2;
  size_t residual_dimension = dimension - aligned_dimension;

  // We need to subtract 1.0f from the result, and then multiply by -1.0f
  // in order to get the actual dot product.
  float first_chunk_sum = compute_ip_sse_4aligned(x, y, aligned_dimension);
  first_chunk_sum -= 1.0f;
  first_chunk_sum *= -1.0f;

  float residual_sum = 0.0f;
  const float* pointer_x = static_cast<const float*>(x) + aligned_dimension;
  const float* pointer_y = static_cast<const float*>(y) + aligned_dimension;
  for (size_t i = 0; i < residual_dimension; i++) {
    residual_sum += pointer_x[i] * pointer_y[i];
  }
  return 1.0f - (first_chunk_sum + residual_sum);
}

#endif  // USE_SSE

}  // namespace flatnav::util
