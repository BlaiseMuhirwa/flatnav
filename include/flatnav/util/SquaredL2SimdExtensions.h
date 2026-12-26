#pragma once

#include <flatnav/util/SimdUtils.h>

namespace flatnav::util {

#if defined(USE_AVX512)
static float compute_l2_avx512(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();
  __m512 sum2 = _mm512_setzero_ps();
  __m512 sum3 = _mm512_setzero_ps();

  size_t i = 0;
  for (; i + 64 <= dimension; i += 64) {
    __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(pointer_x + i), _mm512_loadu_ps(pointer_y + i));
    __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(pointer_x + i + 16), _mm512_loadu_ps(pointer_y + i + 16));
    __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(pointer_x + i + 32), _mm512_loadu_ps(pointer_y + i + 32));
    __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(pointer_x + i + 48), _mm512_loadu_ps(pointer_y + i + 48));
    sum0 = _mm512_fmadd_ps(d0, d0, sum0);
    sum1 = _mm512_fmadd_ps(d1, d1, sum1);
    sum2 = _mm512_fmadd_ps(d2, d2, sum2);
    sum3 = _mm512_fmadd_ps(d3, d3, sum3);
  }
  sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));

  for (; i + 16 <= dimension; i += 16) {
    __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(pointer_x + i), _mm512_loadu_ps(pointer_y + i));
    sum0 = _mm512_fmadd_ps(diff, diff, sum0);
  }

  if (i < dimension) {
    __mmask16 mask = static_cast<__mmask16>((1u << (dimension - i)) - 1u);
    __m512 vx = _mm512_maskz_loadu_ps(mask, pointer_x + i);
    __m512 vy = _mm512_maskz_loadu_ps(mask, pointer_y + i);
    __m512 diff = _mm512_sub_ps(vx, vy);
    sum0 = _mm512_fmadd_ps(diff, diff, sum0);
  }

  return _mm512_reduce_add_ps(sum0);
}

static inline __m512i madd_acc_epi16_avx512(__m512i acc, __m512i a, __m512i b) {
#if defined(USE_AVX512VNNI)
  return _mm512_dpwssd_epi32(acc, a, b);
#else
  return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b));
#endif
}

// Computes the squared L2 distance between two uint8 vectors using AVX512BW.
static float compute_l2_avx512_uint8(const void* x, const void* y, const size_t& dimension) {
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

    __m512i d0 = _mm512_sub_epi16(a0, b0);
    __m512i d1 = _mm512_sub_epi16(a1, b1);
    sum0 = madd_acc_epi16_avx512(sum0, d0, d0);
    sum1 = madd_acc_epi16_avx512(sum1, d1, d1);
  }
  sum0 = _mm512_add_epi32(sum0, sum1);

  if (i + 32 <= dimension) {
    __m512i a = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    __m512i diff = _mm512_sub_epi16(a, b);
    sum0 = madd_acc_epi16_avx512(sum0, diff, diff);
    i += 32;
  }

  int32_t partial_sum = 0;
#if defined(__AVX512VL__) && defined(USE_AVX512BW)
  if (i < dimension) {
    __mmask32 mask = static_cast<__mmask32>((1ull << (dimension - i)) - 1ull);
    __m512i a = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_x + i));
    __m512i b = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_y + i));
    __m512i diff = _mm512_sub_epi16(a, b);
    sum0 = madd_acc_epi16_avx512(sum0, diff, diff);
  }
#else
  for (; i < dimension; i++) {
    int diff = static_cast<int>(pointer_x[i]) - static_cast<int>(pointer_y[i]);
    partial_sum += diff * diff;
  }
#endif

  int32_t total = _mm512_reduce_add_epi32(sum0);
  return static_cast<float>(total + partial_sum);
}

// Computes the squared L2 distance between two int8 vectors using AVX512BW.
static float compute_l2_avx512_int8(const void* x, const void* y, const size_t& dimension) {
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

    __m512i d0 = _mm512_sub_epi16(a0, b0);
    __m512i d1 = _mm512_sub_epi16(a1, b1);
    sum0 = madd_acc_epi16_avx512(sum0, d0, d0);
    sum1 = madd_acc_epi16_avx512(sum1, d1, d1);
  }
  sum0 = _mm512_add_epi32(sum0, sum1);

  if (i + 32 <= dimension) {
    __m512i a = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i)));
    __m512i b = _mm512_cvtepi8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i)));
    __m512i diff = _mm512_sub_epi16(a, b);
    sum0 = madd_acc_epi16_avx512(sum0, diff, diff);
    i += 32;
  }

  int32_t partial_sum = 0;
#if defined(__AVX512VL__) && defined(USE_AVX512BW)
  if (i < dimension) {
    __mmask32 mask = static_cast<__mmask32>((1ull << (dimension - i)) - 1ull);
    __m512i a = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_x + i));
    __m512i b = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(mask, pointer_y + i));
    __m512i diff = _mm512_sub_epi16(a, b);
    sum0 = madd_acc_epi16_avx512(sum0, diff, diff);
  }
#else
  for (; i < dimension; i++) {
    int diff = pointer_x[i] - pointer_y[i];
    partial_sum += diff * diff;
  }
#endif

  int32_t total = _mm512_reduce_add_epi32(sum0);
  return static_cast<float>(total + partial_sum);
}

#endif  // USE_AVX512

#if defined(USE_AVX)

static inline float hsum256_ps_l2(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_ss(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32_l2(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

static inline __m256 fmadd_ps_avx(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static float compute_l2_avx2(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 32 <= dimension; i += 32) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pointer_x + i), _mm256_loadu_ps(pointer_y + i));
    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pointer_x + i + 8), _mm256_loadu_ps(pointer_y + i + 8));
    __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(pointer_x + i + 16), _mm256_loadu_ps(pointer_y + i + 16));
    __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(pointer_x + i + 24), _mm256_loadu_ps(pointer_y + i + 24));
    sum0 = fmadd_ps_avx(d0, d0, sum0);
    sum1 = fmadd_ps_avx(d1, d1, sum1);
    sum2 = fmadd_ps_avx(d2, d2, sum2);
    sum3 = fmadd_ps_avx(d3, d3, sum3);
  }
  sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

  for (; i + 8 <= dimension; i += 8) {
    __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(pointer_x + i), _mm256_loadu_ps(pointer_y + i));
    sum0 = fmadd_ps_avx(diff, diff, sum0);
  }

  float total = hsum256_ps_l2(sum0);
  for (; i < dimension; ++i) {
    float diff = pointer_x[i] - pointer_y[i];
    total += diff * diff;
  }
  return total;
}

// Computes the squared L2 distance between two int8 vectors using AVX2.
static float compute_l2_avx2_int8(const void* x, const void* y, const size_t& dimension) {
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

    __m256i d0 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a0)),
                                  _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    __m256i d1 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a0, 1)),
                                  _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0, 1)));
    __m256i d2 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a1)),
                                  _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1)));
    __m256i d3 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a1, 1)),
                                  _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1, 1)));

    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));
    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(d1, d1));
    sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(d2, d2));
    sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(d3, d3));
  }
  __m256i sum_lo = _mm256_add_epi32(sum0, sum2);
  __m256i sum_hi = _mm256_add_epi32(sum1, sum3);

  if (i + 32 <= dimension) {
    __m256i a_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));

    __m256i diff_lo = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a_i8)),
                                       _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b_i8)));
    __m256i diff_hi = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a_i8, 1)),
                                       _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b_i8, 1)));

    sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(diff_lo, diff_lo));
    sum_hi = _mm256_add_epi32(sum_hi, _mm256_madd_epi16(diff_hi, diff_hi));
    i += 32;
  }

  if (i + 16 <= dimension) {
    __m128i a_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i b_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));
    __m256i diff = _mm256_sub_epi16(_mm256_cvtepi8_epi16(a_i8), _mm256_cvtepi8_epi16(b_i8));
    sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(diff, diff));
    i += 16;
  }

  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    int diff = pointer_x[i] - pointer_y[i];
    partial_sum += diff * diff;
  }

  return static_cast<float>(hsum256_epi32_l2(_mm256_add_epi32(sum_lo, sum_hi)) + partial_sum);
}

// Computes the squared L2 distance between two uint8 vectors using AVX2.
static float compute_l2_avx2_uint8(const void* x, const void* y, const size_t& dimension) {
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

    __m256i d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a0)),
                                  _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b0)));
    __m256i d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a0, 1)),
                                  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b0, 1)));
    __m256i d2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a1)),
                                  _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b1)));
    __m256i d3 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a1, 1)),
                                  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b1, 1)));

    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));
    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(d1, d1));
    sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(d2, d2));
    sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(d3, d3));
  }
  __m256i sum_lo = _mm256_add_epi32(sum0, sum2);
  __m256i sum_hi = _mm256_add_epi32(sum1, sum3);

  if (i + 32 <= dimension) {
    __m256i a_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_x + i));
    __m256i b_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer_y + i));

    __m256i diff_lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a_u8)),
                                       _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b_u8)));
    __m256i diff_hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a_u8, 1)),
                                       _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b_u8, 1)));

    sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(diff_lo, diff_lo));
    sum_hi = _mm256_add_epi32(sum_hi, _mm256_madd_epi16(diff_hi, diff_hi));
    i += 32;
  }

  if (i + 16 <= dimension) {
    __m128i a_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i b_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));
    __m256i diff = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a_u8), _mm256_cvtepu8_epi16(b_u8));
    sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(diff, diff));
    i += 16;
  }

  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    int diff = static_cast<int>(pointer_x[i]) - static_cast<int>(pointer_y[i]);
    partial_sum += diff * diff;
  }

  return static_cast<float>(hsum256_epi32_l2(_mm256_add_epi32(sum_lo, sum_hi)) + partial_sum);
}

#endif  // USE_AVX

#if defined(USE_SSE)

static float compute_l2_sse(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  const float* end_x = pointer_x + (dimension >> 4 << 4);
  __m128 sum0 = _mm_setzero_ps();
  __m128 sum1 = _mm_setzero_ps();
  __m128 sum2 = _mm_setzero_ps();
  __m128 sum3 = _mm_setzero_ps();

  while (pointer_x != end_x) {
    __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pointer_x), _mm_loadu_ps(pointer_y));
    __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pointer_x + 4), _mm_loadu_ps(pointer_y + 4));
    __m128 d2 = _mm_sub_ps(_mm_loadu_ps(pointer_x + 8), _mm_loadu_ps(pointer_y + 8));
    __m128 d3 = _mm_sub_ps(_mm_loadu_ps(pointer_x + 12), _mm_loadu_ps(pointer_y + 12));
    sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
    sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
    sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
    sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
    pointer_x += 16;
    pointer_y += 16;
  }

  __m128 s = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
  s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_ss(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(s);
}

#if defined(USE_SSE4_1)

// Computes the squared L2 distance between two int8 vectors using SSE4.1.
//
// Strategy: load 16 int8 values per iteration from each vector, then
// sign-extend each 8-byte half from int8 to int16 BEFORE subtracting.
// This avoids overflow from _mm_sub_epi8: int8 subtraction wraps around
// when the true difference exceeds [-128, 127] (e.g., 127 - (-128) = 255
// wraps to -1 in int8). By extending to int16 first and subtracting there,
// the full difference range [-255, 255] fits safely.
//
// _mm_cvtepi8_epi16 (SSE4.1) only sign-extends the LOW 8 bytes of a 128-bit
// register. We process the high 8 bytes by shifting them down with
// _mm_srli_si128(v, 8) before sign-extending.
//
// After subtraction in int16, _mm_madd_epi16(diff, diff) squares adjacent
// pairs and sums them into int32: (d[0]^2 + d[1]^2, d[2]^2 + d[3]^2, ...).
//
// Accumulation safety: max |diff| = 255, max diff^2 = 65025, and madd produces
// at most 2 * 65025 = 130050 per int32 lane per iteration. int32 overflow
// requires dimension > ~16500, which is well beyond typical int8 vector sizes.
static float compute_l2_sse_int8(const void* x, const void* y, const size_t& dimension) {
  const int8_t* pointer_x = static_cast<const int8_t*>(x);
  const int8_t* pointer_y = static_cast<const int8_t*>(y);

  __m128i sum = _mm_setzero_si128();
  size_t aligned_dimension = dimension & ~0xF;
  size_t i = 0;

  for (; i < aligned_dimension; i += 16) {
    __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));

    // Low 8 bytes: sign-extend int8 → int16, subtract, then square-and-accumulate
    __m128i x_lo = _mm_cvtepi8_epi16(vx);
    __m128i y_lo = _mm_cvtepi8_epi16(vy);
    __m128i diff_lo = _mm_sub_epi16(x_lo, y_lo);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(diff_lo, diff_lo));

    // High 8 bytes: shift down, sign-extend, subtract, then square-and-accumulate
    __m128i x_hi = _mm_cvtepi8_epi16(_mm_srli_si128(vx, 8));
    __m128i y_hi = _mm_cvtepi8_epi16(_mm_srli_si128(vy, 8));
    __m128i diff_hi = _mm_sub_epi16(x_hi, y_hi);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(diff_hi, diff_hi));
  }

  // Scalar tail for remaining elements not divisible by 16
  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    int diff = pointer_x[i] - pointer_y[i];
    partial_sum += diff * diff;
  }

  // Horizontal reduction: sum the 4 int32 lanes
  int32_t buffer[4];
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), sum);
  return static_cast<float>(buffer[0] + buffer[1] + buffer[2] + buffer[3] + partial_sum);
}

// Computes the squared L2 distance between two uint8 vectors using SSE4.1.
//
// Strategy: load 16 uint8 values per iteration, zero-extend each 8-byte half
// from uint8 to int16 via _mm_cvtepu8_epi16 (SSE4.1). After zero-extending
// both vectors, we subtract in int16 and use _mm_madd_epi16(diff, diff) to
// square-and-accumulate into int32.
//
// _mm_cvtepu8_epi16 only zero-extends the LOW 8 bytes of a 128-bit register.
// We process the high 8 bytes by shifting them down with _mm_srli_si128(v, 8)
// before zero-extending.
//
// Handles arbitrary dimensions via a scalar tail loop.
static float compute_l2_sse_uint8(const void* x, const void* y, const size_t& dimension) {
  const uint8_t* pointer_x = static_cast<const uint8_t*>(x);
  const uint8_t* pointer_y = static_cast<const uint8_t*>(y);

  __m128i sum = _mm_setzero_si128();
  size_t aligned_dimension = dimension & ~0xF;  // round down to multiple of 16
  size_t i = 0;

  for (; i < aligned_dimension; i += 16) {
    __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_x + i));
    __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pointer_y + i));

    // Low 8 bytes: zero-extend uint8 → int16, subtract, then square-and-accumulate
    __m128i x_lo = _mm_cvtepu8_epi16(vx);
    __m128i y_lo = _mm_cvtepu8_epi16(vy);
    __m128i diff_lo = _mm_sub_epi16(x_lo, y_lo);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(diff_lo, diff_lo));

    // High 8 bytes: shift down, zero-extend, subtract, then square-and-accumulate
    __m128i x_hi = _mm_cvtepu8_epi16(_mm_srli_si128(vx, 8));
    __m128i y_hi = _mm_cvtepu8_epi16(_mm_srli_si128(vy, 8));
    __m128i diff_hi = _mm_sub_epi16(x_hi, y_hi);
    sum = _mm_add_epi32(sum, _mm_madd_epi16(diff_hi, diff_hi));
  }

  // Scalar tail for remaining elements not divisible by 16
  int32_t partial_sum = 0;
  for (; i < dimension; i++) {
    int diff = static_cast<int>(pointer_x[i]) - static_cast<int>(pointer_y[i]);
    partial_sum += diff * diff;
  }

  // Horizontal reduction: sum the 4 int32 lanes
  int32_t buffer[4];
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), sum);
  return static_cast<float>(buffer[0] + buffer[1] + buffer[2] + buffer[3] + partial_sum);
}

#endif  // USE_SSE4_1

static float compute_l2_sse_4aligned(const void* x, const void* y, const size_t& dimension) {
  const float* pointer_x = static_cast<const float*>(x);
  const float* pointer_y = static_cast<const float*>(y);

  const float* end_x = pointer_x + (dimension >> 2 << 2);
  simd4float32 difference, v1, v2;
  simd4float32 sum(0.0f);

  while (pointer_x != end_x) {
    v1.loadu(pointer_x);
    v2.loadu(pointer_y);
    difference = v1 - v2;
    sum += difference * difference;
    pointer_x += 4;
    pointer_y += 4;
  }

  return sum.reduce_add();
}

static float compute_l2_sse_residual_16(const void* x, const void* y, const size_t& dimension) {

  size_t dimension_aligned = dimension >> 4 << 4;
  float aligned_distance = compute_l2_sse(x, y, dimension_aligned);
  size_t residual_dimension = dimension - dimension_aligned;
  float residual_distance = 0.0f;
  const float* pointer_x = static_cast<const float*>(x) + dimension_aligned;
  const float* pointer_y = static_cast<const float*>(y) + dimension_aligned;
  for (size_t i = 0; i < residual_dimension; i++) {
    float difference = *pointer_x - *pointer_y;
    residual_distance += difference * difference;
    pointer_x++;
    pointer_y++;
  }
  return aligned_distance + residual_distance;
}

static float compute_l2_sse_residual_4(const void* x, const void* y, const size_t& dimension) {
  size_t dimension_aligned = dimension >> 2 << 2;
  float aligned_distance = compute_l2_sse_4aligned(x, y, dimension_aligned);
  size_t residual_dimension = dimension - dimension_aligned;
  float residual_distance = 0.0f;
  const float* pointer_x = static_cast<const float*>(x) + dimension_aligned;
  const float* pointer_y = static_cast<const float*>(y) + dimension_aligned;
  for (size_t i = 0; i < residual_dimension; i++) {
    float difference = *pointer_x - *pointer_y;
    residual_distance += difference * difference;
    pointer_x++;
    pointer_y++;
  }
  return aligned_distance + residual_distance;
}

#endif  // USE_SSE

}  // namespace flatnav::util