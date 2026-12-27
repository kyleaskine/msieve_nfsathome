/*--------------------------------------------------------------------
This source distribution is placed in the public domain by its author,
Jason Papadopoulos. You may use it for any purpose, free of charge,
without having to notify anyone. I disclaim any responsibility for any
errors.

Optionally, please be nice and tell me if you find this source to be
useful. Again optionally, if you add to the functionality present here
please consider making those additions public too, so that others may
benefit from your work.

$Id$
--------------------------------------------------------------------*/

#ifndef _NTT_ENGINE_H_
#define _NTT_ENGINE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(WIN32) || defined(_WIN64)
#  if defined(NTT_ENGINE_EXPORTS)
#    define NTT_ENGINE_API __declspec(dllexport)
#  else
#    define NTT_ENGINE_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define NTT_ENGINE_API __attribute__((visibility("default")))
#else
#  define NTT_ENGINE_API
#endif

/* Opaque GPU NTT big-integer / polynomial multiplication context.
   Uses 3 unsigned 32-bit NTT-friendly primes, each with 2^27 | (p - 1):
     p0 = 3892314113 = 29 * 2^27 + 1
     p1 = 3489660929 = 26 * 2^27 + 1
     p2 = 3221225473 = 24 * 2^27 + 1
   Product M = p0 * p1 * p2 > 2^95.1 gives exact integer arithmetic for
   32-bit limbs up to transform length N = 2^27 (4.29 billion bits) and
   signed polynomial convolution up to degree 8 directly in NTT domain. */

typedef struct ntt_ctx_t ntt_ctx_t;

/* Create/destroy a CUDA NTT context on `device_id`.
   If max_vram_bytes == 0, queries free VRAM and caps workspace at 75% of free.
   Returns NULL if CUDA initialization fails. */
NTT_ENGINE_API ntt_ctx_t *ntt_engine_create(int device_id,
					size_t max_vram_bytes);
NTT_ENGINE_API void ntt_engine_destroy(ntt_ctx_t *ctx);

/* Query maximum supported transform length (in uint32 limbs) that fits in
   this context's VRAM budget for single big-int multiply, the configured
   VRAM budget in bytes, and how many poly_mul calls used the host-streaming
   low-VRAM tier. */
NTT_ENGINE_API size_t ntt_engine_max_mul_limbs(const ntt_ctx_t *ctx);
NTT_ENGINE_API size_t ntt_engine_vram_budget(const ntt_ctx_t *ctx);
NTT_ENGINE_API uint32_t ntt_engine_stream_calls(const ntt_ctx_t *ctx);

/* Multiply two unsigned base-2^32 integers:
   out[0..*nout-1] = a[0..na-1] * b[0..nb-1].
   `out` must hold at least `na + nb` uint32_t words.
   Supports squaring (a == b && na == nb) with one forward NTT instead of two.
   Returns 0 on success, non-zero if inputs exceed GPU capacity or on error
   (caller should fall back to CPU). */
NTT_ENGINE_API int ntt_engine_mul_u32(ntt_ctx_t *ctx,
				const uint32_t *a, size_t na,
				const uint32_t *b, size_t nb,
				uint32_t *out, size_t *nout);

/* Multiply two signed polynomials with base-2^32 coefficients directly in
   NTT domain (without reducing mod f(x)):
     A(x) = sum_{i=0}^{da} a_sign[i] * a_limbs[i] * x^i
     B(x) = sum_{j=0}^{db} b_sign[j] * b_limbs[j] * x^j
     C(x) = A(x) * B(x) of degree <= da + db (up to 16 output coeffs).
   Each `out_limbs[k]` must have capacity at least `out_cap` uint32_t words
   where `out_cap >= max_i(a_len[i]) + max_j(b_len[j]) + 1`.
   Returns 0 on success, non-zero if inputs exceed GPU capacity or on error. */
NTT_ENGINE_API int ntt_engine_poly_mul_u32(ntt_ctx_t *ctx,
				const uint32_t *const *a_limbs,
				const size_t *a_len,
				const int *a_sign,
				int da,
				const uint32_t *const *b_limbs,
				const size_t *b_len,
				const int *b_sign,
				int db,
				uint32_t **out_limbs,
				size_t *out_len,
				int *out_sign,
				size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* _NTT_ENGINE_H_ */
