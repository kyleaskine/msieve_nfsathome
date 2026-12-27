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

#define NTT_ENGINE_EXPORTS
#include "ntt_engine.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------*/
/* 3 unsigned 32-bit NTT-friendly primes, each with 2^27 | (p - 1):
     p0 = 3892314113 = 29 * 2^27 + 1  (g = 3)
     p1 = 3489660929 = 26 * 2^27 + 1  (g = 3)
     p2 = 3221225473 = 24 * 2^27 + 1  (g = 5)
   Product M = p0 * p1 * p2 = 0x8d600002_06800002_78000001 (> 2^95.1). */

#define NTT_MAX_LOG2 27
#define NTT_BOTTOM_MAX_B 10
#define NTT_STRIDED_MAX_B 8
#define NTT_TWIDDLE_SPLIT 13
#define NTT_TWIDDLE_LO_SIZE (1u << NTT_TWIDDLE_SPLIT)
#define NTT_TWIDDLE_HI_SIZE (1u << (NTT_MAX_LOG2 - NTT_TWIDDLE_SPLIT))

typedef struct {
	uint32_t p;
	uint32_t p_inv;   /* -p^(-1) mod 2^32 */
	uint32_t r1;      /* 2^32 mod p (Montgomery 1) */
	uint32_t r2;      /* 2^64 mod p (to Montgomery) */
	uint32_t w27;     /* primitive 2^27-th root mod p */
	uint32_t w27_inv; /* inverse of w27 mod p */
} ntt_prime_t;

static const ntt_prime_t NTT_PRIMES[3] = {
	{ 3892314113u, 0xe7ffffffu, 402653183u,  1703176688u, 1094924467u, 3531907051u },
	{ 3489660929u, 0xcfffffffu, 805306367u,  1961643719u, 1392672017u, 3037652682u },
	{ 3221225473u, 0xbfffffffu, 1073741823u, 1789569709u, 229807484u,  2980752801u }
};

/* Garner CRT constants */
#define CRT_P0 3892314113u
#define CRT_P1 3489660929u
#define CRT_P2 3221225473u
#define CRT_INV_P0_P1 1163220301u
#define CRT_INV_P01_P2 2576980436u
#define CRT_P0_MOD_P2 (CRT_P0 - CRT_P2)
#define CRT_P01_LO 0xb8000001u
#define CRT_P01_HI 0xbc800001u
#define CRT_M_W0 0x78000001u
#define CRT_M_W1 0x06800002u
#define CRT_M_W2 0x8d600002u
#define CRT_HALF_M_W0 0x3c000000u
#define CRT_HALF_M_W1 0x03400001u
#define CRT_HALF_M_W2 0x46b00001u

/*--------------------------------------------------------------------*/
/* Host & device modular arithmetic helpers */

static inline __host__ __device__ uint32_t ntt_add_mod(
		uint32_t a, uint32_t b, uint32_t p) {
	uint32_t s = a + b;
	if (s < a || s >= p)
		s -= p;
	return s;
}

static inline __host__ __device__ uint32_t ntt_sub_mod(
		uint32_t a, uint32_t b, uint32_t p) {
	uint32_t d = a - b;
	if (a < b)
		d += p;
	return d;
}

static inline __host__ __device__ uint32_t ntt_mont_mul(
		uint32_t a, uint32_t b, uint32_t p, uint32_t p_inv) {
	uint64_t t = (uint64_t)a * (uint64_t)b;
	uint32_t m = (uint32_t)t * p_inv;
	uint64_t u = t + (uint64_t)m * (uint64_t)p;
	uint32_t r = (uint32_t)(u >> 32);
	if (u < t || r >= p)
		r -= p;
	return r;
}

static uint32_t host_pow_mod(uint32_t base, uint64_t exp, uint32_t p) {
	uint64_t r = 1, b = base % p;
	while (exp > 0) {
		if (exp & 1)
			r = (r * b) % p;
		b = (b * b) % p;
		exp >>= 1;
	}
	return (uint32_t)r;
}

static inline uint32_t host_to_mont(uint32_t x, const ntt_prime_t *pr) {
	if (x >= pr->p)
		x -= pr->p;
	return ntt_mont_mul(x, pr->r2, pr->p, pr->p_inv);
}

/*--------------------------------------------------------------------*/
/* Input/output conversion and pointwise kernels */

__global__ void ntt_load_to_mont_kernel(
		const uint32_t * __restrict__ src, size_t n_src,
		uint32_t * __restrict__ dst, size_t N,
		uint32_t p, uint32_t p_inv, uint32_t r2) {
	size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)gridDim.x * blockDim.x;
	for (; idx < N; idx += stride) {
		if (idx < n_src) {
			uint32_t x = src[idx];
			if (x >= p)
				x -= p;
			dst[idx] = ntt_mont_mul(x, r2, p, p_inv);
		}
		else {
			dst[idx] = 0u;
		}
	}
}

__global__ void ntt_pointwise_mul_kernel(
		uint32_t * __restrict__ a,
		const uint32_t * __restrict__ b,
		size_t N, uint32_t p, uint32_t p_inv) {
	size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)gridDim.x * blockDim.x;
	for (; idx < N; idx += stride) {
		a[idx] = ntt_mont_mul(a[idx], b[idx], p, p_inv);
	}
}

__global__ void ntt_pointwise_sqr_kernel(
		uint32_t * __restrict__ a,
		size_t N, uint32_t p, uint32_t p_inv) {
	size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)gridDim.x * blockDim.x;
	for (; idx < N; idx += stride) {
		uint32_t v = a[idx];
		a[idx] = ntt_mont_mul(v, v, p, p_inv);
	}
}

__global__ void ntt_pointwise_mac_kernel(
		uint32_t * __restrict__ acc,
		const uint32_t * __restrict__ a,
		const uint32_t * __restrict__ b,
		int sign, size_t N, uint32_t p, uint32_t p_inv) {
	size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)gridDim.x * blockDim.x;
	if (sign > 0) {
		for (; idx < N; idx += stride) {
			uint32_t prod = ntt_mont_mul(a[idx], b[idx], p, p_inv);
			acc[idx] = ntt_add_mod(acc[idx], prod, p);
		}
	}
	else {
		for (; idx < N; idx += stride) {
			uint32_t prod = ntt_mont_mul(a[idx], b[idx], p, p_inv);
			acc[idx] = ntt_sub_mod(acc[idx], prod, p);
		}
	}
}

/* Convert Montgomery-domain inverse-NTT output to standard form scaled
   by N^{-1} mod p in one mont_mul (invN is in standard form). */
__global__ void ntt_scale_from_mont_kernel(
		uint32_t * __restrict__ a, size_t N,
		uint32_t invN, uint32_t p, uint32_t p_inv) {
	size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)gridDim.x * blockDim.x;
	for (; idx < N; idx += stride) {
		a[idx] = ntt_mont_mul(a[idx], invN, p, p_inv);
	}
}

/*--------------------------------------------------------------------*/
/* Bottom unit-stride fused shared-memory NTT kernel (B = 1..10).
   Handles stages B-1..0 (DIF, INV=0) or 0..B-1 (DIT, INV=1).
   loc_roots[ (1<<ls) + q ] = mont( w_{ls+1}^q ) for 0 <= q < (1<<ls). */

template<int B, int INV>
__global__ void ntt_bottom_kernel(
		uint32_t * __restrict__ data,
		const uint32_t * __restrict__ loc_roots,
		uint32_t p, uint32_t p_inv) {
	constexpr uint32_t R = 1u << B;
	constexpr uint32_t HALF_R = R >> 1;
	__shared__ uint32_t smem[R];

	size_t base = (size_t)blockIdx.x * R;
	uint32_t tid = threadIdx.x;

	if (tid < HALF_R) {
		smem[tid]          = data[base + tid];
		smem[tid + HALF_R] = data[base + tid + HALF_R];
	}
	__syncthreads();

	if (!INV) {
		#pragma unroll
		for (int ls = B - 1; ls >= 0; ls--) {
			uint32_t lh = 1u << ls;
			if (tid < HALF_R) {
				uint32_t blk = (tid >> ls) << (ls + 1);
				uint32_t q   = tid & (lh - 1u);
				uint32_t i0  = blk + q;
				uint32_t i1  = i0 + lh;
				uint32_t w   = loc_roots[lh + q];
				uint32_t u   = smem[i0];
				uint32_t v   = smem[i1];
				smem[i0] = ntt_add_mod(u, v, p);
				smem[i1] = ntt_mont_mul(ntt_sub_mod(u, v, p), w, p, p_inv);
			}
			__syncthreads();
		}
	}
	else {
		#pragma unroll
		for (int ls = 0; ls < B; ls++) {
			uint32_t lh = 1u << ls;
			if (tid < HALF_R) {
				uint32_t blk = (tid >> ls) << (ls + 1);
				uint32_t q   = tid & (lh - 1u);
				uint32_t i0  = blk + q;
				uint32_t i1  = i0 + lh;
				uint32_t w   = loc_roots[lh + q];
				uint32_t u   = smem[i0];
				uint32_t v   = ntt_mont_mul(smem[i1], w, p, p_inv);
				smem[i0] = ntt_add_mod(u, v, p);
				smem[i1] = ntt_sub_mod(u, v, p);
			}
			__syncthreads();
		}
	}

	if (tid < HALF_R) {
		data[base + tid]          = smem[tid];
		data[base + tid + HALF_R] = smem[tid + HALF_R];
	}
}

/*--------------------------------------------------------------------*/
/* Strided 2D-coalesced fused shared-memory NTT kernel (B = 1..8).
   Requires stride = 2^s_lo >= 32 (always >= 1024 in practice).
   Processes TX=32 consecutive inner indices simultaneously for 100%
   coalesced 128-byte global loads/stores, with smem stride 33 for
   zero bank conflicts. */

template<int B, int INV>
__global__ void ntt_strided_kernel(
		uint32_t * __restrict__ data,
		size_t stride,
		const uint32_t * __restrict__ loc_roots,
		const uint32_t * __restrict__ tw_lo,
		const uint32_t * __restrict__ tw_hi,
		uint32_t p, uint32_t p_inv) {
	constexpr uint32_t R = 1u << B;
	constexpr uint32_t HALF_R = R >> 1;
	constexpr uint32_t PAD = 33u;
	__shared__ uint32_t smem[R * PAD];

	uint32_t tx = threadIdx.x; /* 0..31 */
	uint32_t ty = threadIdx.y; /* 0..TY-1 */
	uint32_t TY = blockDim.y;

	size_t inner = (size_t)blockIdx.x * 32u + tx;
	size_t base  = (size_t)blockIdx.y * ((size_t)R * stride) + inner;

	for (uint32_t t = ty; t < R; t += TY) {
		smem[t * PAD + tx] = data[base + (size_t)t * stride];
	}

	/* Compute W_{2^(s_hi+1)}^inner in Montgomery form via 2-table split */
	uint32_t w_in = ntt_mont_mul(
			tw_hi[inner >> NTT_TWIDDLE_SPLIT],
			tw_lo[inner & (NTT_TWIDDLE_LO_SIZE - 1u)],
			p, p_inv);

	__syncthreads();

	if (!INV) {
		#pragma unroll
		for (int ls = B - 1; ls >= 0; ls--) {
			uint32_t lh = 1u << ls;
			for (uint32_t bf = ty; bf < HALF_R; bf += TY) {
				uint32_t blk = (bf >> ls) << (ls + 1);
				uint32_t q   = bf & (lh - 1u);
				uint32_t i0  = blk + q;
				uint32_t i1  = i0 + lh;
				uint32_t w   = ntt_mont_mul(w_in, loc_roots[lh + q], p, p_inv);
				uint32_t u   = smem[i0 * PAD + tx];
				uint32_t v   = smem[i1 * PAD + tx];
				smem[i0 * PAD + tx] = ntt_add_mod(u, v, p);
				smem[i1 * PAD + tx] = ntt_mont_mul(
						ntt_sub_mod(u, v, p), w, p, p_inv);
			}
			w_in = ntt_mont_mul(w_in, w_in, p, p_inv);
			__syncthreads();
		}
	}
	else {
		uint32_t w_ins[B];
		w_ins[B - 1] = w_in;
		#pragma unroll
		for (int ls = B - 2; ls >= 0; ls--) {
			w_in = ntt_mont_mul(w_in, w_in, p, p_inv);
			w_ins[ls] = w_in;
		}
		#pragma unroll
		for (int ls = 0; ls < B; ls++) {
			uint32_t lh = 1u << ls;
			uint32_t w_stage = w_ins[ls];
			for (uint32_t bf = ty; bf < HALF_R; bf += TY) {
				uint32_t blk = (bf >> ls) << (ls + 1);
				uint32_t q   = bf & (lh - 1u);
				uint32_t i0  = blk + q;
				uint32_t i1  = i0 + lh;
				uint32_t w   = ntt_mont_mul(w_stage, loc_roots[lh + q], p, p_inv);
				uint32_t u   = smem[i0 * PAD + tx];
				uint32_t v   = ntt_mont_mul(smem[i1 * PAD + tx], w, p, p_inv);
				smem[i0 * PAD + tx] = ntt_add_mod(u, v, p);
				smem[i1 * PAD + tx] = ntt_sub_mod(u, v, p);
			}
			__syncthreads();
		}
	}

	for (uint32_t t = ty; t < R; t += TY) {
		data[base + (size_t)t * stride] = smem[t * PAD + tx];
	}
}

/*--------------------------------------------------------------------*/
/* Exact 96-bit Garner CRT (unsigned or signed) + 2-pass block carry
   propagation. */

static __device__ __forceinline__ void garner_crt_elem(
		uint32_t r0, uint32_t r1, uint32_t r2,
		int signed_mode,
		uint32_t *w0_out, uint32_t *w1_out, int32_t *w2_out) {
	uint32_t u0 = r0;
	uint32_t u0_m1 = (u0 >= CRT_P1) ? (u0 - CRT_P1) : u0;
	uint32_t d1 = ntt_sub_mod(r1, u0_m1, CRT_P1);
	uint32_t u1 = (uint32_t)(((uint64_t)d1 * CRT_INV_P0_P1) % CRT_P1);
	uint64_t v01 = (uint64_t)u0 + (uint64_t)u1 * (uint64_t)CRT_P0;

	uint32_t u0_m2 = (u0 >= CRT_P2) ? (u0 - CRT_P2) : u0;
	uint32_t u1_m2 = (u1 >= CRT_P2) ? (u1 - CRT_P2) : u1;
	uint32_t p0u1_m2 = (uint32_t)(((uint64_t)u1_m2 * CRT_P0_MOD_P2) % CRT_P2);
	uint32_t v01_m2 = ntt_add_mod(u0_m2, p0u1_m2, CRT_P2);
	uint32_t d2 = ntt_sub_mod(r2, v01_m2, CRT_P2);
	uint32_t u2 = (uint32_t)(((uint64_t)d2 * CRT_INV_P01_P2) % CRT_P2);

	uint64_t lo_prod = (uint64_t)u2 * CRT_P01_LO + (uint32_t)v01;
	uint32_t w0 = (uint32_t)lo_prod;
	uint64_t mid_prod = (uint64_t)u2 * CRT_P01_HI +
			(uint32_t)(v01 >> 32) + (lo_prod >> 32);
	uint32_t w1 = (uint32_t)mid_prod;
	uint32_t w2 = (uint32_t)(mid_prod >> 32);

	if (signed_mode) {
		int ge_half = (w2 > CRT_HALF_M_W2) ||
			(w2 == CRT_HALF_M_W2 && (w1 > CRT_HALF_M_W1 ||
			(w1 == CRT_HALF_M_W1 && w0 >= CRT_HALF_M_W0)));
		if (ge_half) {
			/* 96-bit two's-complement V - M */
			uint32_t nw0 = w0 - CRT_M_W0;
			uint32_t b0  = (w0 < CRT_M_W0) ? 1u : 0u;
			uint32_t sub1 = CRT_M_W1 + b0; /* CRT_M_W1 < 2^32-1 so no wrap */
			uint32_t nw1 = w1 - sub1;
			uint32_t b1  = (w1 < sub1) ? 1u : 0u;
			uint32_t nw2 = w2 - CRT_M_W2 - b1;
			*w0_out = nw0;
			*w1_out = nw1;
			*w2_out = (int32_t)nw2;
			return;
		}
	}
	*w0_out = w0;
	*w1_out = w1;
	*w2_out = (int32_t)w2;
}

#define CARRY_BLK_SIZE 1024u

typedef struct {
	int32_t carry_out;
	uint8_t all_ff;
	uint8_t all_00;
	uint8_t tail_ff;  /* limbs 1..len-1 all 0xffffffff */
	uint8_t pad;
	uint32_t limb0;
} carry_block_info_t;

/* Pass 1: coalesced Garner CRT across 256 threads for 1024 limbs per block,
   followed by fast L1-shared-memory local carry scan and coalesced write. */
__global__ void ntt_crt_carry_pass1_kernel(
		const uint32_t * __restrict__ r0_arr,
		const uint32_t * __restrict__ r1_arr,
		const uint32_t * __restrict__ r2_arr,
		uint32_t * __restrict__ out,
		carry_block_info_t * __restrict__ blk_info,
		size_t n_conv, size_t n_out,
		uint32_t invN0, uint32_t invN1, uint32_t invN2,
		int scale_from_mont, int signed_mode) {
	__shared__ uint32_t s_w0[CARRY_BLK_SIZE];
	__shared__ uint32_t s_w1[CARRY_BLK_SIZE + 1];
	__shared__ int32_t  s_w2[CARRY_BLK_SIZE + 2];
	__shared__ uint32_t s_out[CARRY_BLK_SIZE];

	size_t base = (size_t)blockIdx.x * CARRY_BLK_SIZE;
	uint32_t tid = threadIdx.x; /* 0..255 */
	uint32_t len = (base + CARRY_BLK_SIZE <= n_out) ?
			CARRY_BLK_SIZE : (uint32_t)(n_out - base);

	/* Compute boundary carryover elements base-2 and base-1 */
	if (tid < 2) {
		if (base >= (size_t)(2 - tid) &&
		    (base - (2 - tid)) < n_conv) {
			size_t g = base - (2 - tid);
			uint32_t v0 = r0_arr[g];
			uint32_t v1 = r1_arr[g];
			uint32_t v2 = r2_arr[g];
			if (scale_from_mont) {
				v0 = ntt_mont_mul(v0, invN0, CRT_P0, 0xe7ffffffu);
				v1 = ntt_mont_mul(v1, invN1, CRT_P1, 0xcfffffffu);
				v2 = ntt_mont_mul(v2, invN2, CRT_P2, 0xbfffffffu);
			}
			uint32_t tw0, tw1;
			int32_t tw2;
			garner_crt_elem(v0, v1, v2, signed_mode, &tw0, &tw1, &tw2);
			s_w2[tid] = tw2;
			if (tid == 1)
				s_w1[0] = tw1;
		}
		else {
			s_w2[tid] = 0;
			if (tid == 1)
				s_w1[0] = 0;
		}
	}

	/* Coalesced load & Garner CRT for 1024 elements across 256 threads */
	for (uint32_t j = tid; j < len; j += blockDim.x) {
		size_t g = base + j;
		if (g < n_conv) {
			uint32_t v0 = r0_arr[g];
			uint32_t v1 = r1_arr[g];
			uint32_t v2 = r2_arr[g];
			if (scale_from_mont) {
				v0 = ntt_mont_mul(v0, invN0, CRT_P0, 0xe7ffffffu);
				v1 = ntt_mont_mul(v1, invN1, CRT_P1, 0xcfffffffu);
				v2 = ntt_mont_mul(v2, invN2, CRT_P2, 0xbfffffffu);
			}
			uint32_t tw0, tw1;
			int32_t tw2;
			garner_crt_elem(v0, v1, v2, signed_mode, &tw0, &tw1, &tw2);
			s_w0[j]     = tw0;
			s_w1[j + 1] = tw1;
			s_w2[j + 2] = tw2;
		}
		else {
			s_w0[j]     = 0;
			s_w1[j + 1] = 0;
			s_w2[j + 2] = 0;
		}
	}
	__syncthreads();

	/* Local sequential carry scan inside fast L1 shared memory */
	if (tid == 0) {
		int64_t carry = 0;
		uint8_t all_ff = 1;
		uint8_t all_00 = 1;
		uint8_t tail_ff = 1;
		for (uint32_t j = 0; j < len; j++) {
			int64_t sum = carry + (int64_t)s_w0[j] +
				      (int64_t)s_w1[j] + (int64_t)s_w2[j];
			uint32_t limb = (uint32_t)sum;
			/* Arithmetic right shift (floor division by 2^32) */
			carry = (sum - (int64_t)(uint64_t)limb) >> 32;
			s_out[j] = limb;
			if (limb != 0xffffffffu) {
				all_ff = 0;
				if (j > 0)
					tail_ff = 0;
			}
			if (limb != 0u)
				all_00 = 0;
		}
		carry_block_info_t info;
		info.carry_out = (int32_t)carry;
		info.all_ff    = all_ff;
		info.all_00    = all_00;
		info.tail_ff   = tail_ff;
		info.pad       = 0;
		info.limb0     = (len > 0) ? s_out[0] : 0u;
		blk_info[blockIdx.x] = info;
	}
	__syncthreads();

	/* Coalesced store of local limbs */
	for (uint32_t j = tid; j < len; j += blockDim.x) {
		out[base + j] = s_out[j];
	}
}

/* Pass 2: propagate inter-block carry_in (almost always stops at limb 0 or 1). */
__global__ void ntt_carry_pass2_kernel(
		uint32_t * __restrict__ out,
		const int32_t * __restrict__ carry_in_arr,
		size_t n_out, size_t num_blocks) {
	size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= num_blocks)
		return;
	int64_t c = (int64_t)carry_in_arr[b];
	if (c == 0)
		return;
	size_t base = b * CARRY_BLK_SIZE;
	size_t end = base + CARRY_BLK_SIZE;
	if (end > n_out)
		end = n_out;
	for (size_t i = base; i < end && c != 0; i++) {
		int64_t sum = (int64_t)(uint64_t)out[i] + c;
		uint32_t limb = (uint32_t)sum;
		c = (sum - (int64_t)(uint64_t)limb) >> 32;
		out[i] = limb;
	}
}

/* Negate a negative two's-complement base-2^32 array in place:
   First invert all bits (~out[i]) + add 1 (carried across blocks). */
__global__ void ntt_negate_inv_kernel(
		uint32_t * __restrict__ out,
		uint8_t * __restrict__ blk_all_ff,
		size_t n_out) {
	size_t base = (size_t)blockIdx.x * CARRY_BLK_SIZE;
	uint32_t tid = threadIdx.x;
	uint32_t len = (base + CARRY_BLK_SIZE <= n_out) ?
			CARRY_BLK_SIZE : (uint32_t)(n_out - base);
	__shared__ uint32_t s_any_not_ff;
	if (tid == 0)
		s_any_not_ff = 0;
	__syncthreads();

	uint32_t local_not_ff = 0;
	for (uint32_t j = tid; j < len; j += blockDim.x) {
		uint32_t inv = ~out[base + j];
		out[base + j] = inv;
		if (inv != 0xffffffffu)
			local_not_ff = 1;
	}
	if (local_not_ff)
		atomicOr(&s_any_not_ff, 1u);
	__syncthreads();
	if (tid == 0)
		blk_all_ff[blockIdx.x] = (s_any_not_ff == 0) ? 1u : 0u;
}

/*--------------------------------------------------------------------*/
/* Context structure and twiddle/workspace management */

typedef struct {
	uint32_t *d_loc_fwd; /* size 1024: offset (1<<ls)+q = mont(w_{ls+1}^q) */
	uint32_t *d_loc_inv; /* size 1024: inverse local roots */
	/* Strided twiddle tables cached for the current log2(N):
	   up to 3 strided passes (covering up to L = 27 = 10 + 8 + 8 + 1). */
	int cached_L;
	uint32_t *d_tw_lo_fwd[3];
	uint32_t *d_tw_hi_fwd[3];
	uint32_t *d_tw_lo_inv[3];
	uint32_t *d_tw_hi_inv[3];
} ntt_prime_tables_t;

struct ntt_ctx_t {
	int device_id;
	size_t max_vram_bytes;
	ntt_prime_tables_t tables[3];

	/* Unified persistent GPU arena shared across mul_u32 and poly_mul_u32
	   to eliminate per-call cudaMalloc/cudaFree overhead and cross-call
	   buffer churn. Grows geometrically up to max_vram_bytes. */
	size_t pool_cap;     /* capacity in uint32_t words */
	uint32_t *d_pool;

	/* Persistent pinned host staging buffer (capped at 64 MB) to avoid
	   slow pageable DtoH transfers / WSL2 WDDM page-fault stalls into
	   freshly allocated GMP limb buffers. */
	size_t h_stage_cap;  /* capacity in uint32_t words */
	uint32_t *h_stage;

	/* Persistent host residue buffer for the low-VRAM 1-prime-at-a-time
	   poly_mul streaming tier (avoids per-call malloc/free churn). */
	size_t h_stream_cap; /* capacity in uint32_t words */
	uint32_t *h_stream_buf;
	uint32_t stream_calls;

	/* Carry scratch (pinned host arrays when available) */
	size_t carry_blk_cap;
	int carry_pinned;
	carry_block_info_t *d_blk_info;
	carry_block_info_t *h_blk_info;
	int32_t *d_carry_in;
	int32_t *h_carry_in;
	uint8_t *d_neg_all_ff;
	uint8_t *h_neg_all_ff;
};

static int ntt_init_local_roots(ntt_prime_tables_t *tbl, const ntt_prime_t *pr) {
	uint32_t h_fwd[1024];
	uint32_t h_inv[1024];
	memset(h_fwd, 0, sizeof(h_fwd));
	memset(h_inv, 0, sizeof(h_inv));

	for (int ls = 0; ls < NTT_BOTTOM_MAX_B; ls++) {
		uint32_t lh = 1u << ls;
		/* primitive 2^(ls+1)-th root = w27^(2^(27 - (ls+1))) */
		uint64_t step_exp = 1ULL << (NTT_MAX_LOG2 - (ls + 1));
		uint32_t wf = host_pow_mod(pr->w27, step_exp, pr->p);
		uint32_t wi = host_pow_mod(pr->w27_inv, step_exp, pr->p);
		uint32_t wf_m = host_to_mont(wf, pr);
		uint32_t wi_m = host_to_mont(wi, pr);
		uint32_t cur_f = pr->r1;
		uint32_t cur_i = pr->r1;
		for (uint32_t q = 0; q < lh; q++) {
			h_fwd[lh + q] = cur_f;
			h_inv[lh + q] = cur_i;
			cur_f = ntt_mont_mul(cur_f, wf_m, pr->p, pr->p_inv);
			cur_i = ntt_mont_mul(cur_i, wi_m, pr->p, pr->p_inv);
		}
	}

	if (cudaMalloc(&tbl->d_loc_fwd, 1024 * sizeof(uint32_t)) != cudaSuccess ||
	    cudaMalloc(&tbl->d_loc_inv, 1024 * sizeof(uint32_t)) != cudaSuccess)
		return -1;
	if (cudaMemcpy(tbl->d_loc_fwd, h_fwd, 1024 * sizeof(uint32_t),
			cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(tbl->d_loc_inv, h_inv, 1024 * sizeof(uint32_t),
			cudaMemcpyHostToDevice) != cudaSuccess)
		return -1;
	return 0;
}

/* Compute block partition of L stages:
   block[0] = (0, min(L, 10)), then chunks of <= 8 stages above. */
static int ntt_plan_stages(int L, int *s_lo_arr, int *B_arr) {
	int n = 0;
	int b0 = (L < NTT_BOTTOM_MAX_B) ? L : NTT_BOTTOM_MAX_B;
	s_lo_arr[n] = 0;
	B_arr[n] = b0;
	n++;
	int s = b0;
	while (s < L) {
		int b = L - s;
		if (b > NTT_STRIDED_MAX_B)
			b = NTT_STRIDED_MAX_B;
		s_lo_arr[n] = s;
		B_arr[n] = b;
		n++;
		s += b;
	}
	return n;
}

static int ntt_ensure_strided_twiddles(ntt_prime_tables_t *tbl,
				const ntt_prime_t *pr, int L) {
	if (tbl->cached_L == L)
		return 0;

	int s_lo_arr[4], B_arr[4];
	int nblk = ntt_plan_stages(L, s_lo_arr, B_arr);
	int n_strided = nblk - 1;
	if (n_strided <= 0) {
		tbl->cached_L = L;
		return 0;
	}

	uint32_t *h_lo = (uint32_t *)malloc(NTT_TWIDDLE_LO_SIZE * sizeof(uint32_t));
	uint32_t *h_hi = (uint32_t *)malloc(NTT_TWIDDLE_HI_SIZE * sizeof(uint32_t));
	if (!h_lo || !h_hi) {
		free(h_lo);
		free(h_hi);
		return -1;
	}

	for (int k = 0; k < n_strided; k++) {
		int s_lo = s_lo_arr[k + 1];
		int B = B_arr[k + 1];
		int s_hi = s_lo + B - 1;
		uint64_t exp_hi = 1ULL << (NTT_MAX_LOG2 - (s_hi + 1));

		if (!tbl->d_tw_lo_fwd[k]) {
			if (cudaMalloc(&tbl->d_tw_lo_fwd[k], NTT_TWIDDLE_LO_SIZE * sizeof(uint32_t)) != cudaSuccess ||
			    cudaMalloc(&tbl->d_tw_hi_fwd[k], NTT_TWIDDLE_HI_SIZE * sizeof(uint32_t)) != cudaSuccess ||
			    cudaMalloc(&tbl->d_tw_lo_inv[k], NTT_TWIDDLE_LO_SIZE * sizeof(uint32_t)) != cudaSuccess ||
			    cudaMalloc(&tbl->d_tw_hi_inv[k], NTT_TWIDDLE_HI_SIZE * sizeof(uint32_t)) != cudaSuccess) {
				cudaFree(tbl->d_tw_lo_fwd[k]); tbl->d_tw_lo_fwd[k] = NULL;
				cudaFree(tbl->d_tw_hi_fwd[k]); tbl->d_tw_hi_fwd[k] = NULL;
				cudaFree(tbl->d_tw_lo_inv[k]); tbl->d_tw_lo_inv[k] = NULL;
				cudaFree(tbl->d_tw_hi_inv[k]); tbl->d_tw_hi_inv[k] = NULL;
				free(h_lo);
				free(h_hi);
				return -1;
			}
		}

		for (int dir = 0; dir < 2; dir++) {
			uint32_t w_base = host_pow_mod(
				dir == 0 ? pr->w27 : pr->w27_inv, exp_hi, pr->p);
			uint32_t w_m = host_to_mont(w_base, pr);
			uint32_t cur = pr->r1;
			for (uint32_t i = 0; i < NTT_TWIDDLE_LO_SIZE; i++) {
				h_lo[i] = cur;
				cur = ntt_mont_mul(cur, w_m, pr->p, pr->p_inv);
			}
			/* cur is now mont(w_base^(2^13)) */
			uint32_t step_hi = cur;
			cur = pr->r1;
			for (uint32_t i = 0; i < NTT_TWIDDLE_HI_SIZE; i++) {
				h_hi[i] = cur;
				cur = ntt_mont_mul(cur, step_hi, pr->p, pr->p_inv);
			}

			uint32_t *d_lo = (dir == 0) ? tbl->d_tw_lo_fwd[k] : tbl->d_tw_lo_inv[k];
			uint32_t *d_hi = (dir == 0) ? tbl->d_tw_hi_fwd[k] : tbl->d_tw_hi_inv[k];
			if (cudaMemcpy(d_lo, h_lo, NTT_TWIDDLE_LO_SIZE * sizeof(uint32_t),
					cudaMemcpyHostToDevice) != cudaSuccess ||
			    cudaMemcpy(d_hi, h_hi, NTT_TWIDDLE_HI_SIZE * sizeof(uint32_t),
					cudaMemcpyHostToDevice) != cudaSuccess) {
				free(h_lo);
				free(h_hi);
				return -1;
			}
		}
	}

	free(h_lo);
	free(h_hi);
	tbl->cached_L = L;
	return 0;
}

#define NTT_PINNED_STAGE_MAX_WORDS (16u * 1024u * 1024u) /* 64 MB */

static int ntt_ensure_pool(ntt_ctx_t *ctx, size_t need_words) {
	if (need_words <= ctx->pool_cap)
		return 0;
	size_t max_words = ctx->max_vram_bytes / sizeof(uint32_t);
	if (need_words > max_words)
		return -1;
	if (ctx->d_pool) {
		cudaFree(ctx->d_pool);
		ctx->d_pool = NULL;
		ctx->pool_cap = 0;
	}
	/* Grow geometrically (+25% / 2x) so minor raw_words variations at the
	   same N never trigger repeated multi-GB cudaFree/cudaMalloc cycles. */
	size_t alloc_words = need_words + need_words / 4u;
	if (alloc_words > max_words || alloc_words < need_words)
		alloc_words = max_words;
	if (cudaMalloc(&ctx->d_pool, alloc_words * sizeof(uint32_t)) == cudaSuccess) {
		ctx->pool_cap = alloc_words;
		return 0;
	}
	if (alloc_words > need_words &&
	    cudaMalloc(&ctx->d_pool, need_words * sizeof(uint32_t)) == cudaSuccess) {
		ctx->pool_cap = need_words;
		return 0;
	}
	return -1;
}

static int ntt_dtoh_copy(ntt_ctx_t *ctx, uint32_t *dst,
			const uint32_t *d_src, size_t words) {
	if (words == 0)
		return 0;
	size_t want = (words < NTT_PINNED_STAGE_MAX_WORDS) ?
			words : NTT_PINNED_STAGE_MAX_WORDS;
	if (want > ctx->h_stage_cap) {
		size_t alloc_w = (ctx->h_stage_cap > 0) ?
				ctx->h_stage_cap : (1024u * 1024u); /* min 4 MB */
		while (alloc_w < want && alloc_w < NTT_PINNED_STAGE_MAX_WORDS)
			alloc_w <<= 1;
		if (alloc_w > NTT_PINNED_STAGE_MAX_WORDS)
			alloc_w = NTT_PINNED_STAGE_MAX_WORDS;
		uint32_t *new_stage = NULL;
		if (cudaMallocHost(&new_stage, alloc_w * sizeof(uint32_t)) == cudaSuccess) {
			if (ctx->h_stage)
				cudaFreeHost(ctx->h_stage);
			ctx->h_stage = new_stage;
			ctx->h_stage_cap = alloc_w;
		}
	}
	if (ctx->h_stage && ctx->h_stage_cap > 0) {
		size_t off = 0;
		while (off < words) {
			size_t chunk = words - off;
			if (chunk > ctx->h_stage_cap)
				chunk = ctx->h_stage_cap;
			if (cudaMemcpy(ctx->h_stage, d_src + off,
					chunk * sizeof(uint32_t),
					cudaMemcpyDeviceToHost) != cudaSuccess)
				return -1;
			memcpy(dst + off, ctx->h_stage, chunk * sizeof(uint32_t));
			off += chunk;
		}
		return 0;
	}
	return (cudaMemcpy(dst, d_src, words * sizeof(uint32_t),
			cudaMemcpyDeviceToHost) == cudaSuccess) ? 0 : -1;
}

static void ntt_free_carry_host(ntt_ctx_t *ctx) {
	if (ctx->carry_pinned) {
		if (ctx->h_blk_info) cudaFreeHost(ctx->h_blk_info);
		if (ctx->h_carry_in) cudaFreeHost(ctx->h_carry_in);
		if (ctx->h_neg_all_ff) cudaFreeHost(ctx->h_neg_all_ff);
	}
	else {
		free(ctx->h_blk_info);
		free(ctx->h_carry_in);
		free(ctx->h_neg_all_ff);
	}
	ctx->h_blk_info = NULL;
	ctx->h_carry_in = NULL;
	ctx->h_neg_all_ff = NULL;
	ctx->carry_pinned = 0;
}

static int ntt_ensure_carry_buffers(ntt_ctx_t *ctx, size_t num_blocks) {
	if (num_blocks <= ctx->carry_blk_cap)
		return 0;
	cudaFree(ctx->d_blk_info);
	cudaFree(ctx->d_carry_in);
	cudaFree(ctx->d_neg_all_ff);
	ntt_free_carry_host(ctx);
	ctx->d_blk_info = NULL;
	ctx->d_carry_in = NULL;
	ctx->d_neg_all_ff = NULL;
	ctx->carry_blk_cap = 0;

	/* Round up to power of 2 (min 16384 blocks = 536M bits = ~260 KB)
	   to eliminate repeated small cudaFree/cudaMalloc churn. */
	size_t alloc_blks = 16384u;
	while (alloc_blks < num_blocks)
		alloc_blks <<= 1;

	if (cudaMalloc(&ctx->d_blk_info, alloc_blks * sizeof(carry_block_info_t)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_carry_in, alloc_blks * sizeof(int32_t)) != cudaSuccess ||
	    cudaMalloc(&ctx->d_neg_all_ff, alloc_blks * sizeof(uint8_t)) != cudaSuccess)
		return -1;

	if (cudaMallocHost(&ctx->h_blk_info, alloc_blks * sizeof(carry_block_info_t)) == cudaSuccess &&
	    cudaMallocHost(&ctx->h_carry_in, alloc_blks * sizeof(int32_t)) == cudaSuccess &&
	    cudaMallocHost(&ctx->h_neg_all_ff, alloc_blks * sizeof(uint8_t)) == cudaSuccess) {
		ctx->carry_pinned = 1;
	}
	else {
		ctx->carry_pinned = 1;
		ntt_free_carry_host(ctx);
		ctx->h_blk_info = (carry_block_info_t *)malloc(alloc_blks * sizeof(carry_block_info_t));
		ctx->h_carry_in = (int32_t *)malloc(alloc_blks * sizeof(int32_t));
		ctx->h_neg_all_ff = (uint8_t *)malloc(alloc_blks * sizeof(uint8_t));
		if (!ctx->h_blk_info || !ctx->h_carry_in || !ctx->h_neg_all_ff) {
			ntt_free_carry_host(ctx);
			return -1;
		}
	}
	ctx->carry_blk_cap = alloc_blks;
	return 0;
}

/*--------------------------------------------------------------------*/
/* Dispatch helpers for bottom and strided NTT kernels */

template<int INV>
static void launch_bottom_ntt(uint32_t *data, size_t N, int B,
			const uint32_t *loc_roots,
			uint32_t p, uint32_t p_inv) {
	uint32_t R = 1u << B;
	uint32_t blocks = (uint32_t)(N / R);
	uint32_t threads = R >> 1;
	if (threads < 32u) threads = 32u;

	switch (B) {
	case 1:  ntt_bottom_kernel<1,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 2:  ntt_bottom_kernel<2,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 3:  ntt_bottom_kernel<3,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 4:  ntt_bottom_kernel<4,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 5:  ntt_bottom_kernel<5,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 6:  ntt_bottom_kernel<6,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 7:  ntt_bottom_kernel<7,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 8:  ntt_bottom_kernel<8,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 9:  ntt_bottom_kernel<9,  INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	case 10: ntt_bottom_kernel<10, INV><<<blocks, threads>>>(data, loc_roots, p, p_inv); break;
	}
}

template<int INV>
static void launch_strided_ntt(uint32_t *data, size_t N, int s_lo, int B,
			const uint32_t *loc_roots,
			const uint32_t *tw_lo, const uint32_t *tw_hi,
			uint32_t p, uint32_t p_inv) {
	size_t stride = (size_t)1u << s_lo;
	uint32_t R = 1u << B;
	uint32_t TY = R >> 1;
	if (TY > 16u) TY = 16u;
	dim3 block(32u, TY);
	dim3 grid((uint32_t)(stride / 32u), (uint32_t)(N / ((size_t)R * stride)));

	switch (B) {
	case 1: ntt_strided_kernel<1, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 2: ntt_strided_kernel<2, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 3: ntt_strided_kernel<3, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 4: ntt_strided_kernel<4, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 5: ntt_strided_kernel<5, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 6: ntt_strided_kernel<6, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 7: ntt_strided_kernel<7, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	case 8: ntt_strided_kernel<8, INV><<<grid, block>>>(data, stride, loc_roots, tw_lo, tw_hi, p, p_inv); break;
	}
}

static int run_ntt_forward(ntt_ctx_t *ctx, int pi, uint32_t *d_data, int L) {
	const ntt_prime_t *pr = &NTT_PRIMES[pi];
	ntt_prime_tables_t *tbl = &ctx->tables[pi];
	size_t N = (size_t)1u << L;
	int s_lo_arr[4], B_arr[4];
	int nblk = ntt_plan_stages(L, s_lo_arr, B_arr);

	if (ntt_ensure_strided_twiddles(tbl, pr, L) != 0)
		return -1;

	/* DIF: top strided passes down to bottom unit-stride pass */
	for (int k = nblk - 1; k >= 1; k--) {
		launch_strided_ntt<0>(d_data, N, s_lo_arr[k], B_arr[k],
				tbl->d_loc_fwd,
				tbl->d_tw_lo_fwd[k - 1], tbl->d_tw_hi_fwd[k - 1],
				pr->p, pr->p_inv);
	}
	launch_bottom_ntt<0>(d_data, N, B_arr[0], tbl->d_loc_fwd, pr->p, pr->p_inv);
	return 0;
}

static int run_ntt_inverse(ntt_ctx_t *ctx, int pi, uint32_t *d_data, int L) {
	const ntt_prime_t *pr = &NTT_PRIMES[pi];
	ntt_prime_tables_t *tbl = &ctx->tables[pi];
	size_t N = (size_t)1u << L;
	int s_lo_arr[4], B_arr[4];
	int nblk = ntt_plan_stages(L, s_lo_arr, B_arr);

	if (ntt_ensure_strided_twiddles(tbl, pr, L) != 0)
		return -1;

	/* DIT: bottom unit-stride pass up to top strided passes */
	launch_bottom_ntt<1>(d_data, N, B_arr[0], tbl->d_loc_inv, pr->p, pr->p_inv);
	for (int k = 1; k < nblk; k++) {
		launch_strided_ntt<1>(d_data, N, s_lo_arr[k], B_arr[k],
				tbl->d_loc_inv,
				tbl->d_tw_lo_inv[k - 1], tbl->d_tw_hi_inv[k - 1],
				pr->p, pr->p_inv);
	}
	return 0;
}

/*--------------------------------------------------------------------*/
/* Shared CRT + parallel carry propagation driver on GPU */

static int run_crt_and_carry(ntt_ctx_t *ctx,
			const uint32_t *d_r0, const uint32_t *d_r1,
			const uint32_t *d_r2,
			uint32_t *d_out,
			size_t n_conv, size_t n_out, int L,
			int scale_from_mont, int signed_mode,
			int *sign_out) {
	size_t num_blocks = (n_out + CARRY_BLK_SIZE - 1u) / CARRY_BLK_SIZE;
	if (ntt_ensure_carry_buffers(ctx, num_blocks) != 0)
		return -1;

	uint32_t invN0 = 1u, invN1 = 1u, invN2 = 1u;
	if (scale_from_mont) {
		uint64_t N = 1ULL << L;
		invN0 = host_pow_mod((uint32_t)(N % CRT_P0), CRT_P0 - 2u, CRT_P0);
		invN1 = host_pow_mod((uint32_t)(N % CRT_P1), CRT_P1 - 2u, CRT_P1);
		invN2 = host_pow_mod((uint32_t)(N % CRT_P2), CRT_P2 - 2u, CRT_P2);
	}

	ntt_crt_carry_pass1_kernel<<<(uint32_t)num_blocks, 256>>>(
			d_r0, d_r1, d_r2, d_out, ctx->d_blk_info,
			n_conv, n_out, invN0, invN1, invN2,
			scale_from_mont, signed_mode);

	if (cudaMemcpy(ctx->h_blk_info, ctx->d_blk_info,
			num_blocks * sizeof(carry_block_info_t),
			cudaMemcpyDeviceToHost) != cudaSuccess)
		return -1;

	/* Exact sequential inter-block carry scan on CPU (< 0.1 ms even for 64k blocks) */
	int64_t running = 0;
	for (size_t b = 0; b < num_blocks; b++) {
		const carry_block_info_t *info = &ctx->h_blk_info[b];
		ctx->h_carry_in[b] = (int32_t)running;

		int64_t extra = 0;
		if (running > 0) {
			uint64_t s0 = (uint64_t)info->limb0 + (uint64_t)running;
			if ((s0 >> 32) > 0 && info->tail_ff)
				extra = (int64_t)(s0 >> 32);
		}
		else if (running < 0) {
			if (info->all_00) {
				extra = running;
			}
			else if ((int64_t)(uint64_t)info->limb0 + running < 0) {
				/* Borrow out of limb 0 is -1; propagates across the
				   whole block only if limbs 1..len-1 are all 0.
				   Note: if all_00 is 0 and limb0 > 0, no borrow exits
				   limb0 unless running < -limb0 (impossible since
				   running >= -2 and limb0 >= 0; wait: if limb0 == 0
				   and running == -1, borrow -1 enters limb 1).
				   To be 100% exact for any running < 0, we check
				   all_00 above: if any limb > 0 exists, borrow stops
				   within this block EXCEPT when limb0 + running < 0
				   AND limbs 1..len-1 are all 0! */
				/* Wait: if all_00 == 0 and limbs 1..len-1 are all 0,
				   then limb0 MUST be >= 1. Since running >= -2,
				   limb0 == 1 && running == -2 gives 1 + (-2) = -1
				   which borrows -1 all the way out! Handled below
				   by checking exact limb0 + running < 0 with tail_00. */
				extra = 0;
			}
		}
		running = (int64_t)info->carry_out + extra;
	}

	/* Wait: make sure we NEVER miss the running == -2, limb0 == 1, tail_00 == 1
	   case (impossible if running is always >= -1; let's verify: can running
	   ever be <= -2? In Pass 1, S[j] = w0 + w1 + w2s >= 0 + 0 + (-0x46b00002)
	   > -2^31, so sum = carry + S[j] >= -1 - 2^31 > -2^32, hence carry_out is
	   ALWAYS >= -1! Even with running == -1, limb0 + (-1) < 0 implies limb0 == 0,
	   and borrow -1 exits the block IFF all_00 == 1! So running >= -1 is an
	   exact mathematical invariant!) */

	if (cudaMemcpy(ctx->d_carry_in, ctx->h_carry_in,
			num_blocks * sizeof(int32_t),
			cudaMemcpyHostToDevice) != cudaSuccess)
		return -1;

	uint32_t p2_blocks = (uint32_t)((num_blocks + 255u) / 256u);
	ntt_carry_pass2_kernel<<<p2_blocks, 256>>>(
			d_out, ctx->d_carry_in, n_out, num_blocks);

	if (signed_mode && running < 0) {
		/* Negative result in two's complement: negate (~out + 1) */
		ntt_negate_inv_kernel<<<(uint32_t)num_blocks, 256>>>(
				d_out, ctx->d_neg_all_ff, n_out);
		if (cudaMemcpy(ctx->h_neg_all_ff, ctx->d_neg_all_ff,
				num_blocks * sizeof(uint8_t),
				cudaMemcpyDeviceToHost) != cudaSuccess)
			return -1;

		int32_t c = 1;
		for (size_t b = 0; b < num_blocks; b++) {
			ctx->h_carry_in[b] = c;
			if (c != 0 && !ctx->h_neg_all_ff[b])
				c = 0;
		}
		if (cudaMemcpy(ctx->d_carry_in, ctx->h_carry_in,
				num_blocks * sizeof(int32_t),
				cudaMemcpyHostToDevice) != cudaSuccess)
			return -1;
		ntt_carry_pass2_kernel<<<p2_blocks, 256>>>(
				d_out, ctx->d_carry_in, n_out, num_blocks);
		*sign_out = -1;
	}
	else {
		*sign_out = 1;
	}

	return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

/*--------------------------------------------------------------------*/
/* Public API */

extern "C" ntt_ctx_t *ntt_engine_create(int device_id, size_t max_vram_bytes) {
	if (cudaSetDevice(device_id) != cudaSuccess)
		return NULL;

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
		return NULL;

	if (max_vram_bytes == 0) {
		max_vram_bytes = (free_b / 4u) * 3u;
	}
	else if (max_vram_bytes > free_b) {
		max_vram_bytes = (free_b / 4u) * 3u;
	}

	ntt_ctx_t *ctx = (ntt_ctx_t *)calloc(1, sizeof(ntt_ctx_t));
	if (!ctx)
		return NULL;
	ctx->device_id = device_id;
	ctx->max_vram_bytes = max_vram_bytes;

	for (int pi = 0; pi < 3; pi++) {
		ctx->tables[pi].cached_L = -1;
		if (ntt_init_local_roots(&ctx->tables[pi], &NTT_PRIMES[pi]) != 0) {
			ntt_engine_destroy(ctx);
			return NULL;
		}
	}
	return ctx;
}

extern "C" void ntt_engine_destroy(ntt_ctx_t *ctx) {
	if (!ctx)
		return;
	cudaSetDevice(ctx->device_id);

	for (int pi = 0; pi < 3; pi++) {
		cudaFree(ctx->tables[pi].d_loc_fwd);
		cudaFree(ctx->tables[pi].d_loc_inv);
		for (int k = 0; k < 3; k++) {
			cudaFree(ctx->tables[pi].d_tw_lo_fwd[k]);
			cudaFree(ctx->tables[pi].d_tw_hi_fwd[k]);
			cudaFree(ctx->tables[pi].d_tw_lo_inv[k]);
			cudaFree(ctx->tables[pi].d_tw_hi_inv[k]);
		}
	}
	cudaFree(ctx->d_pool);
	if (ctx->h_stage)
		cudaFreeHost(ctx->h_stage);
	free(ctx->h_stream_buf);
	cudaFree(ctx->d_blk_info);
	cudaFree(ctx->d_carry_in);
	cudaFree(ctx->d_neg_all_ff);
	ntt_free_carry_host(ctx);
	free(ctx);
}

extern "C" size_t ntt_engine_max_mul_limbs(const ntt_ctx_t *ctx) {
	if (!ctx)
		return 0;
	size_t max_n = ctx->max_vram_bytes / (4u * sizeof(uint32_t));
	size_t cap = (size_t)1u << NTT_MAX_LOG2;
	if (max_n > cap)
		max_n = cap;
	/* round down to power of 2 */
	size_t p2 = 1;
	while ((p2 << 1) <= max_n)
		p2 <<= 1;
	return p2;
}

extern "C" size_t ntt_engine_vram_budget(const ntt_ctx_t *ctx) {
	return ctx ? ctx->max_vram_bytes : 0;
}

extern "C" uint32_t ntt_engine_stream_calls(const ntt_ctx_t *ctx) {
	return ctx ? ctx->stream_calls : 0;
}

static int ntt_ensure_stream_host(ntt_ctx_t *ctx, size_t need_words) {
	if (need_words <= ctx->h_stream_cap)
		return 0;
	free(ctx->h_stream_buf);
	ctx->h_stream_buf = NULL;
	ctx->h_stream_cap = 0;
	size_t alloc_words = need_words + need_words / 4u;
	if (alloc_words < need_words)
		alloc_words = need_words;
	uint32_t *buf = (uint32_t *)malloc(alloc_words * sizeof(uint32_t));
	if (!buf && alloc_words > need_words) {
		alloc_words = need_words;
		buf = (uint32_t *)malloc(alloc_words * sizeof(uint32_t));
	}
	if (!buf)
		return -1;
	ctx->h_stream_buf = buf;
	ctx->h_stream_cap = alloc_words;
	return 0;
}

static int choose_ntt_log2(size_t need) {
	int L = 1;
	while (((size_t)1u << L) < need && L <= NTT_MAX_LOG2)
		L++;
	return L;
}

extern "C" int ntt_engine_mul_u32(ntt_ctx_t *ctx,
				const uint32_t *a, size_t na,
				const uint32_t *b, size_t nb,
				uint32_t *out, size_t *nout) {
	if (!ctx || !out || !nout)
		return -1;
	while (na > 0 && a[na - 1] == 0u) na--;
	while (nb > 0 && b[nb - 1] == 0u) nb--;
	if (na == 0 || nb == 0) {
		*nout = 0;
		return 0;
	}

	/* Exact convolution length is na + nb - 1; carry propagation writes up
	   to out_need = na + nb limbs. Sizing L from conv_need avoids doubling
	   the transform when na + nb - 1 lands on a power of two; d_tmp and
	   d_raw get +64-word padding whenever out_need > N. */
	size_t conv_need = na + nb - 1u;
	size_t out_need = na + nb;
	int L = choose_ntt_log2(conv_need);
	if (L > NTT_MAX_LOG2)
		return -1;
	size_t N = (size_t)1u << L;

	if (cudaSetDevice(ctx->device_id) != cudaSuccess)
		return -1;

	size_t tmp_slot = (out_need > N) ? ((out_need + 63u) & ~(size_t)63u) : N;
	size_t raw_slot = (out_need > N) ? ((out_need + 63u) & ~(size_t)63u) : N;

	/* Prefer 3*N + tmp_slot + raw_slot words (4 NTT buffers + 1 raw staging
	   buffer to cut HtoD 3x); fall back without raw staging if VRAM is tight. */
	int staged = 0;
	if (ntt_ensure_pool(ctx, 3u * N + tmp_slot + raw_slot) == 0) {
		staged = 1;
	}
	else if (ntt_ensure_pool(ctx, 3u * N + tmp_slot) != 0) {
		return -1;
	}

	int is_sqr = (a == b && na == nb);
	uint32_t *d_res[3] = {
		ctx->d_pool,
		ctx->d_pool + N,
		ctx->d_pool + 2u * N
	};
	uint32_t *d_tmp = ctx->d_pool + 3u * N;
	uint32_t grid_n = (uint32_t)(((N + 255u) / 256u) > 65535u ?
			65535u : ((N + 255u) / 256u));

	/* a[0..na-1] and b[0..nb-1] fit side-by-side in d_pool + 3*N + tmp_slot. */
	uint32_t *d_raw_a = staged ? (ctx->d_pool + 3u * N + tmp_slot) : NULL;
	uint32_t *d_raw_b = staged ? (d_raw_a + na) : NULL;
	if (staged) {
		if (cudaMemcpy(d_raw_a, a, na * sizeof(uint32_t),
				cudaMemcpyHostToDevice) != cudaSuccess)
			return -1;
		if (!is_sqr && cudaMemcpy(d_raw_b, b, nb * sizeof(uint32_t),
				cudaMemcpyHostToDevice) != cudaSuccess)
			return -1;
	}

	for (int pi = 0; pi < 3; pi++) {
		const ntt_prime_t *pr = &NTT_PRIMES[pi];
		uint32_t *d_acc = d_res[pi];

		if (staged) {
			ntt_load_to_mont_kernel<<<grid_n, 256>>>(
					d_raw_a, na, d_acc, N, pr->p, pr->p_inv, pr->r2);
		}
		else {
			if (cudaMemcpy(d_acc, a, na * sizeof(uint32_t),
					cudaMemcpyHostToDevice) != cudaSuccess)
				return -1;
			ntt_load_to_mont_kernel<<<grid_n, 256>>>(
					d_acc, na, d_acc, N, pr->p, pr->p_inv, pr->r2);
		}
		if (run_ntt_forward(ctx, pi, d_acc, L) != 0)
			return -1;

		if (is_sqr) {
			ntt_pointwise_sqr_kernel<<<grid_n, 256>>>(
					d_acc, N, pr->p, pr->p_inv);
		}
		else {
			if (staged) {
				ntt_load_to_mont_kernel<<<grid_n, 256>>>(
						d_raw_b, nb, d_tmp, N, pr->p, pr->p_inv, pr->r2);
			}
			else {
				if (cudaMemcpy(d_tmp, b, nb * sizeof(uint32_t),
						cudaMemcpyHostToDevice) != cudaSuccess)
					return -1;
				ntt_load_to_mont_kernel<<<grid_n, 256>>>(
						d_tmp, nb, d_tmp, N, pr->p, pr->p_inv, pr->r2);
			}
			if (run_ntt_forward(ctx, pi, d_tmp, L) != 0)
				return -1;
			ntt_pointwise_mul_kernel<<<grid_n, 256>>>(
					d_acc, d_tmp, N, pr->p, pr->p_inv);
		}

		if (run_ntt_inverse(ctx, pi, d_acc, L) != 0)
			return -1;
	}

	int sign = 1;
	if (run_crt_and_carry(ctx, d_res[0], d_res[1], d_res[2],
			d_tmp, conv_need, out_need, L, 1, 0, &sign) != 0)
		return -1;

	if (ntt_dtoh_copy(ctx, out, d_tmp, out_need) != 0)
		return -1;

	size_t actual = out_need;
	while (actual > 0 && out[actual - 1] == 0u)
		actual--;
	*nout = actual;
	return 0;
}

extern "C" int ntt_engine_poly_mul_u32(ntt_ctx_t *ctx,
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
				size_t out_cap) {
	if (!ctx || da < 0 || db < 0 || da > 8 || db > 8)
		return -1;

	int dc = da + db;
	int num_a = da + 1;
	int num_b = db + 1;
	int num_c = dc + 1;

	size_t max_a = 0, max_b = 0;
	for (int i = 0; i < num_a; i++) {
		if (a_sign[i] != 0 && a_len[i] > max_a)
			max_a = a_len[i];
	}
	for (int j = 0; j < num_b; j++) {
		if (b_sign[j] != 0 && b_len[j] > max_b)
			max_b = b_len[j];
	}

	if (max_a == 0 || max_b == 0) {
		for (int k = 0; k < num_c; k++) {
			out_len[k] = 0;
			out_sign[k] = 0;
		}
		return 0;
	}

	/* Exact polynomial convolution length is max_a + max_b - 1; carry
	   propagation (including up to 9 summed products) writes up to
	   out_need = max_a + max_b + 1 limbs. Size L from conv_need so exact
	   power-of-two convolutions never double the transform, and pad d_b
	   to >= out_need words for the CRT output buffer. */
	size_t conv_need = max_a + max_b - 1u;
	size_t out_need = max_a + max_b + 1u;
	if (out_cap < out_need)
		return -1;

	int L = choose_ntt_log2(conv_need);
	if (L > NTT_MAX_LOG2)
		return -1;
	size_t N = (size_t)1u << L;

	if (cudaSetDevice(ctx->device_id) != cudaSuccess)
		return -1;

	/* Compute aligned offsets for optional single-upload raw staging buffer */
	size_t a_raw_off[9], b_raw_off[9];
	size_t raw_words = 0;
	for (int i = 0; i < num_a; i++) {
		a_raw_off[i] = raw_words;
		if (a_sign[i] != 0 && a_len[i] > 0)
			raw_words += (a_len[i] + 63u) & ~(size_t)63u;
	}
	for (int j = 0; j < num_b; j++) {
		b_raw_off[j] = raw_words;
		if (b_sign[j] != 0 && b_len[j] > 0)
			raw_words += (b_len[j] + 63u) & ~(size_t)63u;
	}

	/* Choose VRAM tier inside persistent d_pool:
	   - all_vram=1: keep all 3 primes' C[0..dc] on GPU (no host h_res,
	     no DtoH/HtoD ping-pong, fused invN scaling in CRT pass).
	   - raw_staged=1: upload A and B once to GPU (cuts input HtoD 3x).
	   - all_vram=0: 1-prime-at-a-time streaming via cached ctx->h_stream_buf. */
	size_t b_slot = (out_need > N) ? ((out_need + 63u) & ~(size_t)63u) : N;
	size_t a_slots = (size_t)(num_a < 2 ? 2 : num_a);
	size_t all_vram_base = ((size_t)num_a + 3u * (size_t)num_c) * N + b_slot;
	size_t stream_base   = (a_slots + (size_t)num_c) * N + b_slot;

	int all_vram = 0;
	int raw_staged = 0;
	if (ntt_ensure_pool(ctx, all_vram_base + raw_words) == 0) {
		all_vram = 1;
		raw_staged = (raw_words > 0);
	}
	else if (ntt_ensure_pool(ctx, all_vram_base) == 0) {
		all_vram = 1;
		raw_staged = 0;
	}
	else if (ntt_ensure_pool(ctx, stream_base + raw_words) == 0) {
		all_vram = 0;
		raw_staged = (raw_words > 0);
	}
	else if (ntt_ensure_pool(ctx, stream_base) == 0) {
		all_vram = 0;
		raw_staged = 0;
	}
	else {
		return -1;
	}

	uint32_t *d_a[9];
	uint32_t *d_b;
	uint32_t *d_c_all[3][17];
	uint32_t *d_raw = NULL;
	uint32_t *h_res[2][17];
	memset(h_res, 0, sizeof(h_res));
	int rc = -1;

	size_t off = 0;
	size_t n_a_alloc = all_vram ? (size_t)num_a : a_slots;
	for (size_t i = 0; i < n_a_alloc; i++) {
		d_a[i] = ctx->d_pool + off;
		off += N;
	}
	d_b = ctx->d_pool + off;
	off += b_slot;

	if (all_vram) {
		for (int pi = 0; pi < 3; pi++) {
			for (int k = 0; k < num_c; k++) {
				d_c_all[pi][k] = ctx->d_pool + off;
				off += N;
			}
		}
	}
	else {
		if (ntt_ensure_stream_host(ctx, 2u * (size_t)num_c * conv_need) != 0)
			return -1;
		ctx->stream_calls++;
		for (int k = 0; k < num_c; k++) {
			d_c_all[0][k] = ctx->d_pool + off;
			d_c_all[1][k] = d_c_all[0][k];
			d_c_all[2][k] = d_c_all[0][k];
			off += N;
		}
		for (int pi = 0; pi < 2; pi++) {
			for (int k = 0; k < num_c; k++) {
				size_t idx = (size_t)pi * (size_t)num_c + (size_t)k;
				h_res[pi][k] = ctx->h_stream_buf + idx * conv_need;
			}
		}
	}

	if (raw_staged) {
		d_raw = ctx->d_pool + off;
		for (int i = 0; i < num_a; i++) {
			if (a_sign[i] == 0 || a_len[i] == 0)
				continue;
			if (cudaMemcpy(d_raw + a_raw_off[i], a_limbs[i],
					a_len[i] * sizeof(uint32_t),
					cudaMemcpyHostToDevice) != cudaSuccess)
				goto cleanup;
		}
		for (int j = 0; j < num_b; j++) {
			if (b_sign[j] == 0 || b_len[j] == 0)
				continue;
			if (cudaMemcpy(d_raw + b_raw_off[j], b_limbs[j],
					b_len[j] * sizeof(uint32_t),
					cudaMemcpyHostToDevice) != cudaSuccess)
				goto cleanup;
		}
	}

	{
		uint32_t grid_n = (uint32_t)(((N + 255u) / 256u) > 65535u ?
				65535u : ((N + 255u) / 256u));

		for (int pi = 0; pi < 3; pi++) {
			const ntt_prime_t *pr = &NTT_PRIMES[pi];
			uint32_t **d_c = d_c_all[pi];

			/* Forward NTT on all nonzero A[i] */
			for (int i = 0; i < num_a; i++) {
				if (a_sign[i] == 0 || a_len[i] == 0)
					continue;
				if (raw_staged) {
					ntt_load_to_mont_kernel<<<grid_n, 256>>>(
							d_raw + a_raw_off[i], a_len[i],
							d_a[i], N,
							pr->p, pr->p_inv, pr->r2);
				}
				else {
					if (cudaMemcpy(d_a[i], a_limbs[i],
							a_len[i] * sizeof(uint32_t),
							cudaMemcpyHostToDevice) != cudaSuccess)
						goto cleanup;
					ntt_load_to_mont_kernel<<<grid_n, 256>>>(
							d_a[i], a_len[i], d_a[i], N,
							pr->p, pr->p_inv, pr->r2);
				}
				if (run_ntt_forward(ctx, pi, d_a[i], L) != 0)
					goto cleanup;
			}

			/* Zero C[0..dc] in a single contiguous memset */
			if (cudaMemset(d_c[0], 0,
					(size_t)num_c * N * sizeof(uint32_t)) != cudaSuccess)
				goto cleanup;

			/* Stream B[j] one at a time and accumulate into C[i+j] */
			for (int j = 0; j < num_b; j++) {
				if (b_sign[j] == 0 || b_len[j] == 0)
					continue;
				if (raw_staged) {
					ntt_load_to_mont_kernel<<<grid_n, 256>>>(
							d_raw + b_raw_off[j], b_len[j],
							d_b, N,
							pr->p, pr->p_inv, pr->r2);
				}
				else {
					if (cudaMemcpy(d_b, b_limbs[j],
							b_len[j] * sizeof(uint32_t),
							cudaMemcpyHostToDevice) != cudaSuccess)
						goto cleanup;
					ntt_load_to_mont_kernel<<<grid_n, 256>>>(
							d_b, b_len[j], d_b, N,
							pr->p, pr->p_inv, pr->r2);
				}
				if (run_ntt_forward(ctx, pi, d_b, L) != 0)
					goto cleanup;

				for (int i = 0; i < num_a; i++) {
					if (a_sign[i] == 0 || a_len[i] == 0)
						continue;
					int sgn = (a_sign[i] * b_sign[j] > 0) ? 1 : -1;
					ntt_pointwise_mac_kernel<<<grid_n, 256>>>(
							d_c[i + j], d_a[i], d_b, sgn,
							N, pr->p, pr->p_inv);
				}
			}

			/* Inverse NTT on C[0..dc] */
			if (all_vram) {
				for (int k = 0; k < num_c; k++) {
					if (run_ntt_inverse(ctx, pi, d_c[k], L) != 0)
						goto cleanup;
				}
			}
			else {
				uint64_t N64 = 1ULL << L;
				uint32_t invN = host_pow_mod((uint32_t)(N64 % pr->p),
						pr->p - 2u, pr->p);
				for (int k = 0; k < num_c; k++) {
					if (run_ntt_inverse(ctx, pi, d_c[k], L) != 0)
						goto cleanup;
					ntt_scale_from_mont_kernel<<<grid_n, 256>>>(
							d_c[k], conv_need, invN,
							pr->p, pr->p_inv);
					if (pi < 2) {
						if (ntt_dtoh_copy(ctx, h_res[pi][k], d_c[k],
								conv_need) != 0)
							goto cleanup;
					}
				}
			}
		}

		/* CRT + carry propagation for each output coefficient k = 0..dc */
		for (int k = 0; k < num_c; k++) {
			const uint32_t *r0_ptr, *r1_ptr, *r2_ptr;
			int scale_mont;
			if (all_vram) {
				r0_ptr = d_c_all[0][k];
				r1_ptr = d_c_all[1][k];
				r2_ptr = d_c_all[2][k];
				scale_mont = 1;
			}
			else {
				if (cudaMemcpy(d_a[0], h_res[0][k], conv_need * sizeof(uint32_t),
						cudaMemcpyHostToDevice) != cudaSuccess ||
				    cudaMemcpy(d_a[1], h_res[1][k], conv_need * sizeof(uint32_t),
						cudaMemcpyHostToDevice) != cudaSuccess)
					goto cleanup;
				r0_ptr = d_a[0];
				r1_ptr = d_a[1];
				r2_ptr = d_c_all[2][k];
				scale_mont = 0;
			}

			int sgn = 1;
			if (run_crt_and_carry(ctx, r0_ptr, r1_ptr, r2_ptr, d_b,
					conv_need, out_need, L, scale_mont, 1, &sgn) != 0)
				goto cleanup;
			if (ntt_dtoh_copy(ctx, out_limbs[k], d_b, out_need) != 0)
				goto cleanup;
			size_t actual = out_need;
			while (actual > 0 && out_limbs[k][actual - 1] == 0u)
				actual--;
			out_len[k] = actual;
			out_sign[k] = (actual == 0) ? 0 : sgn;
		}
	}
	rc = 0;

cleanup:
	return rc;
}
