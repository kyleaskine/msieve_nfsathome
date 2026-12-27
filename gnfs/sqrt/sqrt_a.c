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

#include "sqrt.h"
#ifdef HAVE_OMP
#include <omp.h>
#endif
#ifdef HAVE_CUDA
#include "ntt_engine.h"
#endif

	/* This code computes the algebraic square root by
	   brute force. Given a collection of relations, each
	   of which is a polynomial p(x) = a*c-b*x for constant c
	   and various (a,b):

	   - Multiply all the relations together, modulo the
	     monic version of the algebraic polynomial f(x), 
	     of degree d. The result is a polynomial S(x) of degree
	     d-1 with arbitrary precision (very large) coefficients

	   - Find the polynomial that equals S(x) when squared
	     modulo f(x), using q-adic Newton iteration. This will
	     have coefficients about half the size of those in S(x)

	   - Convert the result to an integer modulo n by substituting
	     the root m of f(x) modulo n for x

	   None of the basic NFS papers consider this method to be
	   a viable option, but all of those papers were written
	   in the early to mid 1990s and computers were expensive and
	   limited then. On a modern machine, the memory consumed
	   by the direct method is not excessive (it's comparable to
	   the memory needed for the NFS linear algebra) and the 
	   runtime for optimized code using FFT-based multiplication
	   is quite reasonable. The big advantage of this method is
	   its simplicity; properly implementing the more standard
	   algorithms by Montgomery / Nguyen for the algebraic square
	   root would require approximately 100x as much code, plus
	   large amounts of very difficult algebraic number theory */
	     
/* When an mpz_poly_t is monic, the highest-order coefficient
   (i.e. one) is considered implicit, and is *not* reflected
   in the degree */

/* bag of quantities needed for computing S(x) */

typedef struct sqrt_gpu_t sqrt_gpu_t;

typedef struct {
	mpz_poly_t *monic_poly;
	abpair_t *rlist;
	mpz_t c;
	sqrt_gpu_t *gpu;
} relation_prod_t;

/*-------------------------------------------------------------------*/
#ifdef HAVE_CUDA

/* GPU NTT acceleration for large integer & polynomial arithmetic in
   alg_square_root(). Below these 32-bit-limb thresholds, CPU GMP
   (plus OpenMP tasks in the relation product tree) is already faster
   than PCIe launch overhead. */

#define GPU_MUL_MIN_U32        32768u  /* 1M bits */
#define GPU_POLY_MIN_U32       32768u  /* 1M bits (serial / opportunistic) */
#define GPU_POLY_PAR_FORCE_U32 262144u /* 8M bits (blocking GPU inside OpenMP tree) */
#define GPU_BARRETT_MIN_U32    32768u  /* 1M bits */
#define GPU_BARRETT_MAX_CHUNKS 4u      /* fall back to parallel CPU when |a|/q > 4 */
#define GPU_BARRETT_SEED_BITS  262144u

typedef ntt_ctx_t *(*ntt_create_fn)(int, size_t);
typedef void (*ntt_destroy_fn)(ntt_ctx_t *);
typedef size_t (*ntt_max_mul_fn)(const ntt_ctx_t *);
typedef size_t (*ntt_vram_budget_fn)(const ntt_ctx_t *);
typedef uint32_t (*ntt_stream_calls_fn)(const ntt_ctx_t *);
typedef int (*ntt_mul_u32_fn)(ntt_ctx_t *, const uint32_t *, size_t,
			const uint32_t *, size_t, uint32_t *, size_t *);
typedef int (*ntt_poly_mul_u32_fn)(ntt_ctx_t *,
			const uint32_t *const *, const size_t *, const int *, int,
			const uint32_t *const *, const size_t *, const int *, int,
			uint32_t **, size_t *, int *, size_t);

struct sqrt_gpu_t {
	ntt_ctx_t *ctx;
#ifndef MSIEVE_CUDA_SINGLE_BINARY
	libhandle_t dso;
#endif
	ntt_destroy_fn fn_destroy;
	ntt_max_mul_fn fn_max_mul;
	ntt_vram_budget_fn fn_vram_budget;
	ntt_stream_calls_fn fn_stream_calls;
	ntt_mul_u32_fn fn_mul_u32;
	ntt_poly_mul_u32_fn fn_poly_mul_u32;
#ifdef HAVE_OMP
	omp_lock_t lock;
#endif
	uint32 poly_calls;
	uint32 mul_calls;
	uint32 mod_calls;
	uint32 stream_logged;
};

static sqrt_gpu_t *sqrt_gpu_init(msieve_obj *obj) {
	sqrt_gpu_t *gpu;
	ntt_create_fn fn_create = NULL;
	size_t max_vram_bytes = 0;

	if (obj->nfs_args != NULL &&
	    strstr(obj->nfs_args, "gpu_sqrt=0") != NULL) {
		logprintf(obj, "GPU algebraic square root disabled (gpu_sqrt=0)\n");
		return NULL;
	}

	if (obj->nfs_args != NULL) {
		const char *p = strstr(obj->nfs_args, "gpu_sqrt_mem=");
		if (p != NULL) {
			unsigned long mb = strtoul(p + 13, NULL, 10);
			if (mb > 0)
				max_vram_bytes = (size_t)mb * 1024u * 1024u;
		}
	}

#ifdef HAVE_MPI
	if (obj->mpi_size > 1 && max_vram_bytes == 0) {
		logprintf(obj, "note: skipping GPU algebraic square root in MPI "
				"mode (pass gpu_sqrt_mem=MB to set a per-rank "
				"VRAM budget)\n");
		return NULL;
	}
#endif

	gpu = (sqrt_gpu_t *)xcalloc(1, sizeof(sqrt_gpu_t));

#ifdef MSIEVE_CUDA_SINGLE_BINARY
	fn_create = ntt_engine_create;
	gpu->fn_destroy = ntt_engine_destroy;
	gpu->fn_max_mul = ntt_engine_max_mul_limbs;
	gpu->fn_vram_budget = ntt_engine_vram_budget;
	gpu->fn_stream_calls = ntt_engine_stream_calls;
	gpu->fn_mul_u32 = ntt_engine_mul_u32;
	gpu->fn_poly_mul_u32 = ntt_engine_poly_mul_u32;
#else
	{
#if defined(WIN32) || defined(_WIN64)
		const char *names[2] = { "cub/ntt_engine.dll", "ntt_engine.dll" };
#else
		const char *names[2] = { "cub/ntt_engine.so", "./ntt_engine.so" };
#endif
		const char *missing = NULL;
		int i;
		for (i = 0; i < 2 && gpu->dso == NULL; i++)
			gpu->dso = load_dynamic_lib(names[i]);
		if (gpu->dso == NULL) {
			logprintf(obj, "note: ntt_engine library not found; "
					"using CPU for algebraic square root\n");
			free(gpu);
			return NULL;
		}
		fn_create = (ntt_create_fn)get_lib_symbol(gpu->dso, "ntt_engine_create");
		gpu->fn_destroy = (ntt_destroy_fn)get_lib_symbol(gpu->dso, "ntt_engine_destroy");
		gpu->fn_max_mul = (ntt_max_mul_fn)get_lib_symbol(gpu->dso, "ntt_engine_max_mul_limbs");
		gpu->fn_vram_budget = (ntt_vram_budget_fn)get_lib_symbol(gpu->dso, "ntt_engine_vram_budget");
		gpu->fn_stream_calls = (ntt_stream_calls_fn)get_lib_symbol(gpu->dso, "ntt_engine_stream_calls");
		gpu->fn_mul_u32 = (ntt_mul_u32_fn)get_lib_symbol(gpu->dso, "ntt_engine_mul_u32");
		gpu->fn_poly_mul_u32 = (ntt_poly_mul_u32_fn)get_lib_symbol(gpu->dso, "ntt_engine_poly_mul_u32");
		if (!fn_create) missing = "ntt_engine_create";
		else if (!gpu->fn_destroy) missing = "ntt_engine_destroy";
		else if (!gpu->fn_max_mul) missing = "ntt_engine_max_mul_limbs";
		else if (!gpu->fn_mul_u32) missing = "ntt_engine_mul_u32";
		else if (!gpu->fn_poly_mul_u32) missing = "ntt_engine_poly_mul_u32";
		if (missing != NULL) {
			logprintf(obj, "note: ntt_engine library missing symbol '%s'; "
					"using CPU for algebraic square root\n",
					missing);
			unload_dynamic_lib(gpu->dso);
			free(gpu);
			return NULL;
		}
	}
#endif

	gpu->ctx = fn_create((int)obj->which_gpu, max_vram_bytes);
	if (gpu->ctx == NULL) {
		logprintf(obj, "note: GPU %u NTT init failed; "
				"using CPU for algebraic square root\n",
				obj->which_gpu);
#ifndef MSIEVE_CUDA_SINGLE_BINARY
		if (gpu->dso != NULL)
			unload_dynamic_lib(gpu->dso);
#endif
		free(gpu);
		return NULL;
	}

#ifdef HAVE_OMP
	omp_init_lock(&gpu->lock);
#endif
	{
		size_t max_mul = gpu->fn_max_mul(gpu->ctx);
		size_t budget_b = gpu->fn_vram_budget ?
				gpu->fn_vram_budget(gpu->ctx) :
				(max_mul * 4u * sizeof(uint32_t));
		/* Degree-5 all-VRAM poly mul needs ~38*N words (streaming tier ~15*N) */
		size_t max_poly_all = 1;
		while ((max_poly_all << 1) <= max_mul &&
		       (max_poly_all << 1) * 38u * sizeof(uint32_t) <= budget_b)
			max_poly_all <<= 1;
		logprintf(obj, "using GPU %u for algebraic square root "
				"(VRAM budget %.2f GB; max NTT %.2fB-bit big mul, "
				"%.2fB-bit deg-5 all-VRAM poly)\n",
				obj->which_gpu,
				(double)budget_b / (1024.0 * 1024.0 * 1024.0),
				(double)max_mul * 32.0 / 1e9,
				(double)max_poly_all * 32.0 / 1e9);
	}
	return gpu;
}

static void sqrt_gpu_free(msieve_obj *obj, sqrt_gpu_t *gpu) {
	uint32 stream_cnt = 0;
	if (gpu == NULL)
		return;
	if (gpu->ctx != NULL && gpu->fn_stream_calls != NULL)
		stream_cnt = gpu->fn_stream_calls(gpu->ctx);
	if (stream_cnt > 0) {
		logprintf(obj, "GPU sqrt stats: %u poly muls (%u host-streamed), "
				"%u big muls, %u Barrett mods\n",
				gpu->poly_calls, stream_cnt,
				gpu->mul_calls, gpu->mod_calls);
	}
	else {
		logprintf(obj, "GPU sqrt stats: %u poly muls, %u big muls, "
				"%u Barrett mods\n",
				gpu->poly_calls, gpu->mul_calls, gpu->mod_calls);
	}
#ifdef HAVE_OMP
	omp_destroy_lock(&gpu->lock);
#endif
	if (gpu->ctx != NULL && gpu->fn_destroy != NULL)
		gpu->fn_destroy(gpu->ctx);
#ifndef MSIEVE_CUDA_SINGLE_BINARY
	if (gpu->dso != NULL)
		unload_dynamic_lib(gpu->dso);
#endif
	free(gpu);
}

/* Fast little-endian 64-bit GMP <-> uint32_t bridge (zero-copy read when
   GMP limbs are native 64-bit without nails, portable fallback otherwise). */
static size_t mpz_u32_length(const mpz_t z) {
	size_t n = mpz_size(z);
	if (n == 0)
		return 0;
#if GMP_NAIL_BITS == 0 && GMP_LIMB_BITS == 64 && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || \
     (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
	{
		const mp_limb_t *p = mpz_limbs_read(z);
		size_t n32 = n * 2;
		if ((p[n - 1] >> 32) == 0)
			n32--;
		return n32;
	}
#else
	return (mpz_sizeinbase(z, 2) + 31) / 32;
#endif
}

static const uint32_t *mpz_borrow_u32(const mpz_t z, size_t *len_out,
				uint32_t **owned_buf) {
	size_t n = mpz_size(z);
	*owned_buf = NULL;
	if (n == 0) {
		*len_out = 0;
		return NULL;
	}
#if GMP_NAIL_BITS == 0 && GMP_LIMB_BITS == 64 && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || \
     (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
	{
		const mp_limb_t *p = mpz_limbs_read(z);
		size_t n32 = n * 2;
		if ((p[n - 1] >> 32) == 0)
			n32--;
		*len_out = n32;
		return (const uint32_t *)p;
	}
#else
	{
		size_t count = 0;
		size_t need = (mpz_sizeinbase(z, 2) + 31) / 32;
		uint32_t *buf = (uint32_t *)xmalloc(need * sizeof(uint32_t));
		mpz_export(buf, &count, -1, sizeof(uint32_t), 0, 0, z);
		*len_out = count;
		*owned_buf = buf;
		return buf;
	}
#endif
}

/* Zero-copy output buffer helpers for LE 64-bit GMP limbs (avoids extra
   malloc + memcpy of multi-hundred-MB NTT results). */
static uint32_t *mpz_alloc_u32_out(mpz_t z, size_t cap_u32,
				uint32_t **owned_buf) {
	*owned_buf = NULL;
#if GMP_NAIL_BITS == 0 && GMP_LIMB_BITS == 64 && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || \
     (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
	{
		size_t n64 = (cap_u32 + 1u) / 2u;
		if (n64 == 0)
			n64 = 1;
		return (uint32_t *)mpz_limbs_write(z, (mp_size_t)n64);
	}
#else
	{
		uint32_t *buf = (uint32_t *)malloc(
				(cap_u32 > 0 ? cap_u32 : 1u) * sizeof(uint32_t));
		*owned_buf = buf;
		return buf;
	}
#endif
}

static void mpz_finish_u32_out(mpz_t z, uint32_t *buf, uint32_t *owned_buf,
				size_t n32, int sign) {
	while (n32 > 0 && buf[n32 - 1] == 0u)
		n32--;
#if GMP_NAIL_BITS == 0 && GMP_LIMB_BITS == 64 && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || \
     (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
	(void)owned_buf;
	if (n32 == 0 || sign == 0) {
		mpz_limbs_finish(z, 0);
	}
	else {
		size_t n64 = (n32 + 1u) / 2u;
		if (n32 & 1u)
			buf[n32] = 0u;
		mpz_limbs_finish(z, sign < 0 ? -(mp_size_t)n64 : (mp_size_t)n64);
	}
#else
	if (n32 == 0 || sign == 0) {
		mpz_set_ui(z, 0);
	}
	else {
		mpz_import(z, n32, -1, sizeof(uint32_t), 0, 0, buf);
		if (sign < 0)
			mpz_neg(z, z);
	}
	free(owned_buf);
#endif
}

static void gpu_mpz_mul(sqrt_gpu_t *gpu, mpz_t r, const mpz_t a, const mpz_t b) {
	size_t na, nb, nout = 0;
	int sa = mpz_sgn(a), sb = mpz_sgn(b);
	int aliased;
	uint32_t *own_a = NULL, *own_b = NULL, *own_out = NULL, *out_buf = NULL;
	const uint32_t *pa, *pb;
	mpz_t tmp_r;
	int rc;

	if (sa == 0 || sb == 0) {
		mpz_set_ui(r, 0);
		return;
	}
	if (gpu == NULL) {
		mpz_mul(r, a, b);
		return;
	}

	na = mpz_u32_length(a);
	nb = mpz_u32_length(b);
	if (na < GPU_MUL_MIN_U32 || nb < GPU_MUL_MIN_U32) {
		mpz_mul(r, a, b);
		return;
	}

	pa = mpz_borrow_u32(a, &na, &own_a);
	if (a == b) {
		pb = pa;
		nb = na;
	}
	else {
		pb = mpz_borrow_u32(b, &nb, &own_b);
	}

	aliased = (r == a || r == b);
	if (aliased) {
		mpz_init(tmp_r);
		out_buf = mpz_alloc_u32_out(tmp_r, na + nb + 1, &own_out);
	}
	else {
		out_buf = mpz_alloc_u32_out(r, na + nb + 1, &own_out);
	}
	if (out_buf == NULL) {
		if (aliased)
			mpz_clear(tmp_r);
		free(own_a);
		free(own_b);
		mpz_mul(r, a, b);
		return;
	}

#ifdef HAVE_OMP
	omp_set_lock(&gpu->lock);
#endif
	rc = gpu->fn_mul_u32(gpu->ctx, pa, na, pb, nb, out_buf, &nout);
	if (rc == 0)
		gpu->mul_calls++;
#ifdef HAVE_OMP
	omp_unset_lock(&gpu->lock);
#endif

	free(own_a);
	free(own_b);

	if (rc == 0) {
		int sgn = (sa * sb > 0) ? 1 : -1;
		if (aliased) {
			mpz_finish_u32_out(tmp_r, out_buf, own_out, nout, sgn);
			mpz_swap(r, tmp_r);
			mpz_clear(tmp_r);
		}
		else {
			mpz_finish_u32_out(r, out_buf, own_out, nout, sgn);
		}
	}
	else {
		free(own_out);
		if (aliased)
			mpz_clear(tmp_r);
		else if (own_out == NULL)
			mpz_limbs_finish(r, 0);
		mpz_mul(r, a, b);
	}
}

/* Barrett modular reduction context for a fixed large modulus q.
   Precomputes mu <= floor(2^(64*k) / q) once per Newton step using GPU
   Newton reciprocal doubling, then reduces arbitrarily large signed
   integers via chunked base-2^(32*k) Barrett steps. */

typedef struct {
	int active;
	size_t k;        /* ceil(bitlen(q) / 32) */
	mpz_t q;
	mpz_t mu;
} gpu_barrett_t;

static void gpu_barrett_clear(gpu_barrett_t *bar) {
	if (bar->active) {
		mpz_clear(bar->q);
		mpz_clear(bar->mu);
		bar->active = 0;
	}
}

static void gpu_barrett_init(gpu_barrett_t *bar, sqrt_gpu_t *gpu, const mpz_t q) {
	size_t bits_q, k, target_bits, p;
	mpz_t q_p, x, x2, u;

	bar->active = 0;
	if (gpu == NULL || mpz_sgn(q) <= 0)
		return;

	bits_q = mpz_sizeinbase(q, 2);
	k = (bits_q + 31) / 32;
	if (k < GPU_BARRETT_MIN_U32)
		return;
	/* Guard against 32-bit mp_bitcnt_t overflow on LLP64 platforms */
	if ((uint64)64 * (uint64)k + 64ULL > (uint64)((mp_bitcnt_t)-1))
		return;

	target_bits = 64 * k - bits_q + 1;
	p = (target_bits < GPU_BARRETT_SEED_BITS) ?
			target_bits : GPU_BARRETT_SEED_BITS;

	mpz_init(q_p);
	mpz_init(x);
	mpz_init(x2);
	mpz_init(u);

	if (p <= bits_q)
		mpz_tdiv_q_2exp(q_p, q, (mp_bitcnt_t)(bits_q - p));
	else
		mpz_mul_2exp(q_p, q, (mp_bitcnt_t)(p - bits_q));

	mpz_set_ui(u, 1);
	mpz_mul_2exp(u, u, (mp_bitcnt_t)(2 * p));
	mpz_tdiv_q(x, u, q_p);

	while (p < target_bits) {
		size_t p2 = 2 * p;
		if (p2 > target_bits)
			p2 = target_bits;
		if (p2 <= bits_q)
			mpz_tdiv_q_2exp(q_p, q, (mp_bitcnt_t)(bits_q - p2));
		else
			mpz_mul_2exp(q_p, q, (mp_bitcnt_t)(p2 - bits_q));

		gpu_mpz_mul(gpu, x2, x, x);
		gpu_mpz_mul(gpu, u, q_p, x2);
		mpz_tdiv_q_2exp(u, u, (mp_bitcnt_t)(2 * p));
		mpz_mul_2exp(x, x, (mp_bitcnt_t)(p2 - p + 1));
		mpz_sub(x, x, u);
		p = p2;
	}

	mpz_tdiv_q_2exp(x, x, 1);
	if (mpz_cmp_ui(x, 8) > 0)
		mpz_sub_ui(x, x, 8);

	mpz_init_set(bar->q, q);
	mpz_init(bar->mu);
	mpz_swap(bar->mu, x);
	bar->k = k;
	bar->active = 1;

	mpz_clear(q_p);
	mpz_clear(x);
	mpz_clear(x2);
	mpz_clear(u);
}

static void gpu_mpz_fdiv_r(sqrt_gpu_t *gpu, const gpu_barrett_t *bar,
			mpz_t res, const mpz_t a, const mpz_t q) {
	int neg;
	size_t na, k, shift_k, nchunks, c;
	mpz_t v, rem, chunk, cur, a_hi, quo, pq;

	if (gpu == NULL || bar == NULL || !bar->active) {
		mpz_fdiv_r(res, a, q);
		return;
	}
	if (mpz_sgn(a) == 0) {
		mpz_set_ui(res, 0);
		return;
	}

	neg = (mpz_sgn(a) < 0);
	na = mpz_u32_length(a);
	k = bar->k;
	if (na < k) {
		if (!neg) {
			mpz_set(res, a);
		}
		else {
			/* a < 0 and |a| < q => floor mod is q + a */
			mpz_add(res, bar->q, a);
		}
		return;
	}

	shift_k = 32 * k;
	nchunks = (na + k - 1) / k;
	if (nchunks > GPU_BARRETT_MAX_CHUNKS ||
	    (uint64)nchunks * (uint64)shift_k > (uint64)((mp_bitcnt_t)-1)) {
		mpz_fdiv_r(res, a, q);
		return;
	}

	mpz_init(v);
	mpz_abs(v, a);
	if (mpz_cmp(v, bar->q) < 0) {
		if (neg && mpz_sgn(v) > 0)
			mpz_sub(res, bar->q, v);
		else
			mpz_swap(res, v);
		mpz_clear(v);
		return;
	}

	mpz_init(rem);
	mpz_init(a_hi);
	mpz_init(quo);
	mpz_init(pq);

	if (nchunks <= 2) {
		/* Fast single-step Barrett reduction for |a| < 2^(64*k)
		   (covers every post-multiply mod q in get_final_sqrt). */
		mpz_tdiv_q_2exp(a_hi, v, (mp_bitcnt_t)(32 * (k - 1)));
		gpu_mpz_mul(gpu, quo, a_hi, bar->mu);
		mpz_tdiv_q_2exp(quo, quo, (mp_bitcnt_t)(32 * (k + 1)));

		gpu_mpz_mul(gpu, pq, quo, bar->q);
		mpz_sub(rem, v, pq);
		while (mpz_sgn(rem) < 0)
			mpz_add(rem, rem, bar->q);
		while (mpz_cmp(rem, bar->q) >= 0)
			mpz_sub(rem, rem, bar->q);
	}
	else {
		mpz_init(chunk);
		mpz_init(cur);

		/* Extract top chunk */
		mpz_tdiv_q_2exp(rem, v, (mp_bitcnt_t)((nchunks - 1) * shift_k));
		while (mpz_cmp(rem, bar->q) >= 0)
			mpz_sub(rem, rem, bar->q);

		for (c = nchunks - 1; c > 0; c--) {
			size_t bit_lo = (c - 1) * shift_k;
			mpz_tdiv_q_2exp(chunk, v, (mp_bitcnt_t)bit_lo);
			mpz_tdiv_r_2exp(chunk, chunk, (mp_bitcnt_t)shift_k);

			mpz_mul_2exp(cur, rem, (mp_bitcnt_t)shift_k);
			mpz_add(cur, cur, chunk);

			mpz_tdiv_q_2exp(a_hi, cur, (mp_bitcnt_t)(32 * (k - 1)));
			gpu_mpz_mul(gpu, quo, a_hi, bar->mu);
			mpz_tdiv_q_2exp(quo, quo, (mp_bitcnt_t)(32 * (k + 1)));

			gpu_mpz_mul(gpu, pq, quo, bar->q);
			mpz_sub(rem, cur, pq);
			while (mpz_sgn(rem) < 0)
				mpz_add(rem, rem, bar->q);
			while (mpz_cmp(rem, bar->q) >= 0)
				mpz_sub(rem, rem, bar->q);
		}

		mpz_clear(chunk);
		mpz_clear(cur);
	}

	if (neg && mpz_sgn(rem) > 0)
		mpz_sub(rem, bar->q, rem);

	mpz_swap(res, rem);
#ifdef HAVE_OMP
#pragma omp atomic
#endif
	gpu->mod_calls++;

	mpz_clear(v);
	mpz_clear(rem);
	mpz_clear(a_hi);
	mpz_clear(quo);
	mpz_clear(pq);
}

#endif /* HAVE_CUDA */

/*-------------------------------------------------------------------*/
static void mpz_poly_mod_q(mpz_poly_t *p, mpz_t q, mpz_poly_t *res,
			sqrt_gpu_t *gpu, const void *barrett_ptr) {

	uint32 i;

	/* also trim aggressively the memory use of the
	   computed remainders; the algebraic square root has
	   comparatively few arithmetic operations but the
	   memory use for large problems is a concern */

#ifdef HAVE_CUDA
	const gpu_barrett_t *bar = (const gpu_barrett_t *)barrett_ptr;
	int use_gpu_barrett = 0;
	if (gpu != NULL && bar != NULL && bar->active) {
		size_t max_na = 0;
		for (i = 0; i <= p->degree; i++) {
			size_t na = mpz_u32_length(p->coeff[i]);
			if (na > max_na)
				max_na = na;
		}
		if (max_na <= (size_t)GPU_BARRETT_MAX_CHUNKS * bar->k)
			use_gpu_barrett = 1;
	}
	if (use_gpu_barrett) {
		for (i = 0; i <= p->degree; i++) {
			uint64 pbits, resbits;
			pbits = mpz_sizeinbase(p->coeff[i], 2);
			gpu_mpz_fdiv_r(gpu, bar, res->coeff[i], p->coeff[i], q);
			resbits = mpz_sizeinbase(res->coeff[i], 2);
			if (pbits > resbits + 1000)
				mpz_realloc2(res->coeff[i], resbits + 500);
		}
	}
	else
#else
	(void)gpu;
	(void)barrett_ptr;
#endif
	{
#pragma omp parallel for
		for (i = 0; i <= p->degree; i++) {
			uint64 pbits, resbits;
			pbits = mpz_sizeinbase(p->coeff[i], 2);
			mpz_fdiv_r(res->coeff[i], p->coeff[i], q);
			resbits = mpz_sizeinbase(res->coeff[i], 2);

			if (pbits > resbits + 1000)
				mpz_realloc2(res->coeff[i], resbits + 500);
		}
	}

	/* recalculate the degree */

	for (i = p->degree; i; i--) {
		if (mpz_sgn(res->coeff[i]) != 0)
			break;
	}
	res->degree = i;
}

/*-------------------------------------------------------------------*/
static void mpz_poly_bits(mpz_poly_t *p, 
			uint64 *total_bits, uint64 *max_bits) {

	uint32 i;
	uint64 bits1, bits2;

	for (i = bits1 = bits2 = 0; i <= p->degree; i++) {
		uint64 curr_bits = mpz_sizeinbase(p->coeff[i], 2);
		bits1 += curr_bits;
		bits2 = MAX(bits2, curr_bits);
	}

	*total_bits = bits1;
	*max_bits = bits2;
}

/*-------------------------------------------------------------------*/
static void mpz_poly_monic_derivative(mpz_poly_t *src, mpz_poly_t *dest) {
	
	uint32 i;

	/* compute the coefficients of the derivative of src,
	   assumed to be monic */

	for (i = 0; i < src->degree; i++) {
		mpz_mul_ui(dest->coeff[i], src->coeff[i+1], 
				(unsigned long)(i+1));
	}
	mpz_set_ui(dest->coeff[i], (unsigned long)(i+1));

	dest->degree = src->degree;
	for (i++; i <= MAX_POLY_DEGREE; i++)
		mpz_realloc2(dest->coeff[i], 1);
}

/*-------------------------------------------------------------------*/
/* GMP multiplies on one thread, and the Newton iteration below only has
   as many multiplications to offer at a time as the algebraic polynomial
   has coefficients -- six for a sextic. On a node with many more cores
   than that, most of them sit idle through the part of the square root
   that costs the most. One level of Karatsuba splits each multiplication
   into three of half the size, which can go to the same OpenMP team:
   1.5x the total work for up to 3x the multiplications in flight.

   Whether that trade wins depends on how many cores are going spare, so
   poly_mul_should_split() decides per call. Six in flight reach 4.45x of
   single-thread multiply throughput on 8 cores and eighteen only reach
   6.24x -- a gain of 1.40x against 1.5x more work, so splitting loses
   there. On 48 cores the same two figures are 5.61x and 14.02x, a gain
   of 2.50x, so it wins. (bench/mulscale.c measures this.) */

#define MUL_PAR_MIN_LIMBS 60000

static int poly_mul_should_split(uint32 num_concurrent) {

#ifdef HAVE_OMP
	/* inside a parallel region we are being called from the relation
	   product tree, which already offers more independent multiplies
	   than any machine has cores; splitting there only adds work */

	if (omp_in_parallel())
		return 0;

	/* A level of Karatsuba triples the multiplications in flight, so
	   ask for room for all of them before paying for the extra work.
	   Two thirds would be the break-even if threads were cores, but
	   omp_get_max_threads() counts SMT siblings, which buy very little
	   on this kind of arithmetic: the 8-core machine where splitting
	   loses reports 16. */

	return omp_get_max_threads() >= (int)(3 * num_concurrent);
#else
	return 0;
#endif
}

static void mpz_mul_par(mpz_t r, mpz_t a, mpz_t b) {

	size_t na = mpz_size(a);
	size_t nb = mpz_size(b);
	size_t n;
	mpz_t a0, a1, b0, b1, z0, z1, z2, t1, t2;

	if (na < MUL_PAR_MIN_LIMBS || nb < MUL_PAR_MIN_LIMBS) {
		mpz_mul(r, a, b);
		return;
	}

	n = ((na > nb ? na : nb) + 1) / 2;

	/* the largest shift below is 2 * n * GMP_NUMB_BITS bits, and it is
	   passed as mp_bitcnt_t, which GMP defines as unsigned long -- 32
	   bits on an LLP64 build. The expression is computed in size_t, so
	   it would be truncated on the way in and shift by the wrong
	   amount, silently returning a wrong product. */

	if (n > (size_t)((mp_bitcnt_t)-1) / (2 * GMP_NUMB_BITS)) {
		mpz_mul(r, a, b);
		return;
	}

	mpz_init(a0); mpz_init(a1); mpz_init(b0); mpz_init(b1);
	mpz_init(z0); mpz_init(z1); mpz_init(z2);
	mpz_init(t1); mpz_init(t2);

	/* truncating division keeps a == a1 * 2^k + a0 for negative a too,
	   and the square root's coefficients do go negative */

	mpz_tdiv_q_2exp(a1, a, n * GMP_NUMB_BITS);
	mpz_tdiv_r_2exp(a0, a, n * GMP_NUMB_BITS);
	mpz_tdiv_q_2exp(b1, b, n * GMP_NUMB_BITS);
	mpz_tdiv_r_2exp(b0, b, n * GMP_NUMB_BITS);

	mpz_add(t1, a1, a0);
	mpz_add(t2, b1, b0);

	/* two of the three go to the team and the third stays here, so the
	   thread that got this far keeps working instead of blocking. No
	   task writes anything another task or this thread reads. */

#pragma omp task shared(z0, a0, b0)
	mpz_mul(z0, a0, b0);
#pragma omp task shared(z1, t1, t2)
	mpz_mul(z1, t1, t2);
	mpz_mul(z2, a1, b1);
#pragma omp taskwait

	mpz_clear(a0); mpz_clear(a1); mpz_clear(b0); mpz_clear(b1);
	mpz_clear(t1); mpz_clear(t2);

	/* z1 holds (a1+a0)(b1+b0); the middle term is that less the ends */

	mpz_sub(z1, z1, z0);
	mpz_sub(z1, z1, z2);

	mpz_mul_2exp(r, z2, 2 * n * GMP_NUMB_BITS);
	mpz_clear(z2);
	mpz_mul_2exp(z1, z1, n * GMP_NUMB_BITS);
	mpz_add(r, r, z1);
	mpz_clear(z1);
	mpz_add(r, r, z0);
	mpz_clear(z0);
}

static void mpz_addmul_par(mpz_t r, mpz_t a, mpz_t b) {

	mpz_t p;

	if (mpz_size(a) < MUL_PAR_MIN_LIMBS ||
	    mpz_size(b) < MUL_PAR_MIN_LIMBS) {
		mpz_addmul(r, a, b);
		return;
	}
	mpz_init(p);
	mpz_mul_par(p, a, b);
	mpz_add(r, r, p);
	mpz_clear(p);
}

#ifdef HAVE_CUDA
/* Try to multiply p1(x) * p2(x) mod mod(x) on GPU in NTT domain.
   Returns:
     0  on success (result stored in p1),
     1  if skipped (below threshold or GPU busy in OpenMP subtree -> CPU GMP),
    -1  if operands exceed poly NTT VRAM budget (caller may fall back to
        per-pair gpu_mpz_mul or CPU GMP). */
static int gpu_mpz_poly_mul(sqrt_gpu_t *gpu, mpz_poly_t *p1, mpz_poly_t *p2,
			mpz_poly_t *mod, uint32 free_p2) {
	uint32 d = mod->degree;
	uint32 d1 = p1->degree;
	uint32 d2 = p2->degree;
	uint32 dc = d1 + d2;
	uint32 i, j, k;
	size_t max_a = 0, max_b = 0, out_cap;
	const uint32_t *a_ptrs[MAX_POLY_DEGREE + 1];
	const uint32_t *b_ptrs[MAX_POLY_DEGREE + 1];
	uint32_t *a_own[MAX_POLY_DEGREE + 1];
	uint32_t *b_own[MAX_POLY_DEGREE + 1];
	size_t a_len[MAX_POLY_DEGREE + 1];
	size_t b_len[MAX_POLY_DEGREE + 1];
	int a_sign[MAX_POLY_DEGREE + 1];
	int b_sign[MAX_POLY_DEGREE + 1];
	uint32_t *c_bufs[2 * MAX_POLY_DEGREE + 1];
	uint32_t *c_own[2 * MAX_POLY_DEGREE + 1];
	size_t c_len[2 * MAX_POLY_DEGREE + 1];
	int c_sign[2 * MAX_POLY_DEGREE + 1];
	mpz_t tmp[2 * MAX_POLY_DEGREE + 1];
	int rc;

	if (gpu == NULL || d1 > 8 || d2 > 8)
		return 1;

	for (i = 0; i <= d1; i++) {
		size_t l = mpz_u32_length(p1->coeff[i]);
		if (l > max_a) max_a = l;
	}
	for (j = 0; j <= d2; j++) {
		size_t l = mpz_u32_length(p2->coeff[j]);
		if (l > max_b) max_b = l;
	}
	if (max_a < GPU_POLY_MIN_U32 || max_b < GPU_POLY_MIN_U32)
		return 1;

#ifdef HAVE_OMP
	/* Inside the OpenMP relation product tree, medium-sized subtrees
	   (1M..8M bits) opportunistically grab the GPU only if idle so CPU
	   cores never stall behind the mutex; large top-level nodes (>= 8M
	   bits) and serial Newton steps always block for the GPU. */
	if (omp_in_parallel() &&
	    (max_a < GPU_POLY_PAR_FORCE_U32 || max_b < GPU_POLY_PAR_FORCE_U32)) {
		if (!omp_test_lock(&gpu->lock))
			return 1;
	}
	else {
		omp_set_lock(&gpu->lock);
	}
#endif

	memset(a_own, 0, sizeof(a_own));
	memset(b_own, 0, sizeof(b_own));
	memset(c_bufs, 0, sizeof(c_bufs));
	memset(c_own, 0, sizeof(c_own));

	for (i = 0; i <= d1; i++) {
		a_sign[i] = mpz_sgn(p1->coeff[i]);
		a_ptrs[i] = mpz_borrow_u32(p1->coeff[i], &a_len[i], &a_own[i]);
	}
	for (j = 0; j <= d2; j++) {
		b_sign[j] = mpz_sgn(p2->coeff[j]);
		b_ptrs[j] = mpz_borrow_u32(p2->coeff[j], &b_len[j], &b_own[j]);
	}

	out_cap = max_a + max_b + 2;
	for (k = 0; k <= dc; k++) {
		mpz_init(tmp[k]);
		c_bufs[k] = mpz_alloc_u32_out(tmp[k], out_cap, &c_own[k]);
		if (c_bufs[k] == NULL) {
#ifdef HAVE_OMP
			omp_unset_lock(&gpu->lock);
#endif
			for (j = 0; j <= k; j++) {
				free(c_own[j]);
				mpz_clear(tmp[j]);
			}
			for (j = 0; j <= d1; j++) free(a_own[j]);
			for (j = 0; j <= d2; j++) free(b_own[j]);
			return 1;
		}
	}

	rc = gpu->fn_poly_mul_u32(gpu->ctx,
			a_ptrs, a_len, a_sign, (int)d1,
			b_ptrs, b_len, b_sign, (int)d2,
			c_bufs, c_len, c_sign, out_cap);
	if (rc == 0)
		gpu->poly_calls++;
#ifdef HAVE_OMP
	omp_unset_lock(&gpu->lock);
#endif

	for (i = 0; i <= d1; i++) free(a_own[i]);
	for (j = 0; j <= d2; j++) free(b_own[j]);

	if (rc != 0) {
		for (k = 0; k <= dc; k++) {
			if (c_own[k] == NULL)
				mpz_limbs_finish(tmp[k], 0);
			free(c_own[k]);
			mpz_clear(tmp[k]);
		}
		return -1;
	}

	if (free_p2) {
		for (j = 0; j <= d2; j++)
			mpz_realloc2(p2->coeff[j], 1);
	}

	/* Finalize zero-copy NTT results and reduce mod monic mod(x)
	   (whose coefficients are small ~100-bit integers). */
	for (k = 0; k <= dc; k++)
		mpz_finish_u32_out(tmp[k], c_bufs[k], c_own[k], c_len[k], c_sign[k]);

	for (k = dc; k > d; k--) {
		if (mpz_sgn(tmp[k]) == 0)
			continue;
#ifdef HAVE_OMP
#pragma omp parallel for if(!omp_in_parallel())
#endif
		for (j = 0; j <= d; j++) {
			mpz_submul(tmp[k - d - 1 + j], mod->coeff[j], tmp[k]);
		}
		mpz_realloc2(tmp[k], 1);
	}

	{
		uint32 res_deg = MIN(dc, d);
		for (k = 0; k <= res_deg; k++) {
			mpz_swap(p1->coeff[k], tmp[k]);
			mpz_clear(tmp[k]);
		}
		for (; k <= dc; k++)
			mpz_clear(tmp[k]);
		for (k = res_deg + 1; k <= d1; k++)
			mpz_set_ui(p1->coeff[k], 0);

		k = res_deg;
		while (k > 0 && mpz_sgn(p1->coeff[k]) == 0) {
			mpz_realloc2(p1->coeff[k], 1);
			k--;
		}
		p1->degree = k;
	}
	return 0;
}
#endif

/*-------------------------------------------------------------------*/
static void mpz_poly_mul(mpz_poly_t *p1, mpz_poly_t *p2,
			mpz_poly_t *mod, uint32 free_p2,
			uint32 allow_split, sqrt_gpu_t *gpu) {

	/* multiply p1(x) by p2(x) modulo mod(x) (assumed monic)
	   If free_p2 is nonzero the coefficients of p2(x) are 
	   freed after being used */

	uint32 i, j;
	uint32 d = mod->degree;
	uint32 d1 = p1->degree;
	uint32 d2 = p2->degree;
	uint32 prod_degree;
	mpz_t tmp[MAX_POLY_DEGREE + 1];
	int split;
#ifdef HAVE_CUDA
	int use_gpu_pairs = 0;
	if (gpu != NULL) {
		int gpu_rc = gpu_mpz_poly_mul(gpu, p1, p2, mod, free_p2);
		if (gpu_rc == 0)
			return;
		/* If NTT poly mul exceeded VRAM (e.g. N=2^27 on tight VRAM),
		   fall back to per-pair gpu_mpz_mul (4x lower VRAM footprint). */
		if (gpu_rc < 0)
			use_gpu_pairs = 1;
	}
#else
	(void)gpu;
#endif

	split = allow_split && poly_mul_should_split(d1 + 1);

	/* initialize */

	for (i = 0; i < MAX_POLY_DEGREE + 1; i++)
		mpz_init_set_ui(tmp[i], (unsigned long)0);

	/* multiply p1 by the leading coefficient of p2 */

#ifdef HAVE_CUDA
	if (use_gpu_pairs) {
		for (i = 0; i <= d1; i++)
			gpu_mpz_mul(gpu, tmp[i], p1->coeff[i], p2->coeff[d2]);
	}
	else
#endif
	{
#pragma omp parallel for
		for (i = 0; i <= d1; i++) {
			if (split)
				mpz_mul_par(tmp[i], p1->coeff[i], p2->coeff[d2]);
			else
				mpz_mul(tmp[i], p1->coeff[i], p2->coeff[d2]);
		}
	}
	prod_degree = d1;
	if (free_p2) {
		mpz_realloc2(p2->coeff[d2], 1);
	}

	/* for each of the other coefficients in p2 */

	for (i = d2 - 1; (int32)i >= 0; i--) {

		/* shift the accumulator up by one, bubbling
		   the highest-order coefficient to the lowest */

		for (j = prod_degree; (int32)j >= 0; j--)
			mpz_swap(tmp[j+1], tmp[j]);

		/* add in the product of p1(x) and coefficient
		   i of p2 */

		/* Coefficient 0 is assigned rather than accumulated -- the
		   shift above bubbles a stale value into tmp[0] -- but it is
		   the same size of multiplication as the rest, and leaving it
		   outside the loop left one full-width multiply running on
		   its own while every other core waited. Each of these writes
		   its own tmp[j], so folding it in is just a wider loop. */

#ifdef HAVE_CUDA
		if (use_gpu_pairs) {
			mpz_t prod_ij;
			mpz_init(prod_ij);
			gpu_mpz_mul(gpu, tmp[0], p1->coeff[0], p2->coeff[i]);
			for (j = 1; j <= d1; j++) {
				gpu_mpz_mul(gpu, prod_ij, p1->coeff[j], p2->coeff[i]);
				mpz_add(tmp[j], tmp[j], prod_ij);
			}
			mpz_clear(prod_ij);
		}
		else
#endif
		{
#pragma omp parallel for
			for (j = 0; j <= d1; j++) {
				if (j == 0) {
					if (split)
						mpz_mul_par(tmp[0], p1->coeff[0],
								p2->coeff[i]);
					else
						mpz_mul(tmp[0], p1->coeff[0],
								p2->coeff[i]);
				}
				else {
					if (split)
						mpz_addmul_par(tmp[j], p1->coeff[j],
								p2->coeff[i]);
					else
						mpz_addmul(tmp[j], p1->coeff[j],
								p2->coeff[i]);
				}
			}
		}
		if (free_p2) {
			mpz_realloc2(p2->coeff[i], 1);
		}

		/* recalculate the degree of the result */

		prod_degree = d + 1;
		while (prod_degree && mpz_sgn(tmp[prod_degree]) == 0)
			prod_degree--;

		/* if it exceeds the degree of mod(x), subtract
		   mod(x) * (leading accumulator coefficient) */

		if (prod_degree <= d)
			continue;

#pragma omp parallel for
		for (j = 0; j <= d; j++) {
			mpz_submul(tmp[j], mod->coeff[j], tmp[prod_degree]);
		}
		prod_degree--;
	}

	/* move the result in the accumulator over to p1 */

	for (i = 0; i <= prod_degree; i++) {
		mpz_swap(p1->coeff[i], tmp[i]);
		mpz_clear(tmp[i]);
	}
	for (; i < MAX_POLY_DEGREE + 1; i++)
		mpz_clear(tmp[i]);

	/* recalculate the degree */

	i = prod_degree;
	while (i > 0 && mpz_sgn(p1->coeff[i]) == 0) {
		mpz_realloc2(p1->coeff[i], 1);
		i--;
	}
	p1->degree = i;
}

/*-------------------------------------------------------------------*/
static uint32 verify_product(mpz_poly_t *gmp_prod, abpair_t *abpairs, 
			uint32 num_relations, uint32 q, mpz_t c, 
			mpz_poly_t *alg_poly) {

	/* a sanity check on the computed value of S(x): for
	   a small prime q for which alg_poly is irreducible,
	   verify that gmp_prod mod q equals the product
	   mod q of the relations in abpairs[]. The latter can
	   be computed very quickly */

	uint32 i, j;
	uint32 c_mod_q = mpz_fdiv_ui(c, q);
	uint32 d = alg_poly->degree;
	uint32 ref_prod[MAX_POLY_DEGREE];
	uint32 prod[MAX_POLY_DEGREE];
	uint32 mod[MAX_POLY_DEGREE];

	/* compute the product mod q directly. First initialize
	   and reduce the coefficients of alg_poly and gmp_prod mod q */

#pragma omp parallel for
	for (i = 0; i <= d; i++) {
		prod[i] = 0;
		ref_prod[i] = mpz_fdiv_ui(gmp_prod->coeff[i],
					(unsigned long)q);
		mod[i] = mpz_fdiv_ui(alg_poly->coeff[i],
					(unsigned long)q);
	}
	prod[0] = 1;

	/* multiply the product by each relation in
	   turn, modulo q */

	for (i = 0; i < num_relations; i++) {
		int64 a = abpairs[i].a;
		uint32 b = q - (uint32)(abpairs[i].b % q);
		uint32 ac;
		uint32 accum[MAX_POLY_DEGREE + 1];

		a = a % (int64)q;
		if (a < 0)
			a += q;
		ac = mp_modmul_1((uint32)a, c_mod_q, q);

		for (j = accum[0] = 0; j <= d; j++) {
			accum[j+1] = mp_modmul_1(prod[j], b, q);
			accum[j] = mp_modadd_1(accum[j],
					mp_modmul_1(ac, prod[j], q), q);
		}

		for (j = 0; j <= d; j++) {
			prod[j] = mp_modsub_1(accum[j],
					mp_modmul_1(accum[d+1], 
						mod[j], q), q);
		}
	}

	/* do the polynomial compare */

	for (i = 0; i <= d; i++) {
		if (ref_prod[i] != prod[i])
			break;
	}
	if (i > d)
		return 1;
	return 0;
}

/*-------------------------------------------------------------------*/
static void relation_to_poly(abpair_t *abpair, mpz_t c,
				mpz_poly_t *poly) {

	/* given a and b in abpair, along with c, compute
	   poly(x) = a*c - b*x */

	mpz_set(poly->coeff[0], c);
	int64_2gmp(abpair->a, poly->coeff[1]);
	mpz_mul(poly->coeff[0], poly->coeff[0], poly->coeff[1]);
	uint64_2gmp(abpair->b, poly->coeff[1]);

	poly->degree = 0;
	if (abpair->b > 0) {
		poly->degree = 1;
		mpz_neg(poly->coeff[1], poly->coeff[1]);
	}
}

/*-------------------------------------------------------------------*/
static void multiply_relations(relation_prod_t *prodinfo, 
			uint32 index1, uint32 index2,
			mpz_poly_t *prod) {

	/* multiply together the relations from index1 
	   to index2, inclusive. We proceed recursively to
	   assure that polynomials with approximately equal-
	   size coefficients get multiplied, and also to
	   avoid wasting huge amounts of memory in the
	   beginning when all the polynomials are small
	   but the memory allocated for them is large */

	uint32 i;
	mpz_poly_t prod1, prod2;

	if (index1 == index2) {
		/* base case of recursion */

		relation_to_poly(prodinfo->rlist + index1,
				 prodinfo->c, prod);
		return;
	}

	mpz_poly_init(&prod1);
	mpz_poly_init(&prod2);
	
	if (index1 == index2 - 1) {
		/* base case of recursion */

		relation_to_poly(prodinfo->rlist + index1,
				 prodinfo->c, &prod1);
		relation_to_poly(prodinfo->rlist + index2,
				 prodinfo->c, &prod2);
	}
	else {
		/* recursively compute the product of the first
		   half and the last half of the relations */

		uint32 mid = (index1 + index2) / 2;
#pragma omp parallel
#pragma omp single
		{
#pragma omp task
		multiply_relations(prodinfo, index1, mid, &prod1);
#pragma omp task
		multiply_relations(prodinfo, mid + 1, index2, &prod2);
#pragma omp taskwait
		}
	}

	/* Multiply them together and save the result. No splitting: the
	   top level of this recursion runs outside any parallel region,
	   so it would qualify, but it is also the point where prod1,
	   prod2 and the accumulator are all live at full size -- the
	   memory peak of the whole square root. One multiply out of a
	   tree of millions is not worth several GB there. */

	mpz_poly_mul(&prod1, &prod2, prodinfo->monic_poly, 1, 0, prodinfo->gpu);

	for (i = 0; i <= prod1.degree; i++)
		mpz_swap(prod->coeff[i], prod1.coeff[i]);
	prod->degree = prod1.degree;
	mpz_poly_free(&prod1);
	mpz_poly_free(&prod2);
}

/*-------------------------------------------------------------------*/
#define ISQRT_NUM_ATTEMPTS 10

static uint32 get_initial_inv_sqrt(msieve_obj *obj, mpz_poly_t *alg_poly,
				mpz_poly_t *prod, mpz_poly_t *isqrt_mod_q, 
				mpz_t q_out) {

	/* find the prime q_out and the initial value of the
	   reciprocal square root of prod(x) mod q_out to use 
	   for the Newton iteration */

	uint32 i;
	uint32 q, start_q;

	alg_poly->degree++;

	/* find a prime q for which mp_alg_poly mod q is
	   irreducible. The starting value to try was passed in */

	start_q = mpz_get_ui(q_out);

	for (i = 0; i < ISQRT_NUM_ATTEMPTS; i++) {
		if (get_prime_for_sqrt(alg_poly, start_q + 1, &q)) {
			if (start_q > 150) {
				logprintf(obj, "warning: no irreducible prime "
					"found, switching to small primes\n");
				start_q = 50;
				/* for octics, even mod 13 works and 
				   is resonably fast */
				if (alg_poly->degree > 6) 
					start_q = 12;
				continue;
			}
		}

		/* find the reciprocal square root mod q, or try
		   another q if this fails */

		if (inv_sqrt_mod_q(isqrt_mod_q, prod, 
				alg_poly, q, &obj->seed1, &obj->seed2)) {
			break;
		}
		start_q = q;
	}

	alg_poly->degree--;

	if (i == ISQRT_NUM_ATTEMPTS) {
		logprintf(obj, "error: cannot recover square root mod q\n");
		return 0;
	}

	logprintf(obj, "initial square root is modulo %u\n", q);
	mpz_set_ui(q_out, (unsigned long)q);
	return 1;
}

/*-------------------------------------------------------------------*/
#define MAX_SQRT_ITER 48

static uint32 get_final_sqrt(msieve_obj *obj, mpz_poly_t *alg_poly,
			mpz_poly_t *prod, mpz_poly_t *isqrt_mod_q, 
			mpz_t q, sqrt_gpu_t *gpu) {

	/* the main q-adic Newton iteration. On input, isqrt_mod_q
	   contains the starting value of the reciprocal square
	   root R[0](x) of the polynomial prod(x). The iteration is

	   R[k](x) = R[k-1](x) * (3 - prod(x)*R[k-1](x)^2) / 2 mod (q^(2^k))

	   and at the end of iteration k, prod(x)*R[k-1](x)^2 mod (q^(2^k))
	   is 1. We keep iterating until q^(2^k) is larger than the
	   size of the coefficients of the square root (i.e. about half
	   the size of the coefficients of prod(x)). Then the square
	   root to use is R[k](x) * prod(x) mod (q^(2^k)), which is
	   written to isqrt_mod_q */

	uint32 i, j, k;
	uint64 prod_bits, prod_max_bits;
	uint32 num_iter;
	mpz_t q_pow[MAX_SQRT_ITER + 1];
	mpz_poly_t prod_mod[MAX_SQRT_ITER + 1];
#ifdef HAVE_CUDA
	gpu_barrett_t bar_list[MAX_SQRT_ITER + 1];
#else
	(void)gpu;
#endif

	/* initialize */

	mpz_poly_bits(prod, &prod_bits, &prod_max_bits);

	/* Precompute q_pow[k] = q^(2^k) once up to q_final >= 2^(prod_max_bits/2 + 4000).
	   Since q_pow[k+1] = q_pow[k]^2 is a multiple of q_pow[k], we can reduce
	   prod(x) top-down: prod_mod[k] = prod_mod[k+1] mod q_pow[k]. Every
	   reduction then has a 2:1 operand-to-modulus ratio (1-step Barrett on
	   GPU, or small-dividend GMP on CPU) instead of repeatedly dividing full-
	   size prod(x) by tiny moduli. Total storage of prod_mod[1..num_iter-1]
	   is <= size(prod mod q_final) = half the initial size of prod(x). */

	mpz_init_set(q_pow[0], q);
	for (num_iter = 0; num_iter < MAX_SQRT_ITER &&
			mpz_sizeinbase(q_pow[num_iter], 2) <
				prod_max_bits / 2 + 4000; num_iter++) {
		mpz_init(q_pow[num_iter + 1]);
#ifdef HAVE_CUDA
		gpu_mpz_mul(gpu, q_pow[num_iter + 1],
				q_pow[num_iter], q_pow[num_iter]);
#else
		mpz_mul(q_pow[num_iter + 1],
				q_pow[num_iter], q_pow[num_iter]);
#endif
	}
	if (num_iter > 0)
		mpz_clear(q_pow[0]);

#ifdef HAVE_CUDA
	memset(bar_list, 0, sizeof(bar_list));
	gpu_barrett_init(&bar_list[num_iter], gpu, q_pow[num_iter]);
	mpz_poly_mod_q(prod, q_pow[num_iter], prod, gpu, &bar_list[num_iter]);
#else
	mpz_poly_mod_q(prod, q_pow[num_iter], prod, NULL, NULL);
#endif

	for (k = num_iter; k > 1; k--) {
		uint32 dst_k = k - 1;
		mpz_poly_t *src = (k == num_iter) ? prod : &prod_mod[k];
		mpz_poly_init(&prod_mod[dst_k]);
#ifdef HAVE_CUDA
		gpu_barrett_init(&bar_list[dst_k], gpu, q_pow[dst_k]);
		mpz_poly_mod_q(src, q_pow[dst_k], &prod_mod[dst_k],
				gpu, &bar_list[dst_k]);
#else
		mpz_poly_mod_q(src, q_pow[dst_k], &prod_mod[dst_k], NULL, NULL);
#endif
	}

	/* do the main iteration */

	for (i = 0; i < num_iter; i++) {

		mpz_poly_t tmp_poly;
		k = i + 1;

		/* start tmp_poly with prod(x) mod q_pow[k] (already computed
		   in the top-down remainder ladder) */

		mpz_poly_init(&tmp_poly);
		if (k < num_iter) {
			for (j = 0; j <= prod_mod[k].degree; j++)
				mpz_swap(tmp_poly.coeff[j], prod_mod[k].coeff[j]);
			tmp_poly.degree = prod_mod[k].degree;
			mpz_poly_free(&prod_mod[k]);
		}
		else {
#pragma omp parallel for
			for (j = 0; j <= prod->degree; j++)
				mpz_set(tmp_poly.coeff[j], prod->coeff[j]);
			tmp_poly.degree = prod->degree;
		}

		/* compute prod(x) * (previous R)^2 */

#ifdef HAVE_CUDA
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1, gpu);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], &tmp_poly, gpu, &bar_list[k]);
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1, gpu);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], &tmp_poly, gpu, &bar_list[k]);
#else
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1, NULL);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], &tmp_poly, NULL, NULL);
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 0, 1, NULL);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], &tmp_poly, NULL, NULL);
#endif

		/* compute ( (3 - that) / 2 ) mod q_pow[k] */

		mpz_sub_ui(tmp_poly.coeff[0], tmp_poly.coeff[0], 
				(unsigned long)3);

#pragma omp parallel for
		for (j = 0; j <= tmp_poly.degree; j++) {

			mpz_t *c = tmp_poly.coeff + j;

			if (mpz_sgn(*c) != 0) {
				mpz_neg(*c, *c);
				if (mpz_tstbit(*c, (unsigned long)0))
					mpz_add(*c, *c, q_pow[k]);
				mpz_tdiv_q_2exp(*c, *c, (unsigned long)1);
			}
		}

		/* finally, compute the new R(x) by multiplying the
		   result above by the old R(x) */

#ifdef HAVE_CUDA
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 1, 1, gpu);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], isqrt_mod_q, gpu, &bar_list[k]);
		if (k < num_iter)
			gpu_barrett_clear(&bar_list[k]);
#else
		mpz_poly_mul(&tmp_poly, isqrt_mod_q, alg_poly, 1, 1, NULL);
		mpz_poly_mod_q(&tmp_poly, q_pow[k], isqrt_mod_q, NULL, NULL);
#endif
		if (k < num_iter)
			mpz_clear(q_pow[k]);
		mpz_poly_free(&tmp_poly);
	}

	/* attempt to compute the square root. 
	   First multiply R(x) by prod(x), deleting prod(x) 
	   since we won't need it beyond this point.

	   No splitting, for the reason multiply_relations() gives: prod(x)
	   is the full relation product, so each split coefficient multiply
	   would copy its halves and sums at that size, d+1 of them at once,
	   on top of the memory peak. The operands are also far from
	   balanced (R(x) is only the size of q), where one Karatsuba level
	   saves little */

	mpz_swap(q, q_pow[num_iter]);
	mpz_clear(q_pow[num_iter]);

	{
#ifdef HAVE_CUDA
		mpz_poly_mul(isqrt_mod_q, prod, alg_poly, 1, 0, gpu);
		mpz_poly_mod_q(isqrt_mod_q, q, isqrt_mod_q, gpu, &bar_list[num_iter]);
		gpu_barrett_clear(&bar_list[num_iter]);
#else
		mpz_poly_mul(isqrt_mod_q, prod, alg_poly, 1, 0, NULL);
		mpz_poly_mod_q(isqrt_mod_q, q, isqrt_mod_q, NULL, NULL);
#endif
	}

	/* this is a little tricky. Up until now we've
	   been working modulo big numbers, but the coef-
	   ficients of the square root are just integers,
	   and may be negative. Negative numbers mod q
	   have a numerical value near that of +q, but we
	   want the square root to have a negative coef-
	   ficient in that case. Hence, if the top
	   few words of any coefficent of the square root
	   match the top few words of q, we assume this
	   coefficient is negative and subtract q from it.

	   Theoretically we could be wrong, and the 
	   coefficient really is supposed to be a big 
	   positive number near q in size. However, if
	   q is thousands of bits larger than the size we
	   expect for the square root coefficients, this
	   is so unlikely that it's not worth worrying about */

#pragma omp parallel for
	for (i = 0; i <= isqrt_mod_q->degree; i++) {
		mpz_t *c = isqrt_mod_q->coeff + i;
		size_t limbs = mpz_size(*c);

		if (limbs == mpz_size(q) &&
		    mpz_getlimbn(*c, (mp_size_t)(limbs-1)) ==
			mpz_getlimbn(q, (mp_size_t)(limbs-1)) &&
		    mpz_getlimbn(*c, (mp_size_t)(limbs-2)) ==
			mpz_getlimbn(q, (mp_size_t)(limbs-2)) &&
		    mpz_getlimbn(*c, (mp_size_t)(limbs-3)) ==
			mpz_getlimbn(q, (mp_size_t)(limbs-3))) { 
			mpz_sub(*c, *c, q);
		}
	}

	/* another heuristic: we will assume the Newton
	   iteration has converged if, after applying the
	   correction above for negative square root
	   coefficients, the total number of bits in the 
	   coefficients of the resulting polynomial is
	   much smaller than we would expect from random
	   polynomials modulo q */

	mpz_poly_bits(isqrt_mod_q, &prod_bits, &prod_max_bits);
	if (prod_bits >= (isqrt_mod_q->degree + 1) * 
				mpz_sizeinbase(q, 2) - 100) {
		logprintf(obj, "Newton iteration failed to converge\n");
		return 0;
	}
	return 1;
}

/*-------------------------------------------------------------------*/
static void convert_to_integer(mpz_poly_t *alg_sqrt, mpz_t n,
				mpz_t c, mpz_t m1, 
				mpz_t m0, mpz_t res) {

	/* given the completed square root, apply the homomorphism
	   to convert the polynomial to an integer. We do this
	   by evaluating alg_sqrt at -c*m0/m1, with all calculations
	   performed mod n */

	uint32 i;
	mpz_t m1_pow;
	mpz_t m0c;

	mpz_init_set(m1_pow, m1);
	mpz_poly_mod_q(alg_sqrt, n, alg_sqrt, NULL, NULL);

	mpz_init_set_ui(m0c, 0);
	mpz_submul(m0c, m0, c);
	mpz_mod(m0c, m0c, n);

	i = alg_sqrt->degree;
	mpz_set(res, alg_sqrt->coeff[i]);
	while (--i) {
		mpz_mul(res, res, m0c);
		mpz_addmul(res, m1_pow, alg_sqrt->coeff[i]);
		mpz_mul(m1_pow, m1_pow, m1);
	}
	mpz_mul(res, res, m0c);
	mpz_addmul(res, m1_pow, alg_sqrt->coeff[i]);
	mpz_mod(res, res, n);

	mpz_clear(m1_pow);
	mpz_clear(m0c);
}

/*-------------------------------------------------------------------*/
void *alg_sqrt_gpu_init(msieve_obj *obj) {
#ifdef HAVE_CUDA
	return (void *)sqrt_gpu_init(obj);
#else
	(void)obj;
	return NULL;
#endif
}

void alg_sqrt_gpu_free(msieve_obj *obj, void *gpu_ctx) {
#ifdef HAVE_CUDA
	sqrt_gpu_free(obj, (sqrt_gpu_t *)gpu_ctx);
#else
	(void)obj;
	(void)gpu_ctx;
#endif
}

/*-------------------------------------------------------------------*/
void alg_square_root_ctx(msieve_obj *obj, mpz_poly_t *alg_poly, 
			mpz_t n, mpz_t c, mpz_t m1, 
			mpz_t m0, abpair_t *rlist, 
			uint32 num_relations, uint32 check_q,
			mpz_t sqrt_a, void *gpu_ctx) {
	
	/* external interface for computing the algebraic
	   square root with an optional caller-owned GPU NTT context */

	uint32 i;
	mpz_poly_t d_alg_poly;
	mpz_poly_t prod;
	mpz_poly_t alg_sqrt;
	relation_prod_t prodinfo;
	double log2_prodsize;
	mpz_t q;
	sqrt_gpu_t *gpu = (sqrt_gpu_t *)gpu_ctx;

	/* initialize */

	mpz_init(q);
	mpz_poly_init(&d_alg_poly);
	mpz_poly_init(&prod);
	mpz_poly_init(&alg_sqrt);

	if (mpz_cmp_ui(alg_poly->coeff[alg_poly->degree], 1) != 0) {
		printf("error: sqrt requires input poly to be monic\n");
		exit(-1);
	}
	alg_poly->degree--;

	/* multiply all the relations together */

	prodinfo.monic_poly = alg_poly;
	prodinfo.rlist = rlist;
	prodinfo.gpu = gpu;
	mpz_init_set(prodinfo.c, c);

	logprintf(obj, "multiplying %u relations\n", num_relations);
	multiply_relations(&prodinfo, 0, num_relations - 1, &prod);
	logprintf(obj, "multiply complete, coefficients have about "
			"%3.2lf million bits\n",
			(double)mpz_sizeinbase(prod.coeff[0], 2) / 1e6);

	/* perform a sanity check on the result */

	i = verify_product(&prod, rlist, num_relations, 
				check_q, c, alg_poly);
	free(rlist);
	mpz_clear(prodinfo.c);
	if (i == 0) {
		logprintf(obj, "error: relation product is incorrect\n");
		goto finished;
	}

	/* multiply by the square of the derivative of alg_poly;
	   this will guarantee that the square root of prod actually 
	   is an element of the number field defined by alg_poly.
	   If we didn't do this, we run the risk of the main Newton
	   iteration not converging */

	mpz_poly_monic_derivative(alg_poly, &d_alg_poly);
	mpz_poly_mul(&d_alg_poly, &d_alg_poly, alg_poly, 0, 0, NULL);
	mpz_poly_mul(&prod, &d_alg_poly, alg_poly, 1, 0, NULL);

	/* pick the initial small prime to start the Newton iteration.
	   To save both time and memory, choose an initial prime 
	   such that squaring it a large number of times will produce
	   a value just a little larger than we need to calculate
	   the square root.
	
	   Note that contrary to what some authors write, pretty much
	   any starting prime is okay. The Newton iteration has a division
	   by 2, so that 2 must be invertible mod the prime (this is
	   guaranteed for odd primes). Also, the Newton iteration will
	   fail if both square roots have the same value mod the prime;
	   however, even a 16-bit prime makes this very unlikely */

	i = mpz_size(prod.coeff[0]);
	log2_prodsize = (double)GMP_LIMB_BITS * (i - 2) +
			log(mpz_getlimbn(prod.coeff[0], (mp_size_t)(i-1)) *
				pow(2.0, (double)GMP_LIMB_BITS) +
			    mpz_getlimbn(prod.coeff[0], (mp_size_t)(i-2))) / 
			M_LN2 + 10000;

	while (log2_prodsize > 31.5)
		log2_prodsize *= 0.5;

	mpz_set_d(q, (uint32)pow(2.0, log2_prodsize) + 1);

	/* get the initial inverse square root */

	if (!get_initial_inv_sqrt(obj, alg_poly, 
				&prod, &alg_sqrt, q)) {
		goto finished;
	}

	/* compute the actual square root */

	if (get_final_sqrt(obj, alg_poly, &prod, &alg_sqrt, q, gpu))
		convert_to_integer(&alg_sqrt, n, c, m1, m0, sqrt_a);

finished:
#ifdef HAVE_CUDA
	if (gpu != NULL && gpu->ctx != NULL &&
	    gpu->fn_stream_calls != NULL && !gpu->stream_logged) {
		uint32 sc = gpu->fn_stream_calls(gpu->ctx);
		if (sc > 0) {
			logprintf(obj, "note: GPU algebraic square root used "
					"low-VRAM host-streaming NTT tier (%u calls)\n",
					sc);
			gpu->stream_logged = 1;
		}
	}
#endif
	mpz_poly_free(&prod);
	mpz_poly_free(&alg_sqrt);
	mpz_poly_free(&d_alg_poly);
	mpz_clear(q);
	alg_poly->degree++;
}

void alg_square_root(msieve_obj *obj, mpz_poly_t *alg_poly, 
			mpz_t n, mpz_t c, mpz_t m1, 
			mpz_t m0, abpair_t *rlist, 
			uint32 num_relations, uint32 check_q,
			mpz_t sqrt_a) {
	void *gpu_ctx = alg_sqrt_gpu_init(obj);
	alg_square_root_ctx(obj, alg_poly, n, c, m1, m0, rlist,
			num_relations, check_q, sqrt_a, gpu_ctx);
	alg_sqrt_gpu_free(obj, gpu_ctx);
}
