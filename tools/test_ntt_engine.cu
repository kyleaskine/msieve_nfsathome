/* Standalone correctness & benchmark suite for cub/ntt_engine.cu
   Verifies bit-exact parity against GMP mpz_mul and signed polynomial
   multiplication across sizes from 1 limb up to 32M+ uint32 limbs (~2B bits).

   Build:
     nvcc -O3 -arch=sm_120 -Icub tools/test_ntt_engine.cu cub/ntt_engine.cu \
          -lgmp -o /tmp/test_ntt_engine
   Run:
     /tmp/test_ntt_engine                   # unit tests (mul + poly + streaming)
     compute-sanitizer --tool memcheck /tmp/test_ntt_engine
     /tmp/test_ntt_engine --huge --bench    # + 1.92B-bit parity & GMP benchmark */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <gmp.h>
#include "ntt_engine.h"

static double now_sec(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint32_t rng_u32(void) {
	uint64_t x = rng_state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	rng_state = x;
	return (uint32_t)(x >> 16);
}

static void mpz_from_u32(mpz_t z, const uint32_t *w, size_t n, int sign) {
	if (n == 0 || sign == 0) {
		mpz_set_ui(z, 0);
		return;
	}
	mpz_import(z, n, -1, sizeof(uint32_t), 0, 0, w);
	if (sign < 0)
		mpz_neg(z, z);
}

static int compare_u32_mpz(const uint32_t *w, size_t n, int sign,
			const mpz_t ref, const char *label) {
	mpz_t got;
	mpz_init(got);
	mpz_from_u32(got, w, n, sign);
	int ok = (mpz_cmp(got, ref) == 0);
	if (!ok) {
		fprintf(stderr, "FAIL [%s]: bitlen got=%zu ref=%zu, sign got=%d ref=%d\n",
				label, mpz_sizeinbase(got, 2),
				mpz_sizeinbase(ref, 2),
				mpz_sgn(got), mpz_sgn(ref));
		if (n < 64) {
			gmp_fprintf(stderr, "  got=%Zx\n  ref=%Zx\n", got, ref);
		}
	}
	mpz_clear(got);
	return ok;
}

static int test_mul_case(ntt_ctx_t *ctx, const uint32_t *a, size_t na,
			const uint32_t *b, size_t nb, const char *label) {
	size_t cap = na + nb + 1;
	uint32_t *out = (uint32_t *)calloc(cap, sizeof(uint32_t));
	size_t nout = 0;
	int rc = ntt_engine_mul_u32(ctx, a, na, b, nb, out, &nout);
	if (rc != 0) {
		fprintf(stderr, "FAIL [%s]: ntt_engine_mul_u32 returned %d\n", label, rc);
		free(out);
		return 0;
	}
	mpz_t ma, mb, ref;
	mpz_init(ma); mpz_init(mb); mpz_init(ref);
	mpz_from_u32(ma, a, na, 1);
	mpz_from_u32(mb, b, nb, 1);
	mpz_mul(ref, ma, mb);
	int ok = compare_u32_mpz(out, nout, nout > 0 ? 1 : 0, ref, label);
	mpz_clear(ma); mpz_clear(mb); mpz_clear(ref);
	free(out);
	return ok;
}

static int test_poly_case(ntt_ctx_t *ctx, int da, int db,
			size_t max_limbs, int mode, const char *label) {
	uint32_t *a_limbs[9] = {NULL};
	uint32_t *b_limbs[9] = {NULL};
	uint32_t *c_limbs[17] = {NULL};
	size_t a_len[9] = {0}, b_len[9] = {0}, c_len[17] = {0};
	int a_sign[9] = {0}, b_sign[9] = {0}, c_sign[17] = {0};
	size_t out_cap = 2 * max_limbs + 4;

	for (int i = 0; i <= da; i++) {
		a_len[i] = max_limbs;
		a_limbs[i] = (uint32_t *)malloc(max_limbs * sizeof(uint32_t));
		a_sign[i] = (i & 1) ? -1 : 1;
		for (size_t k = 0; k < max_limbs; k++) {
			if (mode == 1)
				a_limbs[i][k] = 0xffffffffu;
			else if (mode == 2)
				a_limbs[i][k] = (k == 0) ? 1u : 0u;
			else
				a_limbs[i][k] = rng_u32();
		}
		if (mode == 2 && i == 1) a_sign[i] = 0;
	}
	for (int j = 0; j <= db; j++) {
		b_len[j] = max_limbs;
		b_limbs[j] = (uint32_t *)malloc(max_limbs * sizeof(uint32_t));
		b_sign[j] = (j % 3 == 0) ? -1 : 1;
		for (size_t k = 0; k < max_limbs; k++) {
			if (mode == 1)
				b_limbs[j][k] = 0xffffffffu;
			else if (mode == 2)
				b_limbs[j][k] = (k == 0) ? 1u : 0u;
			else
				b_limbs[j][k] = rng_u32();
		}
	}
	/* mode 3: exact cancellation test (A = +X, -X; B = +X, +X -> coeff 1 == 0,
	   coeff 2 == -X^2) */
	if (mode == 3 && da >= 1 && db >= 1) {
		memcpy(a_limbs[1], a_limbs[0], max_limbs * sizeof(uint32_t));
		memcpy(b_limbs[0], a_limbs[0], max_limbs * sizeof(uint32_t));
		memcpy(b_limbs[1], a_limbs[0], max_limbs * sizeof(uint32_t));
		a_sign[0] = 1; a_sign[1] = -1;
		b_sign[0] = 1; b_sign[1] = 1;
	}

	int dc = da + db;
	for (int k = 0; k <= dc; k++)
		c_limbs[k] = (uint32_t *)calloc(out_cap, sizeof(uint32_t));

	int rc = ntt_engine_poly_mul_u32(ctx,
			(const uint32_t *const *)a_limbs, a_len, a_sign, da,
			(const uint32_t *const *)b_limbs, b_len, b_sign, db,
			c_limbs, c_len, c_sign, out_cap);
	int ok = (rc == 0);
	if (!ok) {
		fprintf(stderr, "FAIL [%s]: ntt_engine_poly_mul_u32 returned %d\n", label, rc);
	}
	else {
		mpz_t ma[9], mb[9], ref[17], prod;
		mpz_init(prod);
		for (int i = 0; i <= da; i++) {
			mpz_init(ma[i]);
			mpz_from_u32(ma[i], a_limbs[i], a_len[i], a_sign[i]);
		}
		for (int j = 0; j <= db; j++) {
			mpz_init(mb[j]);
			mpz_from_u32(mb[j], b_limbs[j], b_len[j], b_sign[j]);
		}
		for (int k = 0; k <= dc; k++)
			mpz_init_set_ui(ref[k], 0);

		for (int i = 0; i <= da; i++) {
			for (int j = 0; j <= db; j++) {
				mpz_mul(prod, ma[i], mb[j]);
				mpz_add(ref[i + j], ref[i + j], prod);
			}
		}

		for (int k = 0; k <= dc; k++) {
			char sub[128];
			snprintf(sub, sizeof(sub), "%s coeff %d", label, k);
			if (!compare_u32_mpz(c_limbs[k], c_len[k], c_sign[k], ref[k], sub)) {
				ok = 0;
				break;
			}
		}

		mpz_clear(prod);
		for (int i = 0; i <= da; i++) mpz_clear(ma[i]);
		for (int j = 0; j <= db; j++) mpz_clear(mb[j]);
		for (int k = 0; k <= dc; k++) mpz_clear(ref[k]);
	}

	for (int i = 0; i <= da; i++) free(a_limbs[i]);
	for (int j = 0; j <= db; j++) free(b_limbs[j]);
	for (int k = 0; k <= dc; k++) free(c_limbs[k]);
	return ok;
}

int main(int argc, char **argv) {
	int do_bench = 0;
	int do_huge = 0;
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
		if (strcmp(argv[i], "--huge") == 0) do_huge = 1;
	}

	ntt_ctx_t *ctx = ntt_engine_create(0, 0);
	if (!ctx) {
		fprintf(stderr, "Failed to create NTT CUDA context\n");
		return 1;
	}
	printf("NTT context created: max_mul_limbs = %zu (%.2fB bits)\n",
			ntt_engine_max_mul_limbs(ctx),
			(double)ntt_engine_max_mul_limbs(ctx) * 32.0 / 1e9);

	/* 1. Single big-int multiply tests across all stage boundaries */
	const size_t sizes[] = {
		1, 2, 3, 7, 16, 63, 255, 512, 513, 1024, 1025,
		2048, 4096, 8193, 32768, 131072, 262145, 1048576
	};
	for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
		size_t n = sizes[si];
		uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
		uint32_t *b = (uint32_t *)malloc(n * sizeof(uint32_t));
		char label[64];

		/* Random */
		for (size_t k = 0; k < n; k++) {
			a[k] = rng_u32();
			b[k] = rng_u32();
		}
		snprintf(label, sizeof(label), "rand mul %zu", n);
		if (!test_mul_case(ctx, a, n, b, n, label)) return 1;

		/* Squaring */
		snprintf(label, sizeof(label), "rand sqr %zu", n);
		if (!test_mul_case(ctx, a, n, a, n, label)) return 1;

		/* All-0xffffffff carry-chain torture */
		memset(a, 0xff, n * sizeof(uint32_t));
		memset(b, 0xff, n * sizeof(uint32_t));
		snprintf(label, sizeof(label), "all-ff mul %zu", n);
		if (!test_mul_case(ctx, a, n, b, n, label)) return 1;

		free(a);
		free(b);
	}
	/* Unbalanced, exact power-of-2 convolution boundaries (conv_need == N),
	   and edge cases */
	{
		uint32_t z[4] = {0, 0, 0, 0};
		uint32_t one[1] = {1};
		uint32_t big[5000];
		for (int k = 0; k < 5000; k++) big[k] = rng_u32();
		if (!test_mul_case(ctx, z, 4, big, 5000, "zero * big")) return 1;
		if (!test_mul_case(ctx, one, 1, big, 5000, "one * big")) return 1;
		if (!test_mul_case(ctx, big, 5000, big, 17, "unbalanced 5000x17")) return 1;
		/* conv_need = 1024 + 1025 - 1 = 2048 == 2^11 (out_need = 2049 > N) */
		if (!test_mul_case(ctx, big, 1024, big + 10, 1025, "pow2 boundary 1024x1025")) return 1;
		if (!test_mul_case(ctx, big, 1025, big + 10, 1024, "pow2 boundary 1025x1024")) return 1;
		/* All-ff on exact power-of-2 convolution boundary (forces max carry into out_need-1) */
		uint32_t ff[1025];
		memset(ff, 0xff, sizeof(ff));
		if (!test_mul_case(ctx, ff, 1024, ff, 1025, "pow2 all-ff 1024x1025")) return 1;
		if (!test_mul_case(ctx, ff, 512, ff, 513, "pow2 all-ff 512x513")) return 1;
	}
	printf("PASS: all single big-int multiply & squaring tests (up to 1M limbs)\n");

	/* 2. Signed polynomial multiply tests (including exact power-of-2
	   boundaries where conv_need = max_a + max_b - 1 == N and out_need = N + 2) */
	const size_t psizes[] = { 1, 2, 17, 512, 513, 1024, 2050, 16384, 131072 };
	for (size_t si = 0; si < sizeof(psizes) / sizeof(psizes[0]); si++) {
		size_t n = psizes[si];
		char label[64];
		snprintf(label, sizeof(label), "poly deg4x4 rand %zu", n);
		if (!test_poly_case(ctx, 4, 4, n, 0, label)) return 1;
		snprintf(label, sizeof(label), "poly deg4x4 all-ff %zu", n);
		if (!test_poly_case(ctx, 4, 4, n, 1, label)) return 1;
		snprintf(label, sizeof(label), "poly deg5x5 cancel %zu", n);
		if (!test_poly_case(ctx, 5, 5, n, 3, label)) return 1;
		if (n <= 2050) {
			snprintf(label, sizeof(label), "poly deg0x4 %zu", n);
			if (!test_poly_case(ctx, 0, 4, n, 0, label)) return 1;
			snprintf(label, sizeof(label), "poly deg4x4 sparse %zu", n);
			if (!test_poly_case(ctx, 4, 4, n, 2, label)) return 1;
		}
	}
	/* 2b. Exercise low-VRAM streaming tier (all_vram=0) explicitly by capping
	   VRAM budget so 38*N doesn't fit but 15*N does. */
	{
		size_t n = 16384; /* N = 32768 -> 15*N*4 = 1.97 MB, 38*N*4 = 4.98 MB */
		ntt_ctx_t *tight = ntt_engine_create(0, 3u * 1024u * 1024u);
		if (!tight) {
			fprintf(stderr, "Failed to create tight-VRAM NTT context\n");
			return 1;
		}
		if (!test_poly_case(tight, 4, 4, n, 0, "poly tight-VRAM stream rand")) return 1;
		if (!test_poly_case(tight, 4, 4, n, 1, "poly tight-VRAM stream all-ff")) return 1;
		if (ntt_engine_stream_calls(tight) < 2) {
			fprintf(stderr, "FAIL: tight-VRAM test did not hit streaming tier\n");
			return 1;
		}
		ntt_engine_destroy(tight);
	}
	printf("PASS: all signed polynomial multiply tests (deg 0..5, up to 131k limbs, incl. streaming tier)\n");

	/* 3. Huge C185/C189-scale test (optional --huge, 30M limbs = 960M x 960M = 1.92B bits!) */
	if (do_huge) {
		size_t n = 30000000; /* 960M bits -> 1.92B bit product, N = 2^26 */
		uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
		uint32_t *b = (uint32_t *)malloc(n * sizeof(uint32_t));
		for (size_t k = 0; k < n; k++) {
			a[k] = rng_u32();
			b[k] = rng_u32();
		}
		printf("Testing 960M x 960M -> 1.92B bit multiply vs GMP...\n");
		fflush(stdout);
		if (!test_mul_case(ctx, a, n, b, n, "huge 960Mx960M")) return 1;
		printf("PASS: 1.92B-bit GPU multiply matches GMP bit-for-bit!\n");
		free(a);
		free(b);
	}

	/* 4. Speed benchmark: GPU NTT vs CPU GMP */
	if (do_bench) {
		const size_t bsizes[] = { 1000000, 4000000, 15000000, 30000000 };
		printf("\n=== Single big-int multiply benchmark (GPU NTT vs 1T GMP) ===\n");
		for (size_t bi = 0; bi < sizeof(bsizes) / sizeof(bsizes[0]); bi++) {
			size_t n = bsizes[bi];
			uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
			uint32_t *b = (uint32_t *)malloc(n * sizeof(uint32_t));
			uint32_t *out = (uint32_t *)malloc((2 * n + 2) * sizeof(uint32_t));
			size_t nout = 0;
			for (size_t k = 0; k < n; k++) { a[k] = rng_u32(); b[k] = rng_u32(); }

			/* warmup */
			ntt_engine_mul_u32(ctx, a, n, b, n, out, &nout);
			double t0 = now_sec();
			ntt_engine_mul_u32(ctx, a, n, b, n, out, &nout);
			double t_gpu = now_sec() - t0;

			mpz_t ma, mb, mr;
			mpz_init(ma); mpz_init(mb); mpz_init(mr);
			mpz_from_u32(ma, a, n, 1);
			mpz_from_u32(mb, b, n, 1);
			t0 = now_sec();
			mpz_mul(mr, ma, mb);
			double t_cpu = now_sec() - t0;

			printf("  %4.0fM x %4.0fM bits: GPU = %7.1f ms, CPU GMP(1T) = %7.1f ms (%.1fx)\n",
					(double)n * 32.0 / 1e6, (double)n * 32.0 / 1e6,
					t_gpu * 1e3, t_cpu * 1e3, t_cpu / t_gpu);
			mpz_clear(ma); mpz_clear(mb); mpz_clear(mr);
			free(a); free(b); free(out);
		}
	}

	ntt_engine_destroy(ctx);
	printf("ALL NTT ENGINE TESTS PASSED!\n");
	return 0;
}
