/* Tuned -nc2 settings from tools/tune_la.sh (la_defaults.txt).

   The file holds, for each VBITS it tuned, rules on the fit ratio: MB
   needed over MB for sparse matrix blocks in msieve's "GPU memory:" line
   for the unpacked single-copy matrix. Each rule maps a range of fit
   ratios to a set of flags. This part only reads the file and picks a
   rule; lanczos_matmul_gpu.c computes the fit ratio and applies the
   flags not given on the command line. Plain C, so that
   tools/test_tune_la.py can check it against tools/tune_report.py
   without a GPU. */

#ifndef LA_DEFAULTS_H
#define LA_DEFAULTS_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>

#define LA_SINGLE_COPY 1u
#define LA_COL24 2u
#define LA_HOST_CHECK 8u
#define LA_ROWBITS 16u
#define LA_COLBITS 32u
#define LA_ALL_FLAGS (LA_SINGLE_COPY | LA_COL24 | LA_HOST_CHECK | LA_ROWBITS | LA_COLBITS)

#define LA_DEFAULTS_FILE "la_defaults.txt"
#define LA_DEFAULTS_MAX_RULES 64

typedef struct {
	double low, high;       /* low <= fit ratio < high */
	unsigned flags;
	int saw_row16;          /* 1 if rule used the deprecated row16=1 alias */
	char other[256];        /* other arguments in the rule, not applied */
} la_rule_t;

typedef struct {
	char gpu[256];
	char tune[1024];
	char written[64];
	char build[256];
	int recommended_vbits;
	double nofit;           /* the first fit ratio past the rules that
				   nothing fit at, 0 if none */
	unsigned num_rules;
	la_rule_t rules[LA_DEFAULTS_MAX_RULES];
	char why[512];          /* why the file is not used */
} la_defaults_t;

/* Read the rules for this VBITS from a la_defaults.txt. Returns 0 when
   they can be used, -1 otherwise, with the reason in t->why (the file
   cannot be read, is not format 1, was tuned on another GPU, or has
   no rules for this VBITS). gpu_name may be NULL to skip that check;
   a name CUDA cut to 31 characters matches the full one */
int la_defaults_read(la_defaults_t *t, const char *path,
			const char *gpu_name, int vbits);

/* The rule for this fit ratio, or -1 when it is past every rule (the
   tune found that nothing fit there) */
int la_defaults_pick(const la_defaults_t *t, double fit_ratio);

/* The flags in an argument list such as "single_copy=1 col24=1"
   (NAME=0 clears one); anything else goes to other (space separated) */
unsigned la_flags_from_args(const char *args, char *other, size_t other_size);

/* "single_copy=1 col24=1 ..." for these flags, "(msieve defaults: two
   copies)" for none */
void la_flags_text(unsigned flags, char *buf, size_t size);

/* The file next to the running executable, 0 if that cannot be found */
int la_defaults_beside_exe(char *buf, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* !LA_DEFAULTS_H */
