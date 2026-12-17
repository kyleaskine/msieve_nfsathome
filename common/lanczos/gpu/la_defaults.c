/* Reading la_defaults.txt (written by tools/tune_report.py); see
   la_defaults.h */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "la_defaults.h"

#if defined(WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <unistd.h>
#endif

static const struct {
	const char *name;
	unsigned flag;
} flag_args[] = {
	{ "single_copy", LA_SINGLE_COPY },
	{ "colbits", LA_COLBITS },
	{ "rowbits", LA_ROWBITS },
	{ "host_check", LA_HOST_CHECK },
};
#define NUM_FLAG_ARGS (sizeof(flag_args) / sizeof(flag_args[0]))

/* CUDA reports at most 31 characters of the name (gpu_info_t), which
   nvidia-smi gives the tune in full */
#define CUDA_NAME_CHARS 31

/*-------------------------------------------------------------------*/
static char * trim(char *s) {

	char *end;

	while (isspace((unsigned char)*s))
		s++;
	end = s + strlen(s);
	while (end > s && isspace((unsigned char)end[-1]))
		*--end = 0;
	return s;
}

static void copy_text(char *dst, size_t size, const char *src) {

	size_t n = strlen(src);

	if (n >= size)
		n = size - 1;
	memcpy(dst, src, n);
	dst[n] = 0;
}

/*-------------------------------------------------------------------*/
static unsigned parse_flags(const char *args, char *other, size_t other_size,
			int *saw_row16) {

	unsigned flags = 0;
	unsigned explicit_rowbits = 0;
	unsigned explicit_colbits = 0;
	int legacy_row16_on = 0;
	int legacy_col24_on = 0;
	size_t used = 0;

	if (other_size > 0)
		other[0] = 0;

	while (*args) {
		size_t len, i;

		while (isspace((unsigned char)*args))
			args++;
		for (len = 0; args[len] && !isspace((unsigned char)args[len]); len++)
			;
		if (len == 0)
			break;

		/* NAME=1 sets a flag, NAME=0 clears it */
		for (i = 0; i < NUM_FLAG_ARGS; i++) {
			size_t n = strlen(flag_args[i].name);
			if (len == n + 2 && strncmp(args, flag_args[i].name, n) == 0 &&
			    args[n] == '=' && (args[n + 1] == '0' || args[n + 1] == '1'))
				break;
		}
		if (i < NUM_FLAG_ARGS) {
			if (flag_args[i].flag == LA_ROWBITS)
				explicit_rowbits = 1;
			else if (flag_args[i].flag == LA_COLBITS)
				explicit_colbits = 1;
			if (args[len - 1] == '1')
				flags |= flag_args[i].flag;
			else
				flags &= ~flag_args[i].flag;
		}
		else if (len == 7 && strncmp(args, "col24=", 6) == 0 &&
			 (args[6] == '0' || args[6] == '1')) {
			/* Quiet compatibility alias: col24=1 -> colbits=1
			   (unless colbits was set explicitly); col24=0 is a no-op */
			legacy_col24_on = (args[6] == '1');
		}
		else if (len == 7 && strncmp(args, "row16=", 6) == 0 &&
			 (args[6] == '0' || args[6] == '1')) {
			/* Backward-compatibility alias: row16=1 -> rowbits=1
			   (unless rowbits was set explicitly); row16=0 is a no-op */
			legacy_row16_on = (args[6] == '1');
		}
		else if (used + len + 2 <= other_size) {
			if (used > 0)
				other[used++] = ' ';
			memcpy(other + used, args, len);
			used += len;
			other[used] = 0;
		}
		args += len;
	}
	if (!explicit_colbits && legacy_col24_on)
		flags |= LA_COLBITS;
	if (!explicit_rowbits && legacy_row16_on) {
		flags |= LA_ROWBITS;
		if (saw_row16 != NULL)
			*saw_row16 = 1;
	}
	else if (saw_row16 != NULL) {
		*saw_row16 = 0;
	}
	return flags;
}

unsigned la_flags_from_args(const char *args, char *other, size_t other_size) {

	return parse_flags(args, other, other_size, NULL);
}

/*-------------------------------------------------------------------*/
void la_flags_text(unsigned flags, char *buf, size_t size) {

	size_t i;

	if (size == 0)
		return;
	buf[0] = 0;
	for (i = 0; i < NUM_FLAG_ARGS; i++) {
		if (!(flags & flag_args[i].flag))
			continue;
		if (buf[0] && strlen(buf) + 1 < size)
			strcat(buf, " ");
		if (strlen(buf) + strlen(flag_args[i].name) + 2 < size) {
			strcat(buf, flag_args[i].name);
			strcat(buf, "=1");
		}
	}
	if (buf[0] == 0)
		copy_text(buf, size, "(msieve defaults: two copies)");
}

/*-------------------------------------------------------------------*/
static int same_gpu(const char *tuned, const char *name) {

	/* the same name, or CUDA's first 31 characters of it */

	size_t n = strlen(name);

	if (strcmp(tuned, name) == 0)
		return 1;
	return n >= CUDA_NAME_CHARS && strlen(tuned) > n &&
		strncmp(tuned, name, n) == 0;
}

/*-------------------------------------------------------------------*/
int la_defaults_read(la_defaults_t *t, const char *path,
			const char *gpu_name, int vbits) {

	FILE *f;
	char line[2048];
	int format = 0;
	int section = 0;
	int other_vbits[16];
	unsigned num_other = 0;
	double nofit[LA_DEFAULTS_MAX_RULES];
	unsigned num_nofit = 0;
	double end = 0;
	unsigned i;

	memset(t, 0, sizeof(la_defaults_t));

	f = fopen(path, "r");
	if (f == NULL) {
		snprintf(t->why, sizeof(t->why), "cannot read %s", path);
		return -1;
	}

	while (fgets(line, sizeof(line), f) != NULL) {
		char *key = trim(line);
		char *rest;

		if (*key == 0 || *key == '#')
			continue;
		for (rest = key; *rest && !isspace((unsigned char)*rest); rest++)
			;
		if (*rest)
			*rest++ = 0;
		rest = trim(rest);

		if (strcmp(key, "format") == 0) {
			format = atoi(rest);
		}
		else if (strcmp(key, "gpu") == 0) {
			copy_text(t->gpu, sizeof(t->gpu), rest);
		}
		else if (strcmp(key, "tune") == 0) {
			copy_text(t->tune, sizeof(t->tune), rest);
		}
		else if (strcmp(key, "written") == 0) {
			copy_text(t->written, sizeof(t->written), rest);
		}
		else if (strcmp(key, "build") == 0) {
			copy_text(t->build, sizeof(t->build), rest);
		}
		else if (strcmp(key, "recommended_vbits") == 0) {
			t->recommended_vbits = atoi(rest);
		}
		else if (strcmp(key, "vbits") == 0) {
			section = atoi(rest);
			if (section != vbits && num_other < 16)
				other_vbits[num_other++] = section;
		}
		else if (strcmp(key, "rule") == 0 && section == vbits) {
			la_rule_t *r;
			char *end;

			if (t->num_rules == LA_DEFAULTS_MAX_RULES)
				continue;
			r = t->rules + t->num_rules;
			r->low = strtod(rest, &end);
			if (end == rest)
				continue;
			rest = end;
			r->high = strtod(rest, &end);	/* reads "inf" too */
			if (end == rest)
				continue;
			r->flags = parse_flags(end, r->other,
						sizeof(r->other), &r->saw_row16);
			t->num_rules++;
		}
		else if (strcmp(key, "nofit") == 0 && section == vbits) {
			/* SIZE NCOLS WEIGHT FIT_RATIO STATUS */
			char *field = rest;
			char *stop;
			double ratio;
			int j;

			for (j = 0; j < 3 && *field; j++) {
				while (*field && !isspace((unsigned char)*field))
					field++;
				while (isspace((unsigned char)*field))
					field++;
			}
			ratio = strtod(field, &stop);
			if (stop != field && ratio > 0 &&
			    num_nofit < LA_DEFAULTS_MAX_RULES)
				nofit[num_nofit++] = ratio;
		}
	}
	fclose(f);

	/* where the rules end, and the first size there that nothing fit
	   at (lower nofit sizes, say with another program holding GPU
	   memory, end no rule) */

	for (i = 0; i < t->num_rules; i++) {
		if (t->rules[i].high > end)
			end = t->rules[i].high;
	}
	for (i = 0; i < num_nofit; i++) {
		if (nofit[i] >= end && (t->nofit == 0 || nofit[i] < t->nofit))
			t->nofit = nofit[i];
	}

	if (format != 1) {
		if (format == 0)
			snprintf(t->why, sizeof(t->why), "%s is not a "
				"la_defaults file (no \"format 1\" line)", path);
		else
			snprintf(t->why, sizeof(t->why), "%s has format %d; "
				"this msieve reads format 1", path, format);
		return -1;
	}
	if (gpu_name != NULL && t->gpu[0] && !same_gpu(t->gpu, gpu_name)) {
		snprintf(t->why, sizeof(t->why), "%s was tuned on a %s, "
			"not this %s", path, t->gpu, gpu_name);
		return -1;
	}
	if (t->num_rules == 0) {
		size_t n = (size_t)snprintf(t->why, sizeof(t->why),
				"%s has no settings for VBITS=%d", path, vbits);

		for (i = 0; i < num_other && n < sizeof(t->why); i++)
			n += (size_t)snprintf(t->why + n, sizeof(t->why) - n,
				"%s%d", i == 0 ? " (tuned: VBITS " : ", ",
				other_vbits[i]);
		if (num_other > 0 && n < sizeof(t->why))
			n += (size_t)snprintf(t->why + n, sizeof(t->why) - n, ")");
		if (t->build[0] && n < sizeof(t->why))
			snprintf(t->why + n, sizeof(t->why) - n,
				"; its build: %s", t->build);
		return -1;
	}
	return 0;
}

/*-------------------------------------------------------------------*/
int la_defaults_pick(const la_defaults_t *t, double fit_ratio) {

	unsigned i;

	/* a rule up to inf takes an infinite fit ratio too (no memory
	   left for the matrix), as tools/tune_report.py does */

	for (i = 0; i < t->num_rules; i++) {
		if (t->rules[i].low <= fit_ratio &&
		    (fit_ratio < t->rules[i].high || t->rules[i].high == HUGE_VAL))
			return (int)i;
	}
	return -1;
}

/*-------------------------------------------------------------------*/
int la_defaults_beside_exe(char *buf, size_t size) {

	char *slash;
	size_t dir;

#if defined(WIN32) || defined(_WIN64)
	DWORD n = GetModuleFileNameA(NULL, buf, (DWORD)size);

	if (n == 0 || n >= size)
		return 0;
	slash = strrchr(buf, '\\');
	if (slash == NULL || strrchr(buf, '/') > slash)
		slash = strrchr(buf, '/');
#else
	ssize_t n;

	if (size < 2)
		return 0;
	n = readlink("/proc/self/exe", buf, size - 1);
	if (n <= 0)
		return 0;
	buf[n] = 0;
	slash = strrchr(buf, '/');
#endif
	if (slash == NULL)
		return 0;
	dir = (size_t)(slash - buf) + 1;
	if (dir + strlen(LA_DEFAULTS_FILE) + 1 > size)
		return 0;
	strcpy(buf + dir, LA_DEFAULTS_FILE);
	return 1;
}
