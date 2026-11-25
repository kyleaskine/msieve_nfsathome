/* Prints what msieve takes from a la_defaults.txt
   (common/lanczos/gpu/la_defaults.c), for tools/test_tune_la.py:

   test_la_defaults FILE GPU VBITS RATIO...

   prints "not used: WHY", or for each fit ratio the flags of its rule
   (then " | " and any other arguments in the rule), or "past NOFIT" when
   the ratio is beyond every rule. An empty GPU skips the GPU check. Build:

   gcc -O2 -Icommon/lanczos/gpu -o test_la_defaults \
       tools/test_la_defaults.c common/lanczos/gpu/la_defaults.c */

#include <stdio.h>
#include <stdlib.h>
#include "la_defaults.h"

static la_defaults_t t;

int main(int argc, char **argv) {

	int i;

	if (argc < 4) {
		fprintf(stderr, "usage: %s FILE GPU VBITS RATIO...\n", argv[0]);
		return 2;
	}
	if (la_defaults_read(&t, argv[1], argv[2][0] ? argv[2] : NULL,
				atoi(argv[3])) != 0) {
		printf("not used: %s\n", t.why);
		return 0;
	}
	for (i = 4; i < argc; i++) {
		char text[256];
		int k = la_defaults_pick(&t, atof(argv[i]));

		if (k < 0) {
			printf("past %g\n", t.nofit);
			continue;
		}
		la_flags_text(t.rules[k].flags, text, sizeof(text));
		printf("%s%s%s\n", text, t.rules[k].other[0] ? " | " : "",
				t.rules[k].other);
	}
	return 0;
}
