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

#ifdef HAVE_OMP
#include <omp.h>
#endif
#include "filter_priv.h"

	/* Perform the clique removal phase of NFS filtering. This
	   operation does some really cool stuff, and it is not
	   described very thoroughly in references, so I'll do that
	   here.

	   Suppose that at the end of NFS sieving you have X relations.
	   Each relation has zero or more large ideals, and there is
	   a total of Y unique large ideals in the whole dataset.
	   Then this collection of relations can form X-Y cycles,
	   allowing you to build a matrix for an NFS factor base
	   of size X-Y. Suppose that the factor base size is Z but
	   X-Y is much larger than that. This means you can get rid
	   of relations until X-Y has been reduced to Z. The opti-
	   mization problem is then: which relations must you throw
	   away so that when X-Y = Z the resulting matrix is as sparse
	   as possible?

	   When you delete a relation, X is decremented; when that
	   relation contained the last instance of some ideal, Y is
	   decremented. If X and Y are both decremented by about the
	   same amount, X-Y is about the same as before and you can
	   keep removing relations. We assume that when X-Y = Z, the
	   matrix will be more sparse when X is smaller. So the
	   optimization problem now becomes: which relations must you
	   delete so that the largest number of ideals are also
	   removed from the dataset? This is a much more specific
	   version of the original optimization problem.

	   Suppose that a particular large ideal occurs in exactly
	   two relations. Then if one of those relations is deleted
	   the other relation becomes a singleton, and will have to be
	   deleted as well. More generally suppose you have a collection
	   of relations, and the collection contains a bunch of ideals
	   that only occur in pairs of those relations. If each relation
	   in the group has at least one of those ideals that only occur
	   in pairs, then deleting one of the relations means the
	   whole group can be deleted as well. In graph theory terms,
	   our collection of relations is a connected subgraph of
	   the complete dataset. If it was *fully* connected, i.e. every
	   relation had an ideal in common with all other relations in the
	   component, it would have a shorter name: a clique. Even though
	   it is a misnomer to call the component a clique in all cases,
	   with NFS filtering it is traditional to do so. We therefore
	   call the process of finding and deleting connected components
	   a 'clique removal' phase.

	   In this specific case we only want cliques that contain ideals
	   of 'weight 2', and that problem can be solved efficiently. We
	   just need a hashtable for the ideals of weight 2, combined with
	   a breadth-first traversal of the complete dataset. All the
	   relations that form a clique are in a sense tied to each other,
	   so if relations have to be deleted then it makes sense to
	   concentrate on deleting the 'heaviest' cliques.

	   A clique is 'heavy' if 1) it has many relations, and 2)
	   those relations contain many ideals that have low weight.
	   These conditions together mean that deleting the entire
	   clique means reducing both X and Y by nearly the same
	   (large) amount.

	   A recent development on the scoring of cliques is due to
	   Cyril Bouvier (http://hal.inria.fr/hal-00734654): scoring a
	   clique by the inverse degrees of its non-clique ideals rather
	   than raw relation count produces smaller matrices after the
	   merge phase. Weighting each occurrence of a degree-d (>2)
	   ideal by 1/d^2 plus an empirically tuned relation-weight
	   penalty (0.002 * gf2_factors) per relation, paired with
	   finer passes (at most ~5% of remaining excess per pass,
	   capped at 2M cliques/pass), concentrates pruning on low-
	   degree ideals and dense relations, consistently reducing
	   final matrix size and weight on real NFS datasets.

	   The clique processing here locates all of the cliques in a
	   list of NFS relations, saves a bunch of the heaviest ones,
	   sorts those so the heaviest cliques are first, and then
	   deletes cliques until either the value of X-Y is sufficiently
	   reduced or the entire bunch is gone. The point at which clique
	   deletion stops is only approximate; removing a clique can create
	   singletons or other cliques elsewhere in the graph. So we can't
	   delete too many cliques at once, because we could use up our
	   budget for reducing X but may end up ignoring heavy cliques
	   that are created later. However, building the list of cliques
	   takes time, and we don't want to spend too much time squeezing
	   out every last heavy clique. The size of the list of cliques
	   to generate determines how aggressive the clique removal is:
	   the smaller the size, the more aggressive the removal. Calling
	   code is expected to perform clique removal multiple times in
	   a row, and removing only a few cliques at a time means the number
	   of iterations needed to reduce X must increase.

	   Clique removal is cool because it's equivalent to doing a
	   little Gauss elimination on the complete dataset and deleting
	   the heaviest eliminated super-relations. Only this Gauss
	   elimination is very fast and memory efficient. Clique removal
	   is also cool because it greatly rewards having more relations
	   than you strictly need. The more you're willing to prune,
	   the better the final matrix will turn out to be.

	   The above explanation applies to cliques containing ideals
	   that appear in exactly two relations. While purge_cliques_core()
	   accepts a general max_clique_relations bound, filter_purge_cliques()
	   runs only weight-2 cliques and stops once those run out. */

/* representation of one clique */

#define CLIQUE_INLINE_RELS 4

typedef struct {
	uint16 num_relations;       /* number of relations in clique */
	uint16 num_ideals;          /* number of clique ideals in clique */
	float score;                /* measure of how 'heavy' the clique is
				       (higher implies heavier) */
	uint32 min_ideal;           /* smallest clique ideal ID (canonical root
				       and deterministic tie-breaker) */
	union {
		uint32 inline_rels[CLIQUE_INLINE_RELS];
		uint32 *heap_rels;
	} rels;
} clique_t;

static INLINE uint32 *clique_rels_ptr(clique_t *c) {
	return (c->num_relations <= CLIQUE_INLINE_RELS) ?
			c->rels.inline_rels : c->rels.heap_rels;
}

static INLINE void clique_free_rels(clique_t *c) {
	if (c->num_relations > CLIQUE_INLINE_RELS)
		free(c->rels.heap_rels);
}

/* Strict total order so multi-threaded runs select identical top-K sets
   regardless of thread scheduling. Higher score wins; ties break toward
   smaller canonical root ideal ID. */
static INLINE int clique_is_better(float score_a, uint32 root_a,
				float score_b, uint32 root_b) {
	return (score_a > score_b) ||
		(score_a == score_b && root_a < root_b);
}

/*--------------------------------------------------------------------*/
/* boilerplate code for managing a min-heap of top-K cliques */

#define HEAP_SWAP(a,b) { tmp = a; a = b; b = tmp; }
#define HEAP_PARENT(i)  (((i)-1) >> 1)
#define HEAP_LEFT(i)    (2 * (i) + 1)
#define HEAP_RIGHT(i)   (2 * (i) + 2)

static void heapify(clique_t *h, uint32 index, uint32 size) {

	uint32 c;
	clique_t tmp;
	if (size <= 1)
		return;
	for (c = HEAP_LEFT(index); c < (size - 1);
			index = c, c = HEAP_LEFT(index)) {

		if (clique_is_better(h[c].score, h[c].min_ideal,
				     h[c+1].score, h[c+1].min_ideal))
			c++;

		if (clique_is_better(h[index].score, h[index].min_ideal,
				     h[c].score, h[c].min_ideal)) {
			HEAP_SWAP(h[index], h[c]);
		}
		else
			return;
	}
	if (c == (size - 1) &&
	    clique_is_better(h[index].score, h[index].min_ideal,
			     h[c].score, h[c].min_ideal)) {
		HEAP_SWAP(h[index], h[c]);
	}
}

static void make_heap(clique_t *h, uint32 size) {

	uint32 i;
	for (i = size / 2; i; i--)
		heapify(h, i - 1, size);
}

/*--------------------------------------------------------------------*/
static int compare_score_descending(const void *x, const void *y) {
	const clique_t *xx = (const clique_t *)x;
	const clique_t *yy = (const clique_t *)y;

	if (xx->score > yy->score)
		return -1;
	if (xx->score < yy->score)
		return 1;
	if (xx->min_ideal < yy->min_ideal)
		return -1;
	if (xx->min_ideal > yy->min_ideal)
		return 1;
	return 0;
}

/*--------------------------------------------------------------------*/
/* Tiny generation-stamped open-addressing uint32 hash set used by a
   thread's BFS only when a component grows beyond 16 nodes. Small
   cliques (the common case, averaging ~3 relations) use linear scans
   in L1 cache with zero hash-table traffic. */

#define CLIQUE_SMALL_LINEAR 16

typedef struct {
	uint32 *keys;
	uint32 *gens;
	uint32 mask;
	uint32 gen;
	uint32 used;
} local_hash_t;

static void local_hash_init(local_hash_t *ht) {
	uint32 cap = 64;
	ht->keys = (uint32 *)xmalloc((size_t)cap * sizeof(uint32));
	ht->gens = (uint32 *)xcalloc((size_t)cap, sizeof(uint32));
	ht->mask = cap - 1;
	ht->gen = 0;
	ht->used = 0;
}

static void local_hash_free(local_hash_t *ht) {
	free(ht->keys);
	free(ht->gens);
	memset(ht, 0, sizeof(*ht));
}

static void local_hash_grow(local_hash_t *ht) {
	uint32 old_cap = ht->mask + 1;
	uint32 new_cap = old_cap * 2;
	uint32 new_mask = new_cap - 1;
	uint32 *new_keys = (uint32 *)xmalloc((size_t)new_cap * sizeof(uint32));
	uint32 *new_gens = (uint32 *)xcalloc((size_t)new_cap, sizeof(uint32));
	uint32 gen = ht->gen;
	uint32 i;

	for (i = 0; i < old_cap; i++) {
		if (ht->gens[i] == gen) {
			uint32 k = ht->keys[i];
			uint32 pos = (k * 2654435761U) & new_mask;
			while (new_gens[pos] == gen)
				pos = (pos + 1) & new_mask;
			new_keys[pos] = k;
			new_gens[pos] = gen;
		}
	}
	free(ht->keys);
	free(ht->gens);
	ht->keys = new_keys;
	ht->gens = new_gens;
	ht->mask = new_mask;
}

static void local_hash_reset(local_hash_t *ht, const uint32 *seed, uint32 count) {
	uint32 i;
	ht->gen++;
	if (ht->gen == 0) {
		memset(ht->gens, 0, (size_t)(ht->mask + 1) * sizeof(uint32));
		ht->gen = 1;
	}
	ht->used = 0;
	for (i = 0; i < count; i++) {
		uint32 k = seed[i];
		uint32 pos;
		if (ht->used * 2 >= ht->mask)
			local_hash_grow(ht);
		pos = (k * 2654435761U) & ht->mask;
		while (ht->gens[pos] == ht->gen) {
			if (ht->keys[pos] == k)
				break;
			pos = (pos + 1) & ht->mask;
		}
		if (ht->gens[pos] != ht->gen) {
			ht->keys[pos] = k;
			ht->gens[pos] = ht->gen;
			ht->used++;
		}
	}
}

/* Returns 1 if k was already present, 0 if newly inserted. */
static INLINE int local_hash_insert(local_hash_t *ht, uint32 k) {
	uint32 pos;
	if (ht->used * 2 >= ht->mask)
		local_hash_grow(ht);
	pos = (k * 2654435761U) & ht->mask;
	while (ht->gens[pos] == ht->gen) {
		if (ht->keys[pos] == k)
			return 1;
		pos = (pos + 1) & ht->mask;
	}
	ht->keys[pos] = k;
	ht->gens[pos] = ht->gen;
	ht->used++;
	return 0;
}

/*--------------------------------------------------------------------*/
/* Thread-local candidate batch flushed periodically into the global
   top-K heap under a single critical section. */

#define CLIQUE_BATCH_CAP 2048
#define CLIQUE_BATCH_RELS_FLUSH 65536

typedef struct {
	uint16 num_relations;
	uint16 num_ideals;
	float score;
	uint32 min_ideal;
	uint32 rel_off;
} clique_cand_t;

static void flush_clique_batch(clique_t *clique_heap, uint32 *num_clique_ptr,
			uint32 clique_heap_size, float *global_min_score,
			const clique_cand_t *cands, uint32 num_cands,
			const uint32 *cand_rels) {
	uint32 c;
	uint32 num_clique = *num_clique_ptr;

	for (c = 0; c < num_cands; c++) {
		const clique_cand_t *cand = cands + c;
		clique_t *dst;
		uint32 *dst_rels;

		if (num_clique < clique_heap_size) {
			dst = clique_heap + num_clique;
		}
		else if (!clique_is_better(cand->score, cand->min_ideal,
					   clique_heap[0].score,
					   clique_heap[0].min_ideal)) {
			continue;
		}
		else {
			dst = clique_heap;
			clique_free_rels(dst);
		}

		dst->num_relations = cand->num_relations;
		dst->num_ideals = cand->num_ideals;
		dst->score = cand->score;
		dst->min_ideal = cand->min_ideal;
		if (cand->num_relations <= CLIQUE_INLINE_RELS) {
			dst_rels = dst->rels.inline_rels;
		}
		else {
			dst->rels.heap_rels = (uint32 *)xmalloc(
					(size_t)cand->num_relations * sizeof(uint32));
			dst_rels = dst->rels.heap_rels;
		}
		memcpy(dst_rels, cand_rels + cand->rel_off,
				(size_t)cand->num_relations * sizeof(uint32));

		if (num_clique < clique_heap_size) {
			num_clique++;
			if (num_clique == clique_heap_size) {
				make_heap(clique_heap, clique_heap_size);
#ifdef HAVE_OMP
#pragma omp atomic write
#endif
				*global_min_score = clique_heap[0].score;
			}
		}
		else {
			heapify(clique_heap, 0, clique_heap_size);
#ifdef HAVE_OMP
#pragma omp atomic write
#endif
			*global_min_score = clique_heap[0].score;
		}
	}
	*num_clique_ptr = num_clique;
}

/*--------------------------------------------------------------------*/
static double inv_deg_sq_lut[256];
static int inv_deg_sq_ready = 0;

static void init_inv_deg_sq_lut(void) {
	uint32 d;
	if (inv_deg_sq_ready)
		return;
	inv_deg_sq_lut[0] = 0.0;
	for (d = 1; d < 256; d++) {
		double inv = 1.0 / (double)d;
		inv_deg_sq_lut[d] = inv * inv;
	}
	inv_deg_sq_ready = 1;
}

/*--------------------------------------------------------------------*/

void check_relations_array(filter_t *filter, uint32 location) {

        relation_ideal_t *curr_relation;
        uint32 num_relations;
        uint32 num_ideals, ideal;
        uint32 i, j;
        uint32 num_bad = 0;
        uint32 badrel = 0;

        printf("checking relations array at location %u\n", location);
	fflush(stdout);

        curr_relation = filter->relation_array;
        num_relations = filter->num_relations;
        num_ideals = filter->num_ideals;

        for (i = 0; i < num_relations; i++) {
		if (curr_relation != filter->relation_ptr[i]) badrel = 1;
		for (j = 0; j < curr_relation->ideal_count; j++) {
			ideal = curr_relation->ideal_list[j];
			if (ideal >= num_ideals) badrel = 1;
		}
		if (badrel == 1) {
			printf("Loc %u: bad relation %u of %u, num_ideals is %u\n",
				location, i, num_relations, num_ideals);
			printf("rel_index: %u, ideal_count: %hhu, gf2_factors: %hhu, connected: %hhu\nIdeals: ",
				curr_relation->rel_index, curr_relation->ideal_count, curr_relation->gf2_factors, curr_relation->connected);
			for (j = 0; j < curr_relation->ideal_count; j++)
				printf("%u, ", curr_relation->ideal_list[j]);
			printf("\n");
			badrel = 0;
			num_bad++;
		}
		curr_relation = next_relation_ptr(curr_relation);
        }

	if (num_bad > 0) printf("Found %u bad relations in array.\n", num_bad);
	fflush(stdout);
}

/*--------------------------------------------------------------------*/
static uint32 delete_relations(filter_t *filter,
            const uint8 *delete_bitmap, uint32 num_delete) {

    uint32 i, new_rels = 0;
    uint32 removed = 0;
    uint32 num_relations = filter->num_relations;
    relation_ideal_t *relation_array = filter->relation_array;
    relation_ideal_t *curr_relation = relation_array;
    relation_ideal_t *old_relation = relation_array;

    for (i = 0; i < num_relations; i++) {
        relation_ideal_t *next_relation = next_relation_ptr(curr_relation);
        uint32 rel_index = curr_relation->rel_index;
        uint32 remove = delete_bitmap[(size_t)rel_index >> 3] &
                (uint8)(1U << (rel_index & 7));

        if (remove) {
            removed++;
        }
        else {
            filter->relation_ptr[new_rels++] = old_relation;
            if (old_relation != curr_relation) {
                size_t bytes = (size_t)((uint8 *)next_relation -
                        (uint8 *)curr_relation);
                memmove(old_relation, curr_relation, bytes);
            }
            old_relation->connected = 0;
            old_relation = next_relation_ptr(old_relation);
        }
        curr_relation = next_relation;
    }

    if (removed != num_delete) {
        printf("error: clique delete bitmap selected %u of %u relations\n",
                removed, num_delete);
        exit(-1);
    }
    filter->num_relations = num_relations - removed;
#ifdef FILTER_DEBUG_CHECK_RELATIONS
    check_relations_array(filter, 1);
#endif
    return removed;
}

/*--------------------------------------------------------------------*/
/* Pack (offset, count) of each clique ideal's flat CSR slice in
   ideal_map_t's 62-bit payload: high 48 bits = offset in rev_rel_idx[],
   low 14 bits = entry count (also serves as atomic fill cursor). */
#define CLIQUE_REV_COUNT_BITS 14
#define CLIQUE_REV_COUNT_MASK ((1ULL << CLIQUE_REV_COUNT_BITS) - 1)
#define CLIQUE_REV_MAX_OFFSET (IDEAL_MAP_PAYLOAD_MASK >> CLIQUE_REV_COUNT_BITS)

static uint32 purge_cliques_core(msieve_obj *obj,
				filter_t *filter,
				uint32 clique_heap_size,
				uint32 max_clique_relations,
				uint32 num_excess_relations) {

	uint32 i, j;
	ideal_map_t *ideal_map;
	relation_ideal_t *relation_array;
	relation_ideal_t **relation_ptr;
	uint32 num_relations;
	uint32 num_ideals;
	uint32 num_ideals_delete;
	clique_t *clique_heap;
	uint32 num_clique;

	uint8 *delete_bitmap;
	uint32 num_delete;
	uint32 max_rel_index;
	uint64 excess_budget;

	uint32 *rev_rel_idx = NULL;
	uint64 total_rev_entries = 0;
	int use_word_off = 1;
	float global_min_score = -1.0f;

	relation_array = filter->relation_array;
	relation_ptr = filter->relation_ptr;
	num_relations = filter->num_relations;
	num_ideals = filter->num_ideals;
	if (clique_heap_size == 0 || num_relations == 0 || num_ideals == 0)
		return 0;
	if (max_clique_relations > CLIQUE_REV_COUNT_MASK) {
		logprintf(obj, "error: max_clique_relations exceeds CSR count range\n");
		exit(-1);
	}
	excess_budget = num_excess_relations;
	init_inv_deg_sq_lut();

	/* set up the ideal frequency / CSR map */

	ideal_map = (ideal_map_t *)xcalloc((size_t)num_ideals,
					sizeof(ideal_map_t));

	/* count ideal occurrences, find max_rel_index, and verify whether
	   every relation's uint32-word offset from relation_array fits in
	   32 bits (allowing BFS to skip relation_ptr[] indirection) */

	max_rel_index = 0;
#ifdef HAVE_OMP
#pragma omp parallel
#endif
	{
		uint32 local_max = 0;
		int local_word_ok = 1;
		int64 ri;
#ifdef HAVE_OMP
#pragma omp for schedule(static)
#endif
		for (ri = 0; ri < (int64)num_relations; ri++) {
			relation_ideal_t *r = relation_ptr[ri];
			uint32 k;
			if (r->rel_index > local_max)
				local_max = r->rel_index;
			if (local_word_ok) {
				if (r < relation_array) {
					local_word_ok = 0;
				}
				else {
					size_t byte_off = (size_t)((uint8 *)r -
							(uint8 *)relation_array);
					if ((byte_off & 3) != 0 ||
					    (uint64)(byte_off >> 2) > UINT32_MAX)
						local_word_ok = 0;
				}
			}
			for (k = 0; k < r->ideal_count; k++) {
				uint32 ideal = r->ideal_list[k];
#ifdef HAVE_OMP
#pragma omp atomic update
#endif
				ideal_map[ideal].data++;
			}
		}
#ifdef HAVE_OMP
#pragma omp critical (clique_max_rel)
#endif
		{
			if (local_max > max_rel_index)
				max_rel_index = local_max;
			if (!local_word_ok)
				use_word_off = 0;
		}
	}

	/* Parallel 2-pass prefix sum assigning each clique ideal
	   (1 <= deg <= max_clique_relations) a contiguous slice of
	   rev_rel_idx[], packed into ideal_map[i].data as
	   IDEAL_MAP_CLIQUE | (offset << 14) | 0. */

	{
		int32 nchunks = 1;
		uint64 *chunk_totals;
		uint64 *chunk_offsets;
		int32 c;
#ifdef HAVE_OMP
		nchunks = omp_get_max_threads();
		if (nchunks < 1)
			nchunks = 1;
#endif
		chunk_totals = (uint64 *)xcalloc((size_t)nchunks, sizeof(uint64));
		chunk_offsets = (uint64 *)xcalloc((size_t)nchunks, sizeof(uint64));

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (c = 0; c < nchunks; c++) {
			uint64 lo = ((uint64)num_ideals * (uint64)c) / (uint64)nchunks;
			uint64 hi = ((uint64)num_ideals * (uint64)(c + 1)) / (uint64)nchunks;
			uint64 idx;
			uint64 sum = 0;
			for (idx = lo; idx < hi; idx++) {
				uint64 d = ideal_map[idx].data;
				if (d >= 1 && d <= max_clique_relations)
					sum += d;
			}
			chunk_totals[c] = sum;
		}

		total_rev_entries = 0;
		for (c = 0; c < nchunks; c++) {
			chunk_offsets[c] = total_rev_entries;
			total_rev_entries += chunk_totals[c];
		}

		if (total_rev_entries > CLIQUE_REV_MAX_OFFSET) {
			logprintf(obj, "error: clique reverse-list exceeds 48-bit range\n");
			exit(-1);
		}

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (c = 0; c < nchunks; c++) {
			uint64 lo = ((uint64)num_ideals * (uint64)c) / (uint64)nchunks;
			uint64 hi = ((uint64)num_ideals * (uint64)(c + 1)) / (uint64)nchunks;
			uint64 idx;
			uint64 off = chunk_offsets[c];
			for (idx = lo; idx < hi; idx++) {
				uint64 d = ideal_map[idx].data;
				if (d >= 1 && d <= max_clique_relations) {
					ideal_map[idx].data = IDEAL_MAP_CLIQUE |
						(off << CLIQUE_REV_COUNT_BITS);
					off += d;
				}
			}
		}

		free(chunk_totals);
		free(chunk_offsets);
	}

	if (total_rev_entries == 0) {
		free(ideal_map);
		return 0;
	}

	/* Parallel CSR fill: each clique ideal gets its relation word
	   offsets (or indices if relation_array > 16 GB) written lock-free
	   via atomic increment of the low 14-bit counter. */

	rev_rel_idx = (uint32 *)xmalloc((size_t)total_rev_entries * sizeof(uint32));
#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
	for (int64 ri = 0; ri < (int64)num_relations; ri++) {
		relation_ideal_t *r = relation_ptr[ri];
		uint32 rel_ref = use_word_off ?
			(uint32)(((uint8 *)r - (uint8 *)relation_array) >> 2) :
			(uint32)ri;
		uint32 k;
		for (k = 0; k < r->ideal_count; k++) {
			uint32 ideal = r->ideal_list[k];
			uint64 word, prev;
#ifdef HAVE_OMP
#pragma omp atomic read
#endif
			word = ideal_map[ideal].data;
			if ((word & IDEAL_MAP_CLIQUE) == 0)
				continue;
#ifdef HAVE_OMP
#pragma omp atomic capture
#endif
			prev = ideal_map[ideal].data++;
			{
				uint64 off = (prev & IDEAL_MAP_PAYLOAD_MASK) >>
						CLIQUE_REV_COUNT_BITS;
				uint32 slot = (uint32)(prev & CLIQUE_REV_COUNT_MASK);
				rev_rel_idx[off + slot] = rel_ref;
			}
		}
	}

	/* Canonicalize each clique ideal's CSR slice into ascending order so
	   BFS visits relations and accumulates floating-point scores in the
	   exact same order regardless of thread count or scheduling. */

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
	for (int64 idx = 0; idx < (int64)num_ideals; idx++) {
		uint64 val, off;
		uint32 deg;
		if (!ideal_map_is_clique(ideal_map + idx))
			continue;
		val = ideal_map[idx].data & IDEAL_MAP_PAYLOAD_MASK;
		off = val >> CLIQUE_REV_COUNT_BITS;
		deg = (uint32)(val & CLIQUE_REV_COUNT_MASK);
		if (deg == 2) {
			uint32 a = rev_rel_idx[off];
			uint32 b = rev_rel_idx[off + 1];
			if (a > b) {
				rev_rel_idx[off] = b;
				rev_rel_idx[off + 1] = a;
			}
		}
		else if (deg > 2) {
			uint32 p, q;
			for (p = 1; p < deg; p++) {
				uint32 key = rev_rel_idx[off + p];
				q = p;
				while (q > 0 && rev_rel_idx[off + q - 1] > key) {
					rev_rel_idx[off + q] = rev_rel_idx[off + q - 1];
					q--;
				}
				rev_rel_idx[off + q] = key;
			}
		}
	}

	/* Parallel lock-free canonical-root BFS:
	   ideal_map, rev_rel_idx, and relation_array are strictly read-only.
	   Each connected component of clique ideals is owned and emitted
	   exclusively by its minimum ideal ID (canonical root). Any BFS
	   starting from ideal root that discovers a clique ideal < root
	   aborts immediately. Surviving cliques are batched per thread and
	   merged into the global top-K heap. */

	num_clique = 0;
	clique_heap = (clique_t *)xmalloc((size_t)clique_heap_size * sizeof(clique_t));

#ifdef HAVE_OMP
#pragma omp parallel
#endif
	{
		uint32 clique_rel_refs[CLIQUE_SMALL_LINEAR + 1];
		uint32 *clique_rel_ids = (uint32 *)xmalloc(65536 * sizeof(uint32));
		uint32 *clique_ideals = (uint32 *)xmalloc(65536 * sizeof(uint32));
		local_hash_t rel_ht, ideal_ht;

		clique_cand_t *batch = (clique_cand_t *)xmalloc(
				CLIQUE_BATCH_CAP * sizeof(clique_cand_t));
		uint32 batch_count = 0;
		size_t batch_rels_cap = (size_t)CLIQUE_BATCH_CAP * 8;
		size_t batch_rels_used = 0;
		uint32 *batch_rels = (uint32 *)xmalloc(batch_rels_cap * sizeof(uint32));

		int64 start_ideal;

		local_hash_init(&rel_ht);
		local_hash_init(&ideal_ht);

#ifdef HAVE_OMP
#pragma omp for schedule(guided, 256)
#endif
		for (start_ideal = 0; start_ideal < (int64)num_ideals; start_ideal++) {
			uint32 root = (uint32)start_ideal;
			uint32 curr_clique_ideal = 0;
			uint32 num_clique_ideals = 1;
			uint32 num_clique_relations = 0;
			int use_ideal_ht = 0;
			int use_rel_ht = 0;
			int aborted = 0;
			double clique_score = 0.0;
			float score_f;
			float cur_min;

			if (!ideal_map_is_clique(ideal_map + root))
				continue;

			clique_ideals[0] = root;

			while (curr_clique_ideal < num_clique_ideals) {
				uint32 idx = clique_ideals[curr_clique_ideal++];
				uint64 val = ideal_map[idx].data & IDEAL_MAP_PAYLOAD_MASK;
				uint64 off = val >> CLIQUE_REV_COUNT_BITS;
				uint32 deg = (uint32)(val & CLIQUE_REV_COUNT_MASK);
				uint32 ri_i;

				for (ri_i = 0; ri_i < deg; ri_i++) {
					uint32 r_ref = rev_rel_idx[off + ri_i];
					relation_ideal_t *r;
					uint32 k;

					/* check if this relation was already visited */
					if (!use_rel_ht) {
						int seen = 0;
						uint32 q;
						for (q = 0; q < num_clique_relations; q++) {
							if (clique_rel_refs[q] == r_ref) {
								seen = 1;
								break;
							}
						}
						if (seen)
							continue;
						clique_rel_refs[num_clique_relations] = r_ref;
						if (num_clique_relations == CLIQUE_SMALL_LINEAR) {
							local_hash_reset(&rel_ht, clique_rel_refs,
									num_clique_relations + 1);
							use_rel_ht = 1;
						}
					}
					else {
						if (local_hash_insert(&rel_ht, r_ref))
							continue;
						if (num_clique_relations >= 65535) {
							aborted = 1;
							break;
						}
					}

					r = use_word_off ?
						(relation_ideal_t *)((uint32 *)relation_array + r_ref) :
						relation_ptr[r_ref];
					clique_rel_ids[num_clique_relations++] = r->rel_index;
					clique_score += 0.002 * (double)r->gf2_factors;

					for (k = 0; k < r->ideal_count; k++) {
						uint32 new_ideal = r->ideal_list[k];
						ideal_map_t *map = ideal_map + new_ideal;

						if (!ideal_map_is_clique(map)) {
							uint64 d = ideal_map_payload(map);
							if (d < 256)
								clique_score += inv_deg_sq_lut[d];
							else {
								double inv = 1.0 / (double)d;
								clique_score += inv * inv;
							}
							continue;
						}

						/* canonical-root check: abort immediately if
						   this component has a smaller ideal ID */
						if (new_ideal < root) {
							aborted = 1;
							break;
						}
						if (new_ideal == idx)
							continue;

						if (!use_ideal_ht) {
							int seen = 0;
							uint32 q;
							for (q = 0; q < num_clique_ideals; q++) {
								if (clique_ideals[q] == new_ideal) {
									seen = 1;
									break;
								}
							}
							if (seen)
								continue;
							if (num_clique_ideals >= 65535) {
								aborted = 1;
								break;
							}
							clique_ideals[num_clique_ideals++] = new_ideal;
							if (num_clique_ideals == CLIQUE_SMALL_LINEAR + 1) {
								local_hash_reset(&ideal_ht, clique_ideals,
										num_clique_ideals);
								use_ideal_ht = 1;
							}
						}
						else {
							if (local_hash_insert(&ideal_ht, new_ideal))
								continue;
							if (num_clique_ideals >= 65535) {
								aborted = 1;
								break;
							}
							clique_ideals[num_clique_ideals++] = new_ideal;
						}
					}
					if (aborted)
						break;
				}
				if (aborted)
					break;
			}

			if (aborted || num_clique_relations == 0)
				continue;

			score_f = (float)clique_score;
#ifdef HAVE_OMP
#pragma omp atomic read
#endif
			cur_min = global_min_score;
			if (score_f < cur_min)
				continue;

			/* append to thread-local candidate batch */
			if (batch_rels_used + num_clique_relations > batch_rels_cap) {
				size_t new_cap = batch_rels_cap * 2;
				while (new_cap < batch_rels_used + num_clique_relations)
					new_cap *= 2;
				batch_rels = (uint32 *)xrealloc(batch_rels,
						new_cap * sizeof(uint32));
				batch_rels_cap = new_cap;
			}
			batch[batch_count].num_relations = (uint16)num_clique_relations;
			batch[batch_count].num_ideals = (uint16)num_clique_ideals;
			batch[batch_count].score = score_f;
			batch[batch_count].min_ideal = root;
			batch[batch_count].rel_off = (uint32)batch_rels_used;
			memcpy(batch_rels + batch_rels_used, clique_rel_ids,
					(size_t)num_clique_relations * sizeof(uint32));
			batch_rels_used += num_clique_relations;
			batch_count++;

			if (batch_count == CLIQUE_BATCH_CAP ||
			    batch_rels_used >= CLIQUE_BATCH_RELS_FLUSH) {
#ifdef HAVE_OMP
#pragma omp critical (clique_heap_merge)
#endif
				flush_clique_batch(clique_heap, &num_clique,
						clique_heap_size, &global_min_score,
						batch, batch_count, batch_rels);
				batch_count = 0;
				batch_rels_used = 0;
			}
		}

		if (batch_count > 0) {
#ifdef HAVE_OMP
#pragma omp critical (clique_heap_merge)
#endif
			flush_clique_batch(clique_heap, &num_clique,
					clique_heap_size, &global_min_score,
					batch, batch_count, batch_rels);
		}

		local_hash_free(&rel_ht);
		local_hash_free(&ideal_ht);
		free(clique_rel_ids);
		free(clique_ideals);
		free(batch);
		free(batch_rels);
	}

	free(rev_rel_idx);
	free(ideal_map);

	/* put the heaviest cliques first */

	qsort(clique_heap, (size_t)num_clique, sizeof(clique_t),
				compare_score_descending);

	/* now figure out how many cliques to delete. Dense relation IDs are
	   bounded by 32 bits, so a bitmap is both smaller and faster than
	   building and sorting a potentially multi-billion-entry offset list. */

	num_delete = 0;
	num_ideals_delete = 0;
	delete_bitmap = (uint8 *)xcalloc(
			(size_t)(((uint64)max_rel_index + 8) / 8), sizeof(uint8));

	for (i = 0; i < num_clique; i++) {
		clique_t *curr_clique = clique_heap + i;
		uint32 *crels = clique_rels_ptr(curr_clique);
		uint64 next_delete = (uint64)num_delete + curr_clique->num_relations;
		uint64 next_excess = excess_budget +
				curr_clique->num_ideals;

		if (next_delete >= next_excess)
			break;
		if ((uint64)num_ideals_delete + curr_clique->num_ideals > UINT32_MAX) {
			logprintf(obj, "error: clique ideal-delete count exceeds 32 bits\n");
			exit(-1);
		}
		excess_budget = next_excess;
		num_ideals_delete += curr_clique->num_ideals;

		for (j = 0; j < curr_clique->num_relations; j++) {
			uint32 rel = crels[j];
			delete_bitmap[(size_t)rel >> 3] |= (uint8)(1U << (rel & 7));
		}
		if (next_delete > UINT32_MAX) {
			logprintf(obj, "error: clique relation-delete count exceeds 32 bits\n");
			exit(-1);
		}
		num_delete = (uint32)next_delete;
	}

	if (i > 100) {
		logprintf(obj, "removing %u relations and %u ideals in %u cliques\n",
				num_delete, num_ideals_delete, i);
		delete_relations(filter, delete_bitmap, num_delete);
	}
	else {
		num_delete = 0;
	}

	for (i = 0; i < num_clique; i++)
		clique_free_rels(clique_heap + i);
	free(clique_heap);
	free(delete_bitmap);
	return num_delete;
}

/*--------------------------------------------------------------------*/
void filter_purge_cliques(msieve_obj *obj, filter_t *filter) {

	uint32 max_clique_relations = 2;
	uint64 init_excess;
	uint64 min_batch;

	/* iteratively delete cliques until there are
	   just enough excess relations for the merge
	   phase to run. Deleting at most ~5% of the remaining
	   excess per pass (floored at min(init_excess / 40, 2M)
	   so tail passes do not spin, capped at 2M cliques/pass
	   to bound heap memory, and capped at remaining excess
	   on final passes) keeps ideal degrees fresh across
	   both mid-size and large jobs */

	{
		uint64 excess = (uint64)filter->num_relations;
		uint64 required = (uint64)filter->num_ideals +
				filter->target_excess + 100;
		if (excess <= required)
			return;
		init_excess = excess - ((uint64)filter->num_ideals +
				filter->target_excess);
	}
	min_batch = init_excess / 40;
	if (min_batch < 1000)
		min_batch = 1000;
	if (min_batch > 2000000)
		min_batch = 2000000;

	/* iteratively delete relations containing ideals
	   appearing in exactly max_clique_relations relations */

	while ((uint64)filter->num_relations >
			(uint64)filter->num_ideals + filter->target_excess + 100) {
		uint64 excess = (uint64)filter->num_relations -
				filter->num_ideals - filter->target_excess;
		uint64 pass_heap = excess / 20;
		if (pass_heap < min_batch)
			pass_heap = min_batch;
		if (pass_heap > 2000000)
			pass_heap = 2000000;
		if (pass_heap > excess)
			pass_heap = excess;
		if (purge_cliques_core(obj, filter, (uint32)pass_heap,
				max_clique_relations, excess) == 0) {
			break;
		}

		/* the above got rid of relations; now get rid
		   of the ideals from those relations and remove
		   any additional singletons */

		filter_purge_singletons_core(obj, filter);
	}
}
