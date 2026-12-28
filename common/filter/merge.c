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
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include "filter_priv.h"
#include "merge_util.h"

/*--------------------------------------------------------------------*/
#define W_HIST_INIT_LEN 8192U
#define COST_HIST_BUCKETS 8192U
#define CAND_CHUNKS 64U
#define THREAD_POOL_SLAB_BYTES (2 * 1024 * 1024)

typedef struct {
	uint32 wt;
	uint32 min_w;
} ideal_stat_t;

typedef struct {
	uint32 cost;
	uint32 cid;
} cand_pair_t;

/*--------------------------------------------------------------------*/
static INLINE void atomic_min_u32(uint32 *addr, uint32 val) {
#ifdef HAVE_OMP
#if defined(__GNUC__) || defined(__clang__)
	uint32 cur = __atomic_load_n(addr, __ATOMIC_RELAXED);
	while (val < cur) {
		if (__atomic_compare_exchange_n(addr, &cur, val, 1,
				__ATOMIC_RELAXED, __ATOMIC_RELAXED))
			break;
	}
#elif defined(_MSC_VER)
	long cur = *(volatile long *)addr;
	while (val < (uint32)cur) {
		long prev = _InterlockedCompareExchange((volatile long *)addr,
				(long)val, cur);
		if (prev == cur)
			break;
		cur = prev;
	}
#else
#pragma omp critical (merge_min_w)
	{
		if (val < *addr)
			*addr = val;
	}
#endif
#else
	if (val < *addr)
		*addr = val;
#endif
}

/*--------------------------------------------------------------------*/
static INLINE uint32 compute_ideal_cost(uint32 wt, uint32 min_w) {
	uint64 fill_in;

	if (wt <= 2)
		return 1;
	fill_in = (uint64)(wt - 2) * (min_w > 2 ? (uint64)(min_w - 2) : 1);
	if (fill_in > (uint64)(UINT32_MAX - 2))
		return UINT32_MAX;
	return (uint32)(2 + fill_in);
}

/*--------------------------------------------------------------------*/
static uint64 get_hist_weight(const uint32 *w_hist, uint32 hist_len,
			uint32 target_cycles) {

	uint32 i;
	uint32 total_cycles = 0;
	uint64 total_weight = 0;

	for (i = 0; total_cycles < target_cycles && i < hist_len; i++) {
		uint32 curr_cycles = MIN(w_hist[i],
					target_cycles - total_cycles);
		total_weight += (uint64)i * curr_cycles;
		total_cycles += curr_cycles;
	}
	return total_weight;
}

/*--------------------------------------------------------------------*/
static int compare_u32(const void *x, const void *y) {
	uint32 a = *(const uint32 *)x;
	uint32 b = *(const uint32 *)y;
	return (a > b) - (a < b);
}

static int compare_cand_pair(const void *x, const void *y) {
	const cand_pair_t *a = (const cand_pair_t *)x;
	const cand_pair_t *b = (const cand_pair_t *)y;
	if (a->cost != b->cost)
		return (a->cost > b->cost) - (a->cost < b->cost);
	return (a->cid > b->cid) - (a->cid < b->cid);
}

static int compare_relsets(const void *x, const void *y) {
	const relation_set_t *xx = (const relation_set_t *)x;
	const relation_set_t *yy = (const relation_set_t *)y;
	return (int)xx->num_small_ideals - (int)yy->num_small_ideals;
}

/*--------------------------------------------------------------------*/
static void merge_via_spanning_tree(merge_aux_t *aux) {

	/* merge the relation sets in aux using the minimum
	   spanning tree algorithm as described in Cavallar's
	   paper.

	   Minimum spanning trees are an active research area.
	   We use Prim's algorithm to find the spanning tree;
	   it's very easy to implement, and these spanning tree
	   problems are quite small so asymptotic behavior
	   really doesn't matter all that much */

	uint32 i, j;
	uint32 edges[SPANNING_TREE_MAX_RELSETS]
		    [SPANNING_TREE_MAX_RELSETS];
	uint32 vertex[SPANNING_TREE_MAX_RELSETS];
	uint32 v_done;
	uint32 num_relsets = aux->num_relsets;
	relation_set_t *relsets = aux->tmp_relsets;
	relation_set_t *tmp_relsets = aux->tmp_relsets2;

	/* we model the collection of relation sets as a fully
	   connected graph, with one vertex for each relation set
	   and an edge for each possible merge between two relation
	   sets. The objective is to find the (num_relsets-1) edges
	   with minimum weight that connect all num_relsets vertices */

	for (i = 0; i < num_relsets; i++)
		vertex[i] = i;

	/* estimate the cost of merging every relation set
	   with every other */

	for (i = 0; i < num_relsets - 1; i++) {
		for (j = i + 1; j < num_relsets; j++) {
			edges[i][j] = edges[j][i] = estimate_new_weight(
						relsets + i, relsets + j);
		}
	}
	memcpy(tmp_relsets, relsets,
			num_relsets * sizeof(relation_set_t));

	/* start with relation set 0 and add every relation set
	   to the spanning tree in turn */

	for (v_done = 1; v_done < num_relsets; v_done++) {
		uint32 index1 = 0;
		uint32 index2 = 0;
		uint32 weight = (uint32)(-1);

		/* find the pair of relation sets, one in the
		   tree and one not yet added, that has the
		   minimum merge weight */

		for (i = 0; i < v_done; i++) {
			for (j = v_done; j < num_relsets; j++) {
				uint32 curr_weight = edges[vertex[i]]
							  [vertex[j]];
				if (curr_weight < weight) {
					index1 = i;
					index2 = j;
					weight = curr_weight;
				}
			}
		}

		/* do the merge, add the new relation set to the
		   list of those that are in the tree */

		merge_two_relsets(tmp_relsets + vertex[index1],
				  tmp_relsets + vertex[index2],
				  relsets + v_done - 1, aux);

		i = vertex[index2];
		vertex[index2] = vertex[v_done];
		vertex[v_done] = i;
	}

	/* remove the original collection of relation sets */

	for (i = 0; i < num_relsets; i++)
		merge_relset_free(aux->data_pool, tmp_relsets + i);
}

/*--------------------------------------------------------------------*/
static void merge_via_pivot(merge_aux_t *aux) {

	/* a more conventional merge operation for relation
	   sets: find the lightest one and merge it into
	   all the other relation sets */

	uint32 i;
	relation_set_t *relsets = aux->tmp_relsets;
	uint32 num_relsets = aux->num_relsets;
	uint32 weight;
	relation_set_t pivot;
	uint32 pivot_idx;

	/* find the cheapest merge */

	weight = relsets[0].num_small_ideals +
		 relsets[0].num_large_ideals;
	pivot = relsets[0];
	pivot_idx = 0;
	for (i = 1; i < num_relsets; i++) {
		uint32 new_weight = relsets[i].num_small_ideals +
					relsets[i].num_large_ideals;
		if (new_weight < weight) {
			pivot = relsets[i];
			pivot_idx = i;
			weight = new_weight;
		}
	}

	/* squeeze the pivot relation set out of the list */

	relsets[pivot_idx] = relsets[i - 1];

	/* merge with the other relation sets and free the pivot */

	for (i = 0; i < num_relsets - 1; i++) {
		relation_set_t tmp = relsets[i];
		merge_two_relsets(&pivot, &tmp, relsets + i, aux);
		merge_relset_free(aux->data_pool, &tmp);
	}

	merge_relset_free(aux->data_pool, &pivot);
}

/*--------------------------------------------------------------------*/
static void do_merges_core(merge_aux_t *aux) {

	/* main interface for merging an ideal so that it
	   does not appear in a group of relation sets */

	if (aux->num_relsets == 1) {
		/* relation set contains a singleton ideal; delete it */
		merge_relset_free(aux->data_pool, aux->tmp_relsets + 0);
		memset(aux->tmp_relsets + 0, 0, sizeof(relation_set_t));
		return;
	}
	else if (aux->num_relsets >= 3 &&
		 aux->num_relsets <= SPANNING_TREE_MAX_RELSETS) {
		merge_via_spanning_tree(aux);
	}
	else {
		/* use for 2-way merges, and merges that are too large */
		merge_via_pivot(aux);
	}
}

/*--------------------------------------------------------------------*/
#define NUM_CYCLE_BINS 9

static int set_merge_cycle_targets(msieve_obj *obj, uint32 min_cycles,
				uint32 inactive_ideals, uint32 extra_relations,
				uint32 *unmerged_ideals, uint32 *target_cycles) {
	uint64 unmerged = (uint64)min_cycles + inactive_ideals;
	uint64 target = unmerged + extra_relations;
	if (unmerged > UINT32_MAX || target > UINT32_MAX) {
		logprintf(obj, "error: merge cycle target exceeds 32-bit capacity\n");
		return -1;
	}
	*unmerged_ideals = (uint32)unmerged;
	*target_cycles = (uint32)target;
	return 0;
}

/*--------------------------------------------------------------------*/
/* The spare cycles at a pause of the full merge are num_cycles -
   target_cycles. Merging an ideal removes a relation set and the ideal,
   and burying one only moves it between the counts target_cycles adds up,
   so the spare cycles change only when a relation set grows past
   MAX_RELSET_SIZE and is thrown away, one each time. Nothing gives them
   back (beyond an ideal whose relation sets were all thrown away), and
   once a pause finds fewer cycles than the target, the density check
   never runs again.

   So while the target density is ahead, the merge stops at a pause
   whose spare cycles are fewer than MERGE_STOP_STEPS times the most
   any of the last MERGE_LOSS_PAUSES steps used, counting at least one
   (so that a pause with none to spare stops even when no step has lost
   any yet): those cycles still make a matrix, only less dense than
   asked for. */

#define MERGE_STOP_STEPS 4
#define MERGE_LOSS_PAUSES 8

typedef struct {
	uint32 seen;                       /* pauses recorded */
	uint32 last;                       /* spare cycles at the last one */
	uint32 loss[MERGE_LOSS_PAUSES];    /* used by the steps before it */
} merge_spare_t;

static uint32 merge_spare_update(merge_spare_t *s, uint32 spare) {

	uint32 i;
	uint32 worst = 0;

	if (s->seen > 0)
		s->loss[(s->seen - 1) % MERGE_LOSS_PAUSES] =
				s->last > spare ? s->last - spare : 0;
	s->seen++;
	s->last = spare;
	for (i = 0; i < MERGE_LOSS_PAUSES; i++)
		worst = MAX(worst, s->loss[i]);
	return worst;
}

/*--------------------------------------------------------------------*/
/* The end of a merge, once its cycles are compacted into
   merge->relset_array[0, num_cycles): sort them by weight, keep the
   lightest target_cycles, and report on them. Returns nonzero if they
   cannot make a matrix. */

static int32 finish_cycles(msieve_obj *obj, merge_t *merge,
			uint32 num_cycles, uint32 unmerged_ideals,
			uint32 target_cycles) {

	uint32 i;
	relation_set_t *relset_array = merge->relset_array;
	uint64 total_cycle_weight = 0;
	uint32 cycle_bins[NUM_CYCLE_BINS + 2] = {0};
	uint32 max_cycles;

	merge->num_relsets = num_cycles;
	merge->num_ideals = unmerged_ideals;

	logprintf(obj, "found %u cycles, need %u\n",
				num_cycles, target_cycles);

	if (num_cycles < 0.8 * target_cycles) {
		logprintf(obj, "too few cycles, matrix probably "
				"cannot build\n");
		return 1;
	}

	qsort(relset_array, (size_t)num_cycles,
			sizeof(relation_set_t), compare_relsets);

	/* keep only the minimum possible number of
	   the lightest cycles */

	for (i = target_cycles; i < num_cycles; i++) {
		relation_set_t *r = relset_array + i;
		merge_relset_free(merge->data_pool, r);
	}
	num_cycles = MIN(target_cycles, num_cycles);
	merge->num_relsets = num_cycles;
	merge->num_ideals = unmerged_ideals;

	merge->relset_array = relset_array =
			(relation_set_t *)xrealloc(relset_array, num_cycles *
						sizeof(relation_set_t));

	/* print statistics on the final collection of cycles */

	for (i = max_cycles = 0; i < num_cycles; i++) {
		relation_set_t *r = relset_array + i;
		total_cycle_weight += r->num_small_ideals;
		max_cycles = MAX(max_cycles, r->num_relations);

		if (r->num_relations > NUM_CYCLE_BINS)
			cycle_bins[NUM_CYCLE_BINS + 1]++;
		else
			cycle_bins[r->num_relations]++;
	}

	if (num_cycles == 0) {
		logprintf(obj, "error: merge produced no cycles\n");
		return 1;
	}
	merge->avg_cycle_weight = (double)total_cycle_weight / num_cycles;
	merge->max_relations = max_cycles;
	logprintf(obj, "weight of %u cycles is about %" PRIu64
			" (%.2f/cycle)\n",
			num_cycles, total_cycle_weight,
			merge->avg_cycle_weight);
	logprintf(obj, "distribution of cycle lengths:\n");
	for (i = 1; i < NUM_CYCLE_BINS + 1; i++)
		logprintf(obj, "%u relations: %u\n", i, cycle_bins[i]);
	logprintf(obj, "%u+ relations: %u\n", i, cycle_bins[i]);
	logprintf(obj, "heaviest cycle: %u relations\n", max_cycles);
	return 0;
}

/*--------------------------------------------------------------------*/
/* Copy all live relation sets into *out with its own payload pool and
   finish them for an earlier target density. The merge state is not
   changed. */

static int32 save_cycles(msieve_obj *obj, merge_t *merge,
			relation_set_t *relset_array, uint32 num_relsets,
			size_t cur_mem_bytes, uint32 unmerged_ideals,
			uint32 target_cycles, double target_density,
			merge_t *out) {

	uint32 i, j;
	uint32 num_cycles = 0;
	int32 status;

	logprintf(obj, "memory use: %.1f MB\n",
			(double)cur_mem_bytes / 1048576);

	for (i = 0; i < num_relsets; i++) {
		relation_set_t *r = relset_array + i;

		if (r->data != NULL && relation_set_num_active(r) == 0)
			num_cycles++;
	}

	memset(out, 0, sizeof(merge_t));
	out->num_extra_relations = merge->num_extra_relations;
	out->target_density = target_density;
	out->data_pool = merge_mem_pool_create();
	out->relset_array = (relation_set_t *)xmalloc(
				(size_t)MAX(num_cycles, 1) *
				sizeof(relation_set_t));

	for (i = j = 0; i < num_relsets; i++) {
		relation_set_t *r = relset_array + i;
		relation_set_t *new_r;
		uint32 small_total;

		if (r->data == NULL || relation_set_num_active(r) != 0)
			continue;

		small_total = (uint32)r->num_small_ideals +
				r->num_large_ideals;
		if (small_total > UINT16_MAX) {
			logprintf(obj, "error: cycle small-ideal count exceeds 16 bits\n");
			exit(-1);
		}
		new_r = out->relset_array + j++;
		*new_r = *r;
		new_r->num_small_ideals = (uint16)small_total;
		new_r->num_large_ideals = 0;
		new_r->data = merge_relset_alloc(out->data_pool, new_r,
						new_r->num_relations);
		if (new_r->num_relations)
			memcpy(new_r->data, r->data,
				(size_t)new_r->num_relations * sizeof(uint32));
	}
	out->num_relsets = num_cycles;

	status = finish_cycles(obj, out, num_cycles,
				unmerged_ideals, target_cycles);
	if (status != 0)
		filter_free_relsets(out);
	return status;
}

/*--------------------------------------------------------------------*/
/* Execute one single candidate merge (already exclusively owned by the
   calling thread). Returns number of relsets discarded due to
   MAX_RELSET_SIZE. */

static uint32 execute_one_merge(relation_set_t *relset_array,
			const uint32 *Ri, uint32 lo, uint32 hi,
			merge_aux_t *aux) {

	uint32 k;
	uint32 w = hi - lo;
	uint32 discards = 0;

	merge_aux_reserve(aux, w);
	aux->num_relsets = w;

	for (k = 0; k < w; k++) {
		uint32 r_idx = Ri[lo + k];
		aux->tmp_relset_idx[k] = r_idx;
		aux->tmp_relsets[k] = relset_array[r_idx];
		memset(relset_array + r_idx, 0, sizeof(relation_set_t));
	}

	do_merges_core(aux);

	for (k = 0; k + 1 < w; k++) {
		uint32 r_idx = aux->tmp_relset_idx[k];
		relation_set_t *dst = relset_array + r_idx;

		*dst = aux->tmp_relsets[k];
		if (dst->num_relations == 0) {
			discards++;
			continue;
		}
		if (dst->num_relations > MAX_RELSET_SIZE) {
			merge_relset_free(aux->data_pool, dst);
			memset(dst, 0, sizeof(relation_set_t));
			discards++;
			continue;
		}
	}

	return discards;
}

/*--------------------------------------------------------------------*/
/* Recompute ideal_stat_t (exact weight and minimum containing relset
   weight for every ideal) and the cycle weight histogram in parallel. */

static void scan_relsets_stats(relation_set_t *relset_array,
			uint32 num_relsets, ideal_stat_t *istats,
			uint32 num_ideals, uint32 **w_hist_p,
			uint32 *w_hist_len_p, uint32 *R_live_out,
			uint32 *I_live_out, uint32 *has_singleton_out,
			uint32 nthreads) {

	uint32 R_live = 0;
	uint32 I_live = 0;
	uint32 has_singleton = 0;
	uint32 max_w_seen = 0;
	uint32 hist_len = *w_hist_len_p;
	uint32 *w_hist = *w_hist_p;
	uint32 *thread_hists = NULL;
	int64 i;

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
	for (i = 0; i < (int64)num_ideals; i++) {
		istats[i].wt = 0;
		istats[i].min_w = UINT32_MAX;
	}

	memset(w_hist, 0, (size_t)hist_len * sizeof(uint32));
	if (nthreads > 1) {
		thread_hists = (uint32 *)xcalloc((size_t)nthreads * hist_len,
						sizeof(uint32));
	}

#ifdef HAVE_OMP
#pragma omp parallel num_threads(nthreads) reduction(+:R_live) reduction(max:max_w_seen)
#endif
	{
		uint32 tid = 0;
		uint32 *lhist = w_hist;
		int64 r_idx;
#ifdef HAVE_OMP
		tid = (uint32)omp_get_thread_num();
		if (thread_hists != NULL)
			lhist = thread_hists + (size_t)tid * hist_len;
#endif
		(void)tid;

#ifdef HAVE_OMP
#pragma omp for schedule(static)
#endif
		for (r_idx = 0; r_idx < (int64)num_relsets; r_idx++) {
			relation_set_t *r = relset_array + r_idx;
			uint32 w, k, ni;
			const uint32 *ideals;

			if (r->data == NULL)
				continue;

			R_live++;
			w = (uint32)r->num_small_ideals + r->num_large_ideals;
			if (w < hist_len)
				lhist[w]++;
			if (w > max_w_seen)
				max_w_seen = w;

			ideals = r->data + r->num_relations;
			ni = r->num_large_ideals;
			for (k = 0; k < ni; k++) {
				uint32 ideal = ideals[k];
#ifdef HAVE_OMP
#pragma omp atomic update
#endif
				istats[ideal].wt++;
				atomic_min_u32(&istats[ideal].min_w, w);
			}
		}
	}

	if (thread_hists != NULL) {
		uint32 t, b;
		for (t = 0; t < nthreads; t++) {
			const uint32 *lh = thread_hists + (size_t)t * hist_len;
			for (b = 0; b < hist_len; b++)
				w_hist[b] += lh[b];
		}
		free(thread_hists);
	}

	/* In the rare case a cycle exceeded hist_len, grow the histogram
	   and recompute it cleanly so avg_cycle_weight stays exact. */
	if (max_w_seen >= hist_len) {
		uint32 new_len = max_w_seen + 256;
		w_hist = (uint32 *)xrealloc(w_hist,
				(size_t)new_len * sizeof(uint32));
		memset(w_hist, 0, (size_t)new_len * sizeof(uint32));
		*w_hist_p = w_hist;
		*w_hist_len_p = new_len;
		for (i = 0; i < (int64)num_relsets; i++) {
			relation_set_t *r = relset_array + i;
			if (r->data != NULL)
				w_hist[(uint32)r->num_small_ideals +
				       r->num_large_ideals]++;
		}
	}

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static) reduction(+:I_live) reduction(|:has_singleton)
#endif
	for (i = 0; i < (int64)num_ideals; i++) {
		uint32 wt = istats[i].wt;
		if (wt > 0) {
			I_live++;
			if (wt == 1)
				has_singleton = 1;
		}
	}

	*R_live_out = R_live;
	*I_live_out = I_live;
	*has_singleton_out = has_singleton;
}

/*--------------------------------------------------------------------*/
/* Compute current merge memory footprint in O(1) including main and
   per-thread pools, histograms, CSR buffers, and per-thread aux. */

static size_t compute_merge_mem_bytes(const merge_t *merge,
			uint32 num_relsets, uint32 num_ideals,
			uint32 cand_alloc, uint32 Ri_alloc,
			uint32 w_hist_len, uint32 has_thread_chists,
			merge_mem_pool_t *const *tpool,
			const merge_aux_t *taux, uint32 nthreads) {

	size_t pool_bytes = merge_mem_pool_bytes(merge->data_pool);
	size_t aux_bytes = (size_t)nthreads * sizeof(merge_aux_t);
	size_t scratch_bytes;
	uint32 t;

	if (nthreads > 1 && merge->data_pool != NULL && tpool != NULL) {
		for (t = 0; t < nthreads; t++) {
			if (tpool[t] != NULL)
				pool_bytes += merge_mem_pool_bytes(tpool[t]);
		}
	}
	if (taux != NULL) {
		for (t = 0; t < nthreads; t++) {
			aux_bytes += (size_t)taux[t].relsets_alloc *
				(sizeof(relation_set_t) + sizeof(uint32));
		}
	}

	scratch_bytes = (size_t)num_ideals *
				(sizeof(ideal_stat_t) + sizeof(uint32)) +
			(size_t)num_relsets * sizeof(uint8) +
			(size_t)cand_alloc * 5 * sizeof(uint32) +
			(size_t)Ri_alloc * sizeof(uint32) +
			(size_t)w_hist_len * sizeof(uint32) +
			(size_t)COST_HIST_BUCKETS * sizeof(uint32) +
			(has_thread_chists ?
				(size_t)nthreads * COST_HIST_BUCKETS * sizeof(uint32) : 0) +
			aux_bytes;

	return (size_t)num_relsets * sizeof(relation_set_t) +
		pool_bytes + scratch_bytes;
}

/*--------------------------------------------------------------------*/
/* Purge all weight-1 (singleton) ideals and any cascading singletons
   they create. Returns 1 if any relset was deleted, 0 otherwise. */

static int purge_singletons_parallel(relation_set_t *relset_array,
			uint32 num_relsets, ideal_stat_t *istats,
			uint8 *busy_rows, merge_mem_pool_t **tpool,
			uint32 nthreads) {

	int any_ever = 0;
	int has_singleton = 1;

	memset(busy_rows, 0, (size_t)num_relsets * sizeof(uint8));

	while (has_singleton) {
		int any_del = 0;
		int next_singleton = 0;
		int64 i;

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static) reduction(|:any_del)
#endif
		for (i = 0; i < (int64)num_relsets; i++) {
			relation_set_t *r = relset_array + i;
			const uint32 *ideals;
			uint32 k, ni;

			if (r->data == NULL)
				continue;

			ideals = r->data + r->num_relations;
			ni = r->num_large_ideals;
			for (k = 0; k < ni; k++) {
				if (istats[ideals[k]].wt == 1) {
					busy_rows[i] = 1;
					any_del = 1;
					break;
				}
			}
		}

		if (!any_del)
			break;

		any_ever = 1;

#ifdef HAVE_OMP
#pragma omp parallel num_threads(nthreads) reduction(|:next_singleton)
#endif
		{
			uint32 tid = 0;
			merge_mem_pool_t *pool;
			int64 r_idx;
#ifdef HAVE_OMP
			tid = (uint32)omp_get_thread_num();
#endif
			pool = (nthreads > 1) ? tpool[tid] : tpool[0];

#ifdef HAVE_OMP
#pragma omp for schedule(static)
#endif
			for (r_idx = 0; r_idx < (int64)num_relsets; r_idx++) {
				relation_set_t *r;
				const uint32 *ideals;
				uint32 k, ni;

				if (!busy_rows[r_idx])
					continue;
				busy_rows[r_idx] = 0;

				r = relset_array + r_idx;
				ideals = r->data + r->num_relations;
				ni = r->num_large_ideals;
				for (k = 0; k < ni; k++) {
					uint32 nw;
#ifdef HAVE_OMP
#pragma omp atomic capture
#endif
					nw = --istats[ideals[k]].wt;
					if (nw == 1)
						next_singleton = 1;
				}
				merge_relset_free(pool, r);
				memset(r, 0, sizeof(relation_set_t));
			}
		}

		has_singleton = next_singleton;
	}

	return any_ever;
}

/*--------------------------------------------------------------------*/
/* Bury up to bury_target of the heaviest unmerged ideals (wt >= 3) by
   moving them from large to small ideals in all containing relsets.
   Returns the number of ideals buried. */

static uint32 bury_heaviest_ideals(msieve_obj *obj,
			relation_set_t *relset_array, uint32 num_relsets,
			ideal_stat_t *istats, uint32 num_ideals,
			uint32 *bury_flag, uint32 bury_target) {

	uint32 wt_hist[256] = {0};
	uint32 w_thresh = 255;
	uint32 acc = 0;
	uint32 n_buried = 0;
	uint32 overflow = 0;
	int64 i;

	if (bury_target == 0 || num_ideals == 0)
		return 0;

	for (i = 0; i < (int64)num_ideals; i++) {
		uint32 wt = istats[i].wt;
		if (wt >= 3) {
			uint32 b = (wt >= 255) ? 255 : wt;
			wt_hist[b]++;
		}
	}

	for (w_thresh = 255; w_thresh >= 3; w_thresh--) {
		acc += wt_hist[w_thresh];
		if (acc >= bury_target)
			break;
	}
	if (acc == 0)
		return 0;
	if (w_thresh < 3)
		w_thresh = 3;

	/* Mark ideals with wt > w_thresh first (always fit inside bury_target
	   except when w_thresh == 255), then fill up to bury_target from
	   wt == w_thresh. */
	memset(bury_flag, 0, (size_t)num_ideals * sizeof(uint32));
	if (w_thresh < 255) {
		for (i = 0; i < (int64)num_ideals && n_buried < bury_target; i++) {
			if (istats[i].wt > w_thresh) {
				bury_flag[i] = 1;
				istats[i].wt = 0;
				n_buried++;
			}
		}
	}
	for (i = 0; i < (int64)num_ideals && n_buried < bury_target; i++) {
		if ((w_thresh == 255 && istats[i].wt >= 255) ||
		    (w_thresh < 255 && istats[i].wt == w_thresh)) {
			bury_flag[i] = 1;
			istats[i].wt = 0;
			n_buried++;
		}
	}

	if (n_buried == 0)
		return 0;

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static) reduction(|:overflow)
#endif
	for (i = 0; i < (int64)num_relsets; i++) {
		relation_set_t *r = relset_array + i;
		uint32 *ideals;
		uint32 k, out_k, ni, removed;

		if (r->data == NULL || r->num_large_ideals == 0)
			continue;

		ideals = r->data + r->num_relations;
		ni = r->num_large_ideals;
		for (k = out_k = 0; k < ni; k++) {
			uint32 ideal = ideals[k];
			if (!bury_flag[ideal])
				ideals[out_k++] = ideal;
		}
		removed = ni - out_k;
		if (removed > 0) {
			if ((uint32)r->num_small_ideals + removed > UINT16_MAX) {
				overflow = 1;
			}
			else {
				r->num_small_ideals = (uint16)(r->num_small_ideals + removed);
				r->num_large_ideals = (uint16)out_k;
			}
		}
	}

	if (overflow) {
		logprintf(obj, "error: relation-set small-ideal count exceeds 16 bits\n");
		exit(-1);
	}

	return n_buried;
}

/*--------------------------------------------------------------------*/
/* The full merge, for num_targets target densities in increasing order.
   The last one is finished in merge itself; each earlier one is saved
   into early[] when the merge passes it, and *num_early counts those.

   Uses OpenMP batched parallel merging (inspired by Bouillaguet &
   Zimmermann / CADO-NFS): each pass scans live relation sets in
   parallel to compute exact ideal weights and minimum containing
   relset weights, selects the globally cheapest net-fill-in batch of
   candidate ideals, builds a compact transposed CSR for just those
   candidates, sorts them by cost, and merges row-disjoint candidates
   in parallel using per-thread slab pools and scratch buffers. */

static int32 merge_full_core(msieve_obj *obj, merge_t *merge,
			uint32 min_cycles, const double *targets,
			uint32 num_targets, merge_t *early,
			uint32 *num_early) {

	uint32 i;
	relation_set_t *relset_array;
	uint32 num_relsets;
	uint32 num_ideals;
	uint32 num_cycles = 0;
	uint32 target_cycles = 0;
	uint32 unmerged_ideals = 0;
	double avg_cycle_weight = 0.0;
	uint32 next_target = 0;
	int32 status = 0;
	merge_spare_t spare_log;
	uint32 spare, worst_loss;
	uint64 ram_budget;
	uint64 bury_threshold;
	uint32 should_bury = 0;
	uint32 bury_logged = 0;
	uint32 nthreads = 1;
	uint32 t;

	/* Reusable parallel merge structures */
	ideal_stat_t *istats = NULL;
	uint32 *ideal_cid = NULL;
	uint8 *busy_rows = NULL;
	uint32 *w_hist = NULL;
	uint32 w_hist_len = W_HIST_INIT_LEN;
	uint32 *cost_hist = NULL;
	uint32 *thread_chists = NULL;

	uint32 *cand_cost = NULL;
	uint32 *cand_order = NULL;
	uint32 *cand_sel = NULL;
	uint32 *Rp = NULL;
	uint32 *Rpos = NULL;
	uint32 cand_alloc = 0;
	uint32 *Ri = NULL;
	uint32 Ri_alloc = 0;

	uint32 strict_cnt[CAND_CHUNKS];
	uint32 eq_cnt[CAND_CHUNKS];
	uint32 strict_off[CAND_CHUNKS];
	uint32 eq_off[CAND_CHUNKS];
	uint32 eq_take[CAND_CHUNKS];

	merge_mem_pool_t **tpool = NULL;
	merge_aux_t *taux = NULL;

	uint32 last_pass_merges = 0;
	uint32 last_pass_discards = 0;
	size_t cur_mem_bytes = 0;

	memset(&spare_log, 0, sizeof(spare_log));
	*num_early = 0;

#ifdef HAVE_OMP
	nthreads = (uint32)omp_get_max_threads();
	if (nthreads < 1)
		nthreads = 1;
#endif

	logprintf(obj, "commencing full merge (%u threads)\n", nthreads);

	ram_budget = merge->max_mem_bytes ?
			merge->max_mem_bytes : get_avail_ram_size();
	bury_threshold = ram_budget / 2;
	if (ram_budget == 0) {
		should_bury = 1;
		logprintf(obj, "merge RAM budget unknown; "
				"inactive-ideal burying enabled\n");
	}
	else {
		logprintf(obj, "merge bury threshold: %.1f MB "
				"(50%% of %.1f MB budget)\n",
				(double)bury_threshold / 1048576,
				(double)ram_budget / 1048576);
	}

	relset_array = merge->relset_array;
	num_relsets = merge->num_relsets;
	num_ideals = merge->num_ideals;

	/* Clear the active-ideal count bits on all incoming relsets while
	   preserving their high pool-allocation-class bits (merge_pre leaves
	   the low bits untouched if relset_array came from uninitialized
	   memory or a checkpoint). */
	for (i = 0; i < num_relsets; i++) {
		if (relset_array[i].data != NULL)
			relation_set_set_num_active(relset_array + i, 0);
	}

	/* Allocate per-thread pools and scratch aux structs */
	tpool = (merge_mem_pool_t **)xcalloc((size_t)nthreads,
					sizeof(merge_mem_pool_t *));
	taux = (merge_aux_t *)xcalloc((size_t)nthreads, sizeof(merge_aux_t));
	if (nthreads == 1 || merge->data_pool == NULL) {
		for (t = 0; t < nthreads; t++) {
			tpool[t] = merge->data_pool;
			merge_aux_init(&taux[t], tpool[t]);
		}
	}
	else {
		for (t = 0; t < nthreads; t++) {
			tpool[t] = merge_mem_pool_create_sized(
					THREAD_POOL_SLAB_BYTES);
			merge_aux_init(&taux[t], tpool[t]);
		}
	}

	istats = (ideal_stat_t *)xmalloc((size_t)MAX(num_ideals, 1) *
					sizeof(ideal_stat_t));
	ideal_cid = (uint32 *)xmalloc((size_t)MAX(num_ideals, 1) *
					sizeof(uint32));
	busy_rows = (uint8 *)xcalloc((size_t)MAX(num_relsets, 1),
					sizeof(uint8));
	w_hist = (uint32 *)xcalloc((size_t)w_hist_len, sizeof(uint32));
	cost_hist = (uint32 *)xcalloc((size_t)COST_HIST_BUCKETS,
					sizeof(uint32));
	if (nthreads > 1) {
		thread_chists = (uint32 *)xcalloc(
				(size_t)nthreads * COST_HIST_BUCKETS,
				sizeof(uint32));
	}

	while (1) {
		uint32 R_live = 0;
		uint32 I_live = 0;
		uint32 has_singleton = 0;
		uint32 total_eligible = 0;
		uint32 min_cost_global = UINT32_MAX;
		uint32 target_batch, cand_goal, max_cand;
		uint32 cbound, limit;
		uint32 total_strict = 0;
		uint32 total_eq_taken = 0;
		uint32 n_cand = 0;
		uint32 n_sel = 0;
		uint64 total_csr = 0;
		uint64 risk_budget = UINT64_MAX;
		uint32 pass_discards = 0;
		double dist = 100.0;
		int64 j;

		/* Step 1: Scan live relsets for ideal weights, min_w, and
		   cycle weight histogram. */
		scan_relsets_stats(relset_array, num_relsets,
				istats, num_ideals, &w_hist, &w_hist_len,
				&R_live, &I_live, &has_singleton, nthreads);

		/* Step 2: Purge any weight-1 singletons (and cascades) before
		   evaluating cycle counts or saving cycles. */
		if (has_singleton) {
			if (purge_singletons_parallel(relset_array, num_relsets,
					istats, busy_rows, tpool, nthreads)) {
				scan_relsets_stats(relset_array, num_relsets,
						istats, num_ideals,
						&w_hist, &w_hist_len,
						&R_live, &I_live,
						&has_singleton, nthreads);
			}
		}

		/* Step 3: Check cycle targets, density thresholds, and
		   unreachable-target spare-cycle safeguard. */
		if (set_merge_cycle_targets(obj, min_cycles, I_live,
				merge->num_extra_relations, &unmerged_ideals,
				&target_cycles) != 0) {
			status = 1;
			goto clean_up;
		}

		if (target_cycles > 0 && R_live >= target_cycles) {
			avg_cycle_weight = (double)get_hist_weight(
					w_hist, w_hist_len, target_cycles) /
					target_cycles;

			while (next_target + 1 < num_targets &&
			       avg_cycle_weight >= targets[next_target]) {
				cur_mem_bytes = compute_merge_mem_bytes(merge,
						num_relsets, num_ideals,
						cand_alloc, Ri_alloc,
						w_hist_len,
						thread_chists != NULL,
						tpool, taux, nthreads);
				logprintf(obj, "saving cycles for target "
					"density %.0f\n",
					targets[next_target]);
				if (save_cycles(obj, merge, relset_array,
						num_relsets, cur_mem_bytes,
						unmerged_ideals,
						target_cycles,
						targets[next_target],
						early + next_target) != 0) {
					status = 1;
					goto clean_up;
				}
				*num_early = ++next_target;
			}
			if (avg_cycle_weight >= targets[next_target])
				break;

			spare = R_live - target_cycles;
			worst_loss = merge_spare_update(&spare_log, spare);
			if ((uint64)spare < (uint64)MERGE_STOP_STEPS *
					MAX(worst_loss, 1)) {
				logprintf(obj, "target density %.0f is out "
					"of reach: %u spare cycles left, and "
					"a merge step used up to %u; stopping "
					"at density %.2f\n",
					targets[next_target], spare,
					worst_loss, avg_cycle_weight);
				break;
			}

			dist = targets[next_target] - avg_cycle_weight;
		}

		/* Step 4: Memory safeguard -- bury heaviest unmerged ideals
		   when memory reaches the RAM budget (or budget unknown). */
		cur_mem_bytes = compute_merge_mem_bytes(merge,
				num_relsets, num_ideals,
				cand_alloc, Ri_alloc, w_hist_len,
				thread_chists != NULL,
				tpool, taux, nthreads);
		if (ram_budget == 0 || merge->data_pool == NULL) {
			should_bury = 1;
		}
		else {
			should_bury = (cur_mem_bytes >= bury_threshold);
			if (should_bury && !bury_logged) {
				logprintf(obj, "merge memory %.1f MB reached "
					"bury threshold %.1f MB; enabling "
					"inactive-ideal burying\n",
					(double)cur_mem_bytes / 1048576,
					(double)bury_threshold / 1048576);
				bury_logged = 1;
			}
		}

		if (should_bury && I_live > 100) {
			uint32 bury_target = MAX((uint32)500,
						last_pass_merges / 4);
			if (bury_target > I_live / 10)
				bury_target = I_live / 10;
			if (bury_target > 0) {
				uint32 n_buried = bury_heaviest_ideals(obj,
						relset_array, num_relsets,
						istats, num_ideals,
						ideal_cid, bury_target);
				min_cycles += n_buried;
				I_live -= n_buried;
			}
		}

		/* Step 5: Compute exact net-fill-in cost histogram across
		   all eligible ideals (wt >= 2) in parallel. */
		memset(cost_hist, 0,
			(size_t)COST_HIST_BUCKETS * sizeof(uint32));
		if (thread_chists != NULL) {
			memset(thread_chists, 0,
				(size_t)nthreads * COST_HIST_BUCKETS *
				sizeof(uint32));
		}

#ifdef HAVE_OMP
#pragma omp parallel num_threads(nthreads) reduction(+:total_eligible) reduction(min:min_cost_global)
#endif
		{
			uint32 tid = 0;
			uint32 *lchist = cost_hist;
			int64 jj;
#ifdef HAVE_OMP
			tid = (uint32)omp_get_thread_num();
			if (thread_chists != NULL)
				lchist = thread_chists +
					(size_t)tid * COST_HIST_BUCKETS;
#endif
			(void)tid;

#ifdef HAVE_OMP
#pragma omp for schedule(static)
#endif
			for (jj = 0; jj < (int64)num_ideals; jj++) {
				uint32 wt = istats[jj].wt;
				uint32 c, b;

				if (wt < 2)
					continue;
				total_eligible++;
				c = compute_ideal_cost(wt, istats[jj].min_w);
				if (c < min_cost_global)
					min_cost_global = c;
				b = (c >= COST_HIST_BUCKETS - 1) ?
					(COST_HIST_BUCKETS - 1) : c;
				lchist[b]++;
			}
		}

		if (total_eligible == 0)
			break;

		if (thread_chists != NULL) {
			uint32 b;
			for (t = 0; t < nthreads; t++) {
				const uint32 *lc = thread_chists +
					(size_t)t * COST_HIST_BUCKETS;
				for (b = 0; b < COST_HIST_BUCKETS; b++)
					cost_hist[b] += lc[b];
			}
		}

		/* Choose target batch size: moderate passes when far from
		   target density, fine-grained near target boundaries. Protect
		   merge_spare_update via two exact guards:
		   1. In Step 7, track batch_risk (upper bound on MAX_RELSET_SIZE
		      overflows for the specific candidates selected) <= cur_spare/4,
		      so unrelated heavy tail relsets never throttle safe passes.
		   2. If the previous pass observed discards (overflows or empty
		      cancellations), cap batch size proportionally to the observed
		      discard rate so expected discards stay <= cur_spare/16. */
		if (dist > 15.0)
			target_batch = MAX((uint32)4096, R_live / 100);
		else if (dist > 5.0)
			target_batch = MAX((uint32)2000, R_live / 300);
		else
			target_batch = MAX((uint32)1000, R_live / 800);

		{
			uint32 spare_cap = UINT32_MAX;

			if (target_cycles > 0 && R_live >= target_cycles) {
				uint32 cur_spare = R_live - target_cycles;
				risk_budget = cur_spare / 4;
				if (last_pass_discards > 0 && last_pass_merges > 0) {
					uint64 rate_cap = ((uint64)cur_spare *
						(uint64)last_pass_merges) /
						((uint64)16 * (uint64)last_pass_discards);
					if (rate_cap < 64)
						rate_cap = 64;
					if (rate_cap < spare_cap)
						spare_cap = (uint32)rate_cap;
				}
				if (target_batch > spare_cap)
					target_batch = spare_cap;
			}

			/* Pick cost threshold cbound and candidate cap max_cand */
			if (cost_hist[1] > 0) {
				/* Weight-2 merges strictly reduce total weight by 2 */
				cbound = 1;
				if (dist > 15.0) {
					limit = MIN(cost_hist[1],
							MAX((uint32)16384, R_live / 4));
					if (limit > spare_cap)
						limit = spare_cap;
					max_cand = MIN(cost_hist[1],
							MAX(limit, (uint32)4096));
				}
				else {
					limit = target_batch;
					max_cand = MIN(cost_hist[1],
							MAX(target_batch * 2,
							    (uint32)4096));
				}
			}
			else {
				uint32 c;
				uint32 acc = 0;

				cand_goal = MAX(target_batch * 3, (uint32)8192);
				if (cand_goal > MAX((uint32)16384, R_live / 4))
					cand_goal = MAX((uint32)16384, R_live / 4);
				if (cand_goal > total_eligible)
					cand_goal = total_eligible;
				limit = target_batch;

				if (min_cost_global < COST_HIST_BUCKETS - 1) {
					uint32 cbound_cap = min_cost_global +
						MAX((uint32)2, min_cost_global / 8);
					uint32 min_acc = MAX((uint32)2048,
							target_batch / 2);
					cbound = COST_HIST_BUCKETS - 2;
					for (c = 1; c < COST_HIST_BUCKETS - 1; c++) {
						acc += cost_hist[c];
						if (acc >= cand_goal ||
						    (c >= cbound_cap && acc >= min_acc)) {
							cbound = c;
							break;
						}
					}
					max_cand = MIN(acc, cand_goal + 4096);
				}
				else {
					/* All remaining ideals have cost >= COST_HIST_BUCKETS - 1.
					   Expand cbound geometrically from min_cost_global until
					   enough candidates are covered. */
					uint64 delta = MAX((uint64)16,
							(uint64)min_cost_global / 8);
					cbound = UINT32_MAX;
					while (1) {
						uint64 try_bound = (uint64)min_cost_global + delta;
						uint32 cnt = 0;
						uint32 bnd = (try_bound >= UINT32_MAX) ?
								UINT32_MAX : (uint32)try_bound;
#ifdef HAVE_OMP
#pragma omp parallel for schedule(static) reduction(+:cnt)
#endif
						for (j = 0; j < (int64)num_ideals; j++) {
							uint32 wt = istats[j].wt;
							if (wt >= 2 &&
							    compute_ideal_cost(wt, istats[j].min_w) <= bnd)
								cnt++;
						}
						cbound = bnd;
						if (cnt >= cand_goal || bnd == UINT32_MAX) {
							max_cand = MIN(cnt, cand_goal + 4096);
							break;
						}
						delta *= 2;
					}
				}
			}
		}

		/* Collect candidate ideals deterministically across a fixed
		   number of static chunks (CAND_CHUNKS) so the exact same
		   candidate set and order are produced regardless of thread
		   count or dynamic OpenMP team resizing. */
		memset(strict_cnt, 0, sizeof(strict_cnt));
		memset(eq_cnt, 0, sizeof(eq_cnt));
#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (j = 0; j < (int64)CAND_CHUNKS; j++) {
			uint32 lo_id = (uint32)(((uint64)num_ideals * (uint64)j) / CAND_CHUNKS);
			uint32 hi_id = (uint32)(((uint64)num_ideals * (uint64)(j + 1)) / CAND_CHUNKS);
			uint32 id, sc = 0, ec = 0;

			for (id = lo_id; id < hi_id; id++) {
				uint32 wt = istats[id].wt;
				uint32 c;
				if (wt < 2)
					continue;
				c = compute_ideal_cost(wt, istats[id].min_w);
				if (c < cbound)
					sc++;
				else if (c == cbound)
					ec++;
			}
			strict_cnt[j] = sc;
			eq_cnt[j] = ec;
		}

		total_strict = 0;
		for (i = 0; i < CAND_CHUNKS; i++) {
			strict_off[i] = total_strict;
			total_strict += strict_cnt[i];
		}

		{
			uint32 eq_budget = (max_cand > total_strict) ?
					(max_cand - total_strict) : 0;
			total_eq_taken = 0;
			for (i = 0; i < CAND_CHUNKS; i++) {
				uint32 take = MIN(eq_cnt[i],
						eq_budget - total_eq_taken);
				eq_take[i] = take;
				eq_off[i] = total_strict + total_eq_taken;
				total_eq_taken += take;
			}
		}

		n_cand = total_strict + total_eq_taken;
		if (n_cand == 0)
			break;

		if (n_cand > cand_alloc) {
			uint32 new_alloc = MAX(n_cand, cand_alloc + cand_alloc / 2 + 1024);
			cand_cost = (uint32 *)xrealloc(cand_cost,
					(size_t)new_alloc * sizeof(uint32));
			cand_order = (uint32 *)xrealloc(cand_order,
					(size_t)new_alloc * sizeof(uint32));
			cand_sel = (uint32 *)xrealloc(cand_sel,
					(size_t)new_alloc * sizeof(uint32));
			Rp = (uint32 *)xrealloc(Rp,
					(size_t)(new_alloc + 1) * sizeof(uint32));
			Rpos = (uint32 *)xrealloc(Rpos,
					(size_t)(new_alloc + 1) * sizeof(uint32));
			cand_alloc = new_alloc;
		}

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (j = 0; j < (int64)CAND_CHUNKS; j++) {
			uint32 lo_id = (uint32)(((uint64)num_ideals * (uint64)j) / CAND_CHUNKS);
			uint32 hi_id = (uint32)(((uint64)num_ideals * (uint64)(j + 1)) / CAND_CHUNKS);
			uint32 s_pos = strict_off[j];
			uint32 e_pos = eq_off[j];
			uint32 e_rem = eq_take[j];
			uint32 id;

			for (id = lo_id; id < hi_id; id++) {
				uint32 wt = istats[id].wt;
				uint32 c, cid;

				ideal_cid[id] = UINT32_MAX;
				if (wt < 2)
					continue;
				c = compute_ideal_cost(wt, istats[id].min_w);
				if (c < cbound) {
					cid = s_pos++;
					ideal_cid[id] = cid;
					cand_cost[cid] = c;
					Rp[cid] = wt;
				}
				else if (c == cbound && e_rem > 0) {
					cid = e_pos++;
					e_rem--;
					ideal_cid[id] = cid;
					cand_cost[cid] = c;
					Rp[cid] = wt;
				}
			}
		}

		/* Step 6: Build compact transposed CSR (Rp, Ri) for ONLY the
		   n_cand selected ideals. */
		total_csr = 0;
		for (i = 0; i < n_cand; i++) {
			uint32 w = Rp[i];
			Rp[i] = Rpos[i] = (uint32)total_csr;
			total_csr += w;
		}
		if (total_csr > UINT32_MAX) {
			logprintf(obj, "error: merge candidate CSR exceeds 32-bit index range\n");
			status = 1;
			goto clean_up;
		}
		Rp[n_cand] = (uint32)total_csr;

		if (total_csr > Ri_alloc) {
			uint64 grown = MAX(total_csr,
					(uint64)Ri_alloc + Ri_alloc / 2 + 4096);
			if (grown > UINT32_MAX)
				grown = UINT32_MAX;
			Ri = (uint32 *)xrealloc(Ri,
					(size_t)grown * sizeof(uint32));
			Ri_alloc = (uint32)grown;
		}

#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (j = 0; j < (int64)num_relsets; j++) {
			relation_set_t *r = relset_array + j;
			const uint32 *ideals;
			uint32 k, ni;

			if (r->data == NULL)
				continue;

			ideals = r->data + r->num_relations;
			ni = r->num_large_ideals;
			for (k = 0; k < ni; k++) {
				uint32 cid = ideal_cid[ideals[k]];
				if (cid != UINT32_MAX) {
					uint32 pos;
#ifdef HAVE_OMP
#pragma omp atomic capture
#endif
					pos = Rpos[cid]++;
					Ri[pos] = (uint32)j;
				}
			}
		}

		/* Canonicalize each candidate's row slice in ascending order
		   so merge tie-breaking and duplicate-row checks are exact
		   and independent of thread interleaving. */
#ifdef HAVE_OMP
#pragma omp parallel for schedule(static)
#endif
		for (j = 0; j < (int64)n_cand; j++) {
			uint32 lo = Rp[j];
			uint32 hi = Rp[j + 1];
			uint32 w = hi - lo;

			if (w == 2) {
				if (Ri[lo] > Ri[lo + 1]) {
					uint32 tmp = Ri[lo];
					Ri[lo] = Ri[lo + 1];
					Ri[lo + 1] = tmp;
				}
			}
			else if (w <= 64) {
				uint32 a, b;
				for (a = lo + 1; a < hi; a++) {
					uint32 v = Ri[a];
					b = a;
					while (b > lo && Ri[b - 1] > v) {
						Ri[b] = Ri[b - 1];
						b--;
					}
					Ri[b] = v;
				}
			}
			else {
				qsort(Ri + lo, (size_t)w, sizeof(uint32),
					compare_u32);
			}
		}

		/* Sort candidates by increasing cost into cand_order[0..n_cand-1].
		   Entries [total_strict .. n_cand - 1] already all have cost == cbound. */
		if (cbound < COST_HIST_BUCKETS - 1) {
			uint32 c;
			uint32 b_off[COST_HIST_BUCKETS];
			uint32 off = 0;

			for (c = 0; c < cbound; c++) {
				b_off[c] = off;
				off += cost_hist[c];
			}
			for (i = 0; i < total_strict; i++) {
				uint32 c_val = cand_cost[i];
				cand_order[b_off[c_val]++] = i;
			}
			for (i = total_strict; i < n_cand; i++)
				cand_order[i] = i;
		}
		else {
			cand_pair_t *pairs = (cand_pair_t *)xmalloc(
					(size_t)total_strict * sizeof(cand_pair_t));
			for (i = 0; i < total_strict; i++) {
				pairs[i].cost = cand_cost[i];
				pairs[i].cid = i;
			}
			qsort(pairs, (size_t)total_strict, sizeof(cand_pair_t),
				compare_cand_pair);
			for (i = 0; i < total_strict; i++)
				cand_order[i] = pairs[i].cid;
			for (i = total_strict; i < n_cand; i++)
				cand_order[i] = i;
			free(pairs);
		}

		/* Step 7: Deterministically select a maximal row-disjoint
		   independent set of up to limit candidates in strict
		   cost order (rejecting any slice with a duplicate row, and
		   stopping once cumulative MAX_RELSET_SIZE overflow risk
		   would exceed risk_budget = cur_spare / 4), then execute
		   all selected merges lock-free in parallel. */
		n_sel = 0;
		{
			uint64 batch_risk = 0;

			for (i = 0; i < n_cand && n_sel < limit; i++) {
				uint32 cid = cand_order[i];
				uint32 lo = Rp[cid];
				uint32 hi = Rp[cid + 1];
				uint32 k;
				int ok = 1;

				for (k = lo; k < hi; k++) {
					uint32 r_idx = Ri[k];
					if (busy_rows[r_idx] ||
					    (k > lo && r_idx == Ri[k - 1])) {
						ok = 0;
						break;
					}
				}
				if (!ok)
					continue;

				if (risk_budget != UINT64_MAX) {
					uint32 w = hi - lo;
					uint32 cand_risk = 0;

					if (w == 2 || w > SPANNING_TREE_MAX_RELSETS) {
						/* merge_via_pivot picks the pivot with minimum
						   total ideal weight (num_small + num_large)
						   and merges it with each other relset. Only
						   pairs with pivot_r + nr > MAX_RELSET_SIZE
						   can overflow. */
						uint32 min_wt = UINT32_MAX;
						uint32 pivot_k = lo;
						uint32 pivot_r = 0;

						for (k = lo; k < hi; k++) {
							const relation_set_t *rk =
								relset_array + Ri[k];
							uint32 wt = (uint32)rk->num_small_ideals +
								    rk->num_large_ideals;
							if (wt < min_wt) {
								min_wt = wt;
								pivot_k = k;
								pivot_r = rk->num_relations;
							}
						}
						for (k = lo; k < hi; k++) {
							if (k != pivot_k &&
							    pivot_r + relset_array[Ri[k]].num_relations > MAX_RELSET_SIZE)
								cand_risk++;
						}
					}
					else {
						/* merge_via_spanning_tree forms a tree on w
						   vertices; any overflowing edge (u, v) has
						   nr(u) + max_r1 > MAX_RELSET_SIZE and
						   nr(v) + max_r1 > MAX_RELSET_SIZE, so at most
						   |S| - 1 tree edges can lie inside S. */
						uint32 max_r1 = 0, max_r2 = 0;

						for (k = lo; k < hi; k++) {
							uint32 nr = relset_array[Ri[k]].num_relations;
							if (nr >= max_r1) {
								max_r2 = max_r1;
								max_r1 = nr;
							}
							else if (nr > max_r2) {
								max_r2 = nr;
							}
						}
						if (max_r1 + max_r2 > MAX_RELSET_SIZE) {
							uint32 n_over = 0;
							for (k = lo; k < hi; k++) {
								if (relset_array[Ri[k]].num_relations +
								    max_r1 > MAX_RELSET_SIZE)
									n_over++;
							}
							cand_risk = (n_over >= 2) ?
									(n_over - 1) : 0;
						}
					}

					if (cand_risk > 0) {
						if (batch_risk + cand_risk > risk_budget &&
						    n_sel > 0)
							break;
						batch_risk += cand_risk;
					}
				}

				for (k = lo; k < hi; k++)
					busy_rows[Ri[k]] = 1;
				cand_sel[n_sel++] = cid;
			}
		}

		if (n_sel == 0)
			break;

#ifdef HAVE_OMP
#pragma omp parallel num_threads(nthreads) reduction(+:pass_discards)
#endif
		{
			uint32 tid = 0;
			merge_aux_t *aux;
			int64 s;
#ifdef HAVE_OMP
			tid = (uint32)omp_get_thread_num();
#endif
			aux = &taux[tid];

#ifdef HAVE_OMP
#pragma omp for schedule(dynamic, 32)
#endif
			for (s = 0; s < (int64)n_sel; s++) {
				uint32 cid = cand_sel[s];
				pass_discards += execute_one_merge(
						relset_array, Ri,
						Rp[cid], Rp[cid + 1], aux);
			}
		}

		for (i = 0; i < n_sel; i++) {
			uint32 cid = cand_sel[i];
			uint32 k;
			for (k = Rp[cid]; k < Rp[cid + 1]; k++)
				busy_rows[Ri[k]] = 0;
		}

		last_pass_merges = n_sel;
		last_pass_discards = pass_discards;
	}

	/* Absorb per-thread pools back into merge->data_pool before
	   final compaction and finish_cycles. */
	if (nthreads > 1 && merge->data_pool != NULL) {
		for (t = 0; t < nthreads; t++) {
			merge_mem_pool_absorb(merge->data_pool, tpool[t]);
			tpool[t] = NULL;
		}
	}

	cur_mem_bytes = compute_merge_mem_bytes(merge,
			num_relsets, num_ideals,
			cand_alloc, Ri_alloc, w_hist_len,
			thread_chists != NULL,
			tpool, taux, nthreads);

	/* If the merge ran out of ideals to merge or stopped short
	   of its target, a separate merge for each target not yet
	   reached would have ended in this same state. */
	while (next_target + 1 < num_targets) {
		logprintf(obj, "saving cycles for target density %.0f\n",
				targets[next_target]);
		if (save_cycles(obj, merge, relset_array, num_relsets,
				cur_mem_bytes, unmerged_ideals, target_cycles,
				targets[next_target],
				early + next_target) != 0) {
			status = 1;
			goto clean_up;
		}
		*num_early = ++next_target;
	}
	if (num_targets > 1)
		logprintf(obj, "finishing cycles for target density %.0f\n",
				targets[next_target]);

	logprintf(obj, "memory use: %.1f MB\n",
			(double)cur_mem_bytes / 1048576);

	for (i = num_cycles = 0; i < num_relsets; i++) {
		relation_set_t *r = relset_array + i;

		if (r->data != NULL && relation_set_num_active(r) == 0) {
			relation_set_t *new_r = relset_array + num_cycles++;
			uint32 old_words = r->num_relations + r->num_large_ideals;
			uint32 small_total = (uint32)r->num_small_ideals +
					r->num_large_ideals;
			if (small_total > UINT16_MAX) {
				logprintf(obj, "error: cycle small-ideal count exceeds 16 bits\n");
				exit(-1);
			}
			*new_r = *r;
			new_r->num_small_ideals = (uint16)small_total;
			new_r->num_large_ideals = 0;
			new_r->data = merge_relset_realloc(merge->data_pool,
							new_r, old_words,
							new_r->num_relations);
			if (new_r != r)
				r->data = NULL;
		}
		else {
			merge_relset_free(merge->data_pool, r);
		}
	}

	/* From this point onward only the compacted prefix owns payloads.
	   Record that immediately so failure cleanup cannot revisit stale
	   relation-set structures beyond num_cycles. */
	merge->num_relsets = num_cycles;
	merge->num_ideals = unmerged_ideals;

	status = finish_cycles(obj, merge, num_cycles,
				unmerged_ideals, target_cycles);

clean_up:
	if (tpool != NULL && nthreads > 1 && merge->data_pool != NULL) {
		for (t = 0; t < nthreads; t++) {
			if (tpool[t] != NULL) {
				merge_mem_pool_absorb(merge->data_pool,
							tpool[t]);
				tpool[t] = NULL;
			}
		}
	}
	if (taux != NULL) {
		for (t = 0; t < nthreads; t++)
			merge_aux_free(&taux[t]);
		free(taux);
	}
	free(tpool);
	free(cand_cost);
	free(cand_order);
	free(cand_sel);
	free(Rp);
	free(Rpos);
	free(Ri);
	free(thread_chists);
	free(cost_hist);
	free(w_hist);
	free(busy_rows);
	free(ideal_cid);
	free(istats);
	return status;
}

/*--------------------------------------------------------------------*/
int32 filter_merge_full(msieve_obj *obj, merge_t *merge, uint32 min_cycles) {

	uint32 num_early;

	return merge_full_core(obj, merge, min_cycles,
				&merge->target_density, 1, NULL, &num_early);
}

/*--------------------------------------------------------------------*/
int32 filter_merge_full_multi(msieve_obj *obj, merge_t *merge,
			uint32 min_cycles, const double *targets,
			uint32 num_targets, merge_t *early,
			uint32 *num_early) {

	uint32 i;

	if (num_targets == 0) {
		logprintf(obj, "error: no target densities to merge for\n");
		exit(-1);
	}
	for (i = 1; i < num_targets; i++) {
		if (targets[i] < targets[i - 1]) {
			logprintf(obj, "error: target densities must be "
					"in increasing order\n");
			exit(-1);
		}
	}
	merge->target_density = targets[num_targets - 1];
	return merge_full_core(obj, merge, min_cycles, targets,
				num_targets, early, num_early);
}
