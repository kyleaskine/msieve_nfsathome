# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

Standard build (no GPU):
```bash
make all
```

With CUDA (replace `90` with your GPU's compute capability, e.g. `86`, `89`):
```bash
export LIBRARY_PATH=/usr/lib/wsl/lib:$LIBRARY_PATH   # WSL2 only — needed at link time
make all CUDA=90
```

Other useful flags: `OMP=1` (default on), `MPI=1`, `ECM=1`, `VBITS=64` (default).

CUDA builds on Linux produce one self-contained binary: the CUB sort/SpMV engines are linked in and the stage-1 and Lanczos kernels are embedded (fatbin plus PTX fallback), so no `.ptx`, `.fatbin` or `cub/*.so` files are needed at runtime. `CUDA_ARCHS="86 120"` embeds several architectures (oldest first; `CUDA_PTX_ARCH` defaults to the first); `CUDA=cc` still builds one. Plain `CUDA=1` builds whichever of 80/86/89/90/120 the installed nvcc supports, plus PTX for compute_80 and for the oldest architecture nvcc supports from sm_60 up. `CUDA_SINGLE_BINARY=0` restores the old external-file layout (the `WIN=1` default). Changing `VBITS` or the architectures rebuilds the GPU objects (via the `cub/.build_config` stamp), but not the host C objects, so `make clean` when switching VBITS.

Clean: `make clean`

The GPU storage experiments have targeted checks in `tools/test_spmv_packed.cu`
(independent CPU oracle for all CSR formats and both products) and
`tools/test_lanczos_packed.py` (isolated synthetic full solves, dependency
verification, and old/new checkpoint interoperability). The integration test
creates its own input and polynomial, passes explicit `-i`/`-nf`, and uses
completed periodic checkpoints instead of stopping at a progress message.
`tools/test_bench_la.py` checks executable selection with fake programs and
does not access the GPU. `tools/test_tune_la.py` checks the tune's decisions
(`tools/tune_report.py`) and msieve's reader for their output on hand-made results and runs `tools/tune_la.sh` on
tiny matrices with a fake msieve and nvidia-smi (no GPU, about two minutes).
`tools/test_lanczos_interrupt.py` checks that a stop
signal right after the start or a `-ncr` restart defers to a valid check and
checkpoint, and that `-nc3` is skipped after an interrupted solve (CPU builds,
synthetic job). `tools/test_ntt_engine.cu` verifies the CUDA NTT engine
(`cub/ntt_engine.cu`) bit-for-bit against GMP for big-integer and signed
polynomial multiplication (including power-of-2 boundaries, low-VRAM streaming,
and optional 1.92B-bit `--huge --bench` tests). Build/run instructions
are in those files. Actual NFS factorizations remain the end-to-end validation;
Greg gates filtering changes on a byte-identical msieve.dat.cyc
and msieve.dat.mat for the small and medium jobs under c:/dev/numbers on his
machine.

## Running

The binary is `./msieve`. Key NFS phase flags:
- `-nc1` — filtering (relation filtering → produces `.cyc`)
- `-nc2` — linear algebra (matrix build + Lanczos solver → produces `.dep`)
- `-nc3` — square root (uses `.dep` to find factors)
- `-nc` — all three phases in sequence
- `-ncr` — restart Lanczos from checkpoint (`.chk` file)
- `-t X` — use X threads for linear algebra
- `-g X` — select GPU index X

SIGINT/SIGTERM during Lanczos runs the integrity check and writes a checkpoint. In non-MPI builds both wait until the check vector is more than three iterations old (after the start, a `-ncr` restart, or the last periodic check), so a stop can take a few extra iterations; MPI builds stop at once without a checkpoint. With `-nc3` after linear algebra on the same command line, the square root only runs if that solve wrote dependencies; an interrupted, failed or `only_matbuild` run skips it (builds before 2026-10-08 went on with whatever `msieve.dat.dep` existed).

NFS options are passed as a quoted string:
```
./msieve -nc1 "target_density=80,100,120"
./msieve -nc2 "all_matbuild=1"
./msieve -nc2 "select_density=100"
```

### Setup helper script

`setup_job.sh` prepares a working directory from downloaded NFS@Home job files: it takes the one `NAME.fb` (stopping if there are several), renames it and `NAME.ini` to `msieve.fb` and `worktodo.ini`, writes NAME to `jobname.txt`, and decompresses `NAME.dat.gz` into `msieve.dat` (falling back to the only other `.gz` or `.ini` if the names differ). It stops if `msieve.dat` is already there, or `NAME.dat.gz.part` (an unfinished download), and never takes another `*.dat.gz` as the fallback (other jobs keep theirs). It renames nothing until the relations have decompressed, so a failure leaves the directory as it was. Since 2026-12-02 it keeps `NAME.dat.gz` under that name (msieve refuses to run with both `msieve.dat` and `msieve.dat.gz`) and records in `msieve.dat.from` how many of its bytes `msieve.dat` holds; delete the `.gz` when the job is done.

`download.sh [-q QUEUE] NAME` fetches those files (`NAME.fb`, `NAME.ini`, `NAME.dat.gz`) through the NFS@Home queue API (https://escatter11.fullerton.edu/nfs/queue_api.md), looking the name up in every queue unless `-q` is given. The relations go to `NAME.dat.gz.part` until complete, and sizes are checked against the server's. Downloads run at ~5 MB/s (about an hour per 20 GB). If a connection closes partway, the script resumes from where it stopped, as long as each try gets further; until the server switched to X-Sendfile late on 2026-12-01, it closed every download after 2-3 minutes (0.7-0.8 GB), and a 4-minute stream afterwards was not cut. Rerun it after an interruption; against a server that cannot resume it starts over. A download that ends partway through a gzip member (the server was adding one as it was sent) stays `.part` until a rerun fetches the rest, and a `.part` bigger than the server's size is never deleted automatically. The server's relations file only grows at its end, one gzip member at a time, so `download.sh -u NAME` in a set-up directory fetches just the bytes past the kept `NAME.dat.gz` and appends them, decompressed, to `msieve.dat` (3 s for 3.2 MB and 53K relations, instead of an hour for the whole file). First it checks that the server's file has the copy's last 4 KiB and starts a gzip member where the copy ends. The new bytes go to `NAME.dat.gz.tail-SIZE` (sparse, with nothing before the copy's SIZE), and are appended to the copy only once they decompress, so an interrupted `-u` never touches the copy and a rerun resumes the tail. It changes `msieve.dat` only if `msieve.dat.from` names that `.gz`, never while an `msieve*` runs in that directory or anything has `msieve.dat` open (checked again just before appending; rerun it after), and puts `msieve.dat` back if the append fails. `report_job.sh` uploads the log through the same API, which also sets the number's pastebin field (status pages link it). If the number already has a log, it links that one instead (`-r` uploads a replacement), and `-t` checks the key. It also marks the number COMPLETED with postprocessor `NAME: p58 * p67 * p108` (NAME from its postprocessor field or `-p`), once the log is linked and only when every factor in the log is prime, and leaves a number that is already COMPLETED (say, by hand) as it is; nothing is left to do on the status page. That is the default since 2026-12-03: `-s` leaves the status alone, `-c` is still accepted, and `-n` or `-u` never change the status. Both source `nfs_api.sh`, which reads the key from `~/.config/nfsq/key` (mode 600) and needs curl and python3.

### LA benchmark script

`bench_la.sh` times Lanczos on a prebuilt matrix: `./bench_la.sh -d 90 -a "single_copy=1"` runs `-nc2 "skip_matbuild=1 ..."` on `msieve.dat.mat.90` in its own `bench/<name>-<stamp>/` directory (symlinks to the matrix, so the real job files are never written), measures dims/sec after warmup, stops msieve with SIGTERM (which runs the Lanczos integrity check) and appends a row to `bench/results.tsv`. `-F` instead lets the solve finish and runs `-nc3` in the same directory.

`-b PATH` selects a saved executable for A/B runs, resolving a bare name in
the current directory. Each run records its absolute path and SHA-256 in
`executable.txt`, plus `binary_path` in the TSV. `-k` retains benchmark
checkpoints for restart validation. The summary reports actual matrix MiB and
upload calls per iteration when the executable supplies transfer counters.
Do not edit the script during a running benchmark: Bash can reread it.

### LA tune script

`tools/tune_la.sh` compares settings and cards without real job files. It builds VBITS 128 and 256 for the detected GPU, generates synthetic matrices (default 7, 14, 25, 35 and 45M columns) and times single copy, single + colbits, two copies and two + colbits on each through `bench_la.sh`. For each size and VBITS, the tuner tries `rowbits=1` on the fastest eligible baseline (resident or streamed), then tries `host_check=1` if the faster of the two still streams; when a resident baseline wins, it also runs that follow-up on the fastest eligible baseline in the other copy mode (single copy vs. two copies). It skips the rowbits comparison when that baseline sets `tile_index=0`. If nothing fits, it tries single copy with colbits, rowbits and host_check. `-P` skips these follow-ups. After each size, every setting within 3% of the fastest there (overall or at its VBITS) runs a second time when another is that close (`-m PCT`, 0 = never). Rows go to `results.tsv` under `bench/tune-<host>-<stamp>/`, and `tools/tune_report.py` (python3) then writes `report.txt` and `la_defaults.txt` there. It averages repeated runs and picks a setting per size and VBITS, with ties within 1% going to the smaller matrix (MB needed in msieve's GPU memory plan), then to the one that streams less (host_check frees a vector, not matrix memory). A setting whose arguments are unknown (rows from before the `args` column, for a name `environment.txt` does not define) is listed but never chosen. It recommends one VBITS for all sizes, since VBITS is compiled in: the one that ran at the largest size anything ran at, then at the most sizes, then the least total time; the report prints its `make` line. The chosen settings become rules on the fit ratio (`fit_ratio`): MB needed over MB for sparse matrix blocks in msieve's `GPU memory:` line with `single_copy=1` alone, above 1 when the unpacked matrix streams. Boundaries lie at 1 or between neighboring sizes, and the last rule ends at the lowest fit ratio above the tuned sizes where no setting fit on the card (`nofit`). Sizes that failed for another reason, such as host RAM, are listed as `failed` and end no rule. The tune then installs `la_defaults.txt` next to `./msieve` in the source tree it runs from, where msieve reads it (see Tuned storage defaults below); `-L DIR` installs it elsewhere and `-L none` not at all. The file it replaces is kept as `la_defaults.txt.prev`, a tune where nothing ran installs nothing, and it warns when that build's VBITS (from `cub/.build_config`) is not the recommended one. Both files are in `.gitignore`, since they belong to one card. Run again with the same `-o`, the tune adds rows to `results.tsv` and appends to `environment.txt`; its follow-ups and reruns only look at its own rows. `-r DIR` rewrites the report and `la_defaults.txt` from an existing `results.tsv`, older tunes included (it installs only with `-L`). `-s 41.6@122` sets a size and density (sparse nonzeros per column in the matrix file: about 68/86/104/122 at TD 70/90/110/130, independent of size), and `-A name=ARGS` adds a setting. Sizes the machine lacks RAM or disk for are skipped; available RAM respects a container (cgroup) memory limit. A run msieve cannot fit even by streaming is killed and recorded as NOFIT, because under WDDM it would page GPU memory instead of failing. Host memory peaks at the matrix as loaded, plus the streamed blocks msieve pins in host memory, plus about 10 bytes per column per VBITS/8 (calibrated on the 5070, LANCZOS_OPTIMIZATION_NOTES.md 2026-10-12). Once msieve logs its GPU layout, the tune estimates that peak; a run that would not fit with 2 GB to spare is stopped before it pins anything and recorded as NORAM, as is one the kernel kills for lack of memory. Each run records msieve's peak resident memory and the host memory it took (the largest drop in available RAM, pinned buffers included).

`tools/synthmat.c` measures a real `.mat` (`profile`), generates matrices from a profile (`gen`), and prints the per-block row-segment histogram the SpMV kernels see (`blockstats`). Every row gets its profiled weight and picks columns in proportion to their target weights. Column targets follow the profiled distribution, sorted and then alternated light/heavy as `reduce_matrix` leaves them. The lightest row and column weights (3 and 6, the same in the real TD 70, 90 and 110 matrices) stay fixed at any density. At other sizes the heaviest 1% of rows (small-prime ideals) keep their absolute rank and column share, times (size ratio)^-0.1, and the rest of the profile is stretched. `tools/la_profile_td110.txt` comes from the C168 TD 110 matrix. Validation is in LANCZOS_OPTIMIZATION_NOTES.md (2026-10-10). At the profiled size, all 12 configurations tried matched the real C168 within 1.4%. At 26.7M, the streaming plans matched the real C191 and kernel times came within 2-3%. At 41.6M and TD 130 on a 5090, it streamed the same 4 of 32 blocks as the real C199 and gave 818.9 dims/s against 815.

## Architecture

This is a C library (`libmsieve.a`) plus a thin demo binary (`demo.c` → `msieve`). The library interface is in `include/msieve.h`.

### Object extensions

The Makefile uses different object file extensions to allow the same source filename in different subdirectories:
- `.o` — common code
- `.qo` — QS (quadratic sieve) code
- `.no` — NFS code

### NFS pipeline

For large numbers Msieve runs the Number Field Sieve in three phases:

**1. Filtering (`-nc1`)** — `gnfs/filter/filter.c` is the top-level entry point (`nfs_filter_relations`).
- Removes duplicate relations (`gnfs/filter/duplicate.c`)
- Writes a large-prime-only LP file (`gnfs/filter/singleton.c`: `nfs_write_lp_file`)
- Compacts the 64-bit LP file for common filtering, running disk-based singleton passes first if it is large (`gnfs/filter/singleton.c`: `nfs_compact_lp_file`)
- Reads LP file into memory and runs in-memory singleton removal (`filter_read_lp_file` → `filter_purge_singletons_core`)
- Runs clique removal, 2-way merge, full merge (`common/filter/`)
- Writes cycle file `msieve.dat.cyc` (or `msieve.dat.cyc.NNN` for multi-density)

There are three internal code paths based on data size relative to RAM:
- **Small** (`savefile_size < ram/2`): single LP pass
- **Medium** (large savefile, small LP after pruning): second LP write with tighter bounds
- **Large/partial**: iterates over `max_weight` thresholds

**2. Linear algebra (`-nc2`)** — `gnfs/gf2.c` (`nfs_solve_linear_system`)
- Builds matrix from cycles + relations → `msieve.dat.mat` (+ `msieve.dat.mat.idx` for MPI)
- Runs block Lanczos solver → `msieve.dat.dep`
- GPU-accelerated sparse matrix multiply when built with `CUDA=`

**3. Square root (`-nc3`)** — `gnfs/sqrt/`
- Processes each dependency from `.dep` to attempt factorization
- `get_final_sqrt` (`gnfs/sqrt/sqrt_a.c`) uses a top-down remainder ladder (`prod_mod[k] = prod_mod[k+1] mod q^(2^k)`) so every `prod mod q` reduction has a 2:1 operand-to-modulus ratio on both CPU and GPU
- When built with `CUDA=`, `alg_square_root` (`gnfs/sqrt/sqrt_a.c`) accelerates large big-integer multiplies, NTT-domain polynomial multiplies, and Barrett modular reductions on GPU via `cub/ntt_engine.cu` (3-prime 32-bit Montgomery NTT, exact up to 4.29B bits, persistent GPU arena + 64 MB pinned DtoH staging buffer reused across dependencies, opportunistic `omp_test_lock` CPU+GPU hybrid in `multiply_relations`, and automatic per-pair/CPU fallback if VRAM is unavailable; pass `-nc3 gpu_sqrt=0` to force CPU GMP, or `gpu_sqrt_mem=MB` to cap VRAM budget — required to enable GPU sqrt under MPI when `mpi_size > 1`). On RTX 5070 + 12T 9800X3D, real `-nc3` Newton iteration (`get_final_sqrt`) sped up **10–12×** (`c147` 235M bits: `31s → 3s`, end-to-end `106s → 33s`; `c156` 351M bits: `62s → 5s`, end-to-end `206s → 55s`)

### Custom additions (this fork)

Extensions added for NFS@Home distributed factoring workflows, all controlled via the `-nc1`/`-nc2` argument string:

**Multi-density filtering** (`gnfs/filter/filter.c`):
- `target_density=80,100,120` — comma-separated list (default `DEFAULT_TARGET_DENSITY = 125.0`, up from upstream `90.0` for GPU Lanczos + `MAX_RELSET_SIZE = 64`); densities are sorted numerically, each written to `msieve.dat.cyc.80` / `.cyc.100` / `.cyc.120`; stops at first failure (a density the merge cannot reach is not one: see Unreachable target density below)
- In the small and medium paths, clique removal, the 2-way merge and the full merge run once for all densities (`do_merge_multi`, `filter_merge_full_multi` in `common/filter/merge.c`). `target_density` is only the full merge's stopping test (`avg_cycle_weight >= target_density` when the active heap empties), so the merge for the highest density passes through the exact state where each lower one stops; `save_cycles` copies that state's cycles into their own `merge_t` and pool and finishes them as a separate merge would. Cycle optimization and the `.cyc.NNN` writes run after the merge, once its state is freed — in parallel across densities via OpenMP (heaviest first, concurrency gated by available RAM, with logs emitted in ascending density order). The `.cyc.NNN` files match separate per-density merges. The large (partial) path still filters each density separately, since whether a `max_weight` attempt is accepted depends on its density
- Log: `using default target matrix density N` when `target_density=` is omitted (on non-restart runs), or `setting target matrix density to N` / `setting K target densities: ...`; one "commencing 2-way merge" / "commencing full merge", then "saving cycles for target density N" as each lower density is passed, "finishing cycles for target density N" for the last, and "writing cycles for target density N" before each cycle optimization (older builds logged "trying target density N" per density; `report_job.sh` accepts both)

**Filtering quality & merge tuning** (`common/filter/clique.c`, `merge_util.c`, `merge_pre.c`, `merge.c`, `filter_priv.h`, `include/common.h`):
- Clique removal scores each clique with `1/deg²` per non-clique ideal plus an empirically tuned relation-weight penalty (`0.002 * gf2_factors` per relation) and prunes at most ~5% of remaining excess per pass (floored at `min(init_excess / 40, 2M)`, capped at `min(2M, excess)` cliques/pass, stopping once a pass removes $\le 100$ cliques) instead of 4–8 coarse batches. Component enumeration uses a CADO-NFS-style row-based `sum2` OpenMP BFS (each weight-2 ideal stores the XOR/sum of its two containing relation indices, eliminating the reverse CSR allocation, prefix sum, and slice sort) with thread-local top-K candidate batches and deterministic `(score, min_ideal)` tie-breaking — bit-identical across thread counts and ~1.2× faster than the earlier OpenMP CSR pass (~4–5× faster than original serial).
- Full merge uses OpenMP batched parallel merging (adapted from CADO-NFS / Bouillaguet & Zimmermann): each pass scans live relation sets in parallel to compute exact ideal weights and minimum containing relation-set weights, selects the globally cheapest net-fill-in candidate ideals (`c=1 → 0`, `c=2 → 1`, `c≥3 → 2 + (c - 2) * max(w_min - 2, 1)`; cycle optimization in `merge_post.c` retains the original `(c - 1) * w` Markowitz key) across fixed static chunks (`CAND_CHUNKS = 64`), builds a compact transposed CSR only for the selected batch, sorts candidates by cost, greedily selects a deterministic maximal row-disjoint independent set in strict cost order, and merges those candidates lock-free in parallel using per-thread slab pools (`merge_mem_pool_absorb` splices slabs, free lists, and uncarved slab tails back into `merge->data_pool` on exit). It purges weight-1 singletons in parallel before every density check or `save_cycles`, bounds each pass's cumulative `MAX_RELSET_SIZE` overflow risk to `cur_spare / 4` (using exact pivot/forest bounds per selected candidate plus a proportional discard-rate cap), checks O(1) pool + scratch memory against 50% of available RAM (`filter_mem_mb=` or `get_avail_ram_size()`, falling back to unconditional burying when RAM cannot be determined), and keeps `MAX_RELSET_SIZE = 64` (`MERGE_MAX_OBJECTS = 2048`, `MAX_COL_IDEALS = 3072`). Produces byte-identical `.cyc` files across thread counts (when memory burying does not trigger). Validated on real `c136` (`TD=110,130,150,170`, 12T): full merge sped up **3.5×** (`142s → 40s`, total `-nc1` `328s → 201s`) while matching or beating serial matrix quality (`-0.07%` to `+0.03%` in `nrows × sparse_nnz`); on `c147` (`57.4M` unique rels, `TD=120`, 12T), full merge finished in **~36–40s** (`1.34 GB` peak).

**Unreachable target density** (`common/filter/merge.c`: `merge_spare_update`):
- Whenever the full merge's active heap empties, it has `num_cycles - target_cycles` spare cycles. Merging, burying and activating ideals leave that number alone; it falls by one for each relation set thrown away for growing past `MAX_RELSET_SIZE` (64; historically 28) relations, and nothing gives it back. Once a pause found it negative, msieve never checked the density again: it went on merging the heaviest ideals left until it ran out, with ~1% of the cycles it needed ("too few cycles"). That ended 18% of the filtering runs in the NFS@Home log archive, never close to enough; 959 of the 972 later successes on the same relations just used a lower density
- Since 2026-12-02, while the target is still ahead, the merge stops at a pause with fewer spare cycles than 4 times the most any of the last 8 steps used, counting at least one so that zero spare always stops (`MERGE_STOP_STEPS`, `MERGE_LOSS_PAUSES`), logs `target density N is out of reach: ... stopping at density D`, and writes those cycles; with a density list, every target above D gets them. A run that reaches its target is unchanged unless it came within that margin of running out. It is a heuristic: a single step that loses more than that margin still collapses as before. A bigger fixed floor would not help, since early steps lose almost nothing and it would stop a merge with little to spare far below the density it could reach. `report_job.sh` then posts TD=D (whole number), not the target, taking the stop from the filtering run that wrote the cycles used and ignoring attempts that were retried. For older/default runs that log no target density line at all, `report_job.sh` falls back to the achieved average cycle weight in `weight of ... cycles is about ... (D/cycle)` (emitting a soft warning on stderr that TD was inferred)
- On the large-dataset path (`do_partial_filtering`), a stop below average weight 63 now ends in "matrix not dense enough, retrying" at a higher `max_weight`, where the old collapse returned "filtering wants more relations"
- On 105__871_13m1 (31.4M relation sets after the 2-way merge), TD 130 had failed with 172,729 of 6,997,002 cycles; it now stops at density 124.14 (the old merge's last valid pause was at 124.32, where steps were losing 540-730 spare cycles each), and the 13.8M matrix builds. TD 110's cycles are unchanged

**Multi-density matrix build** (`gnfs/gf2.c`):
- `all_matbuild=1` — scans for `.cyc.NNN` files, builds a `.mat.NNN` (and `.mat.idx.NNN`) for each; implies `only_matbuild=1`. When multiple `.cyc.NNN` files share the same relation-map generation, loads the union of required relations from the savefile and computes QCB once across all densities (dropping the relation list before `reduce_matrix` via temporary `.init` files if available RAM is tight).

**Density selection for LA** (`gnfs/gf2.c`):
- `select_density=100` — renames `msieve.dat.cyc.100` → `msieve.dat.cyc` and `msieve.dat.mat.100` → `msieve.dat.mat` (and `.mat.idx`), then skips the matrix build and runs Lanczos directly

**Single-copy GPU matrix** (`common/lanczos/gpu/lanczos_matmul_gpu.c`, `cub/spmv_engine.cu`):
- `single_copy=1` — stores only A on the GPU, not A^T; the transpose product scatters through A's column-slice blocks with atomic XOR (`spmv_engine_run_trans`). Its block_nnz default is a third of L2 worth of columns, floored at 2×nrows so the per-block row-pointer arrays stay under half the column indices; that saves ~40% of sparse-matrix VRAM on large-L2 cards (less on small-L2 ones). Speed depends on L2: on an RTX 5070 (48MB L2) it was 1.41x faster than two copies at VBITS=64, where both fit at their defaults (1163 vs 825 dims/s); on an RTX 3060 (3MB L2) it was ~19% slower than the two-copy default (251 vs 310 dims/s), and on an A100 MPI piece with 61M rows ~52% slower. The rule behind both losses: single copy only wins when its L2-sized blocks are bigger than its 2×nrows floor; when the floor binds, msieve logs a note that it will only save memory
- Two-copy block_nnz default: half of L2 worth of columns, floored at max(128M, 12 × max(nrows, ncols) × sizeof(v_t) / 32). The row-proportional part (every block pays for a full row-pointer array and a rewrite of the whole output vector) only matters for tall pieces, e.g. MPI: on the A100 piece above the fixed 128M floor was 13.5% slower than 1.75B
- `spmv_kernel=auto|segscan|warpmerge` — kernel for all gather SpMV launches (everything but the single-copy scatter). `auto` (default) picks per block: `segscan` (groups of VWORDS lanes per nonzero plus a segmented scan) below 28 nonzeros per row, else `warpmerge` (one warp per row segment). Tried and rejected for the forward product (2026-10-06): one atomic XOR per nonzero with no scan (24% slower: several atomics hit each row) and a ballot-based scan with fewer shuffles (no gain). The auto threshold (`SEGSCAN_MAX_ROW_MEAN`) (`cub/spmv_engine.h`) was 8 until 2026-10-08 and is now 28; msieve logs how many blocks it expects on each kernel: segscan beat warpmerge by 7-39% at 7-24 nonzeros per row on the resident C168 (VBITS 64-512, single and two-copy), while Greg's A100 blocks (29-57 per row) were 2% faster with warpmerge, so 28 keeps those on warpmerge. Binaries built before the change pick warpmerge from 8 per row, so pin `spmv_kernel=segscan` with them
- `tile_index=0|1` — starting-row index (on by default since 2026-11-30): each block stores, after its column indices, the row holding every 512th nonzero (`SPMV_ROWS_TILE_INDEX`, `cub/spmv_format.h`), so each warp reads its first row instead of binary-searching the row pointers. It adds 4 bytes per 512 nonzeros (16.8 MiB on a 23.5M TD 110 matrix) and was 2-4% faster on the 5070 (LANCZOS_OPTIMIZATION_NOTES.md 2026-11-30). msieve uses it with engines that export `spmv_engine_row_flags` (the built-in one and `cub/spmv_engine.so/.dll` built from this source); older engine libraries get the old layout. The index bytes count toward the GPU memory plan and the `la_defaults.txt` fit ratio, so tunes from before it (the 5070, 3060 and 4080 SUPER files) read ratios ~0.2-0.3% low; start a fresh `-o` for new tunes rather than adding to an old one. The SpMV autotuner now tunes on the first block with nonzeros; an empty first block used to fix 256-item segments, which cannot use the index, for the whole solve

**Streaming matrix blocks from host memory** (`common/lanczos/gpu/lanczos_matmul_gpu.c`: `plan_matrix`, `choose_streamed`, `setup_schedule`, `stream_load`):
- Automatic: if the sparse blocks don't fit in the GPU's free memory (less the Lanczos vectors and dense rows), an evenly spaced subset stays in pinned host memory and is copied into staging buffers on a separate stream every iteration, ahead of the SpMV that needs it. In single-copy mode the transpose product walks the blocks backwards, and blocks are reused at both turnarounds, including between iterations. Smaller vectors let more matrix blocks stay resident; VBITS=128 beat 256 on the streamed C189/C190/C191 tests. Historically (C168, 2026-10-08, before the 128-bit `segscan` and fused vector update), VBITS=256 single copy was 2-5% ahead of 128 when the whole matrix fit on the card, and 512 lost ~33% to its vector operations. For `VBITS <= 128`, `lanczos_kernel_update` fuses the per-iteration `vv_mask` + `vnext` + `x` updates into one pass (`VBITS > 128` falls back to separate kernel launches; msieve logs which path is active at startup). Earlier inferred copy rates overstated traffic by missing one turnaround's reuse; use the actual transfer counters and the October 4 correction in LANCZOS_OPTIMIZATION_NOTES.md when assessing the bottleneck.
- `max_gpu_mem=MB` — memory for matrix + vectors, used instead of the free memory and without the margin (to leave headroom, or to claim memory WDDM would give up); `stream_frac=F` — stream at least that fraction (testing); `stream_slots=N` — staging buffers (default 3; fewer are used if 3 don't fit)
- The whole block layout is planned before building (`plan_matrix`): forward blocks from the column weights, transpose blocks (two-copy) from prefix sums of per-row nonzero counts, using the same size search the old `extract_block_trans` did, so blocks are identical to before, but the transpose no longer rescans every nonzero at each search step. `gpu_matrix_init` builds exactly the planned blocks. Streamed blocks are packed straight into pinned memory; if pinning fails (WSL limits it), that block stays in ordinary memory with a warning and copies more slowly
- A margin only decides how much to stream once streaming is unavoidable: 256MB natively, 1.5GB under WDDM (native Windows or WSL, detected via `/dev/dxg`). A matrix that fits without it is loaded whole, as before. If no streaming layout fits, it warns and tries to load the whole matrix. Not used with `use_managed=1` (the streaming options are ignored with a note)
- On WSL with other GPU users (e.g. a browser), a matrix that fits still fills the card; with it nearly full, WDDM moved memory around and a C189 run got 3x slower, then hit NVIDIA driver faults. Use `max_gpu_mem` (e.g. 8500-10000 on a 12GB card) to keep headroom, or move other apps to an integrated GPU
- WSL freezes: if Lanczos stops progressing while the GPU sits idle (low power, a few percent utilization, memory still allocated) and msieve's main thread spins mostly in kernel time, the NVIDIA driver has reset the GPU (Windows logs nvlddmkm Event ID 153) and the WSL process waits forever. Ctrl-C cannot stop it there: `kill -9`, then `-ncr` from the last checkpoint. On the 5070 machine this coincided with Windows turning the displays off (`TdrDelay` was already 60), and stopped once the displays stayed on (a blank screensaver works). Keep hardware-accelerated GPU scheduling on: with it off, a streamed run was ~40% slower. Details in LANCZOS_OPTIMIZATION_NOTES.md (C191 production run)
- Several MPI ranks sharing one GPU each plan against the same free memory; give each rank its own `max_gpu_mem` share there
- Staging buffers are as large as the largest streamed block (up to 3 of them), so big blocks (e.g. VBITS=64 single-copy, or two-copy with the row floor) cost a lot of resident space when streaming; capping block size while streaming would trade that against per-block row-pointer overhead, untested

**Tuned storage defaults** (`common/lanczos/gpu/la_defaults.c`, `lanczos_matmul_gpu.c`: `choose_storage`):
- `single_copy`, `colbits`, `rowbits` and `host_check` each take `=1` or `=0` (builds before 2026-11-24 only looked for `=1`; `col24=1` is accepted as a quiet compatibility alias for `colbits=1`, and `row16=1` as a deprecated alias for `rowbits=1`). Any of them not given comes from `la_defaults.txt`, which `tools/tune_la.sh` writes: msieve reads it from next to its executable (`la_defaults=1` requires it there), or from `-nc2 la_defaults=FILE`; `la_defaults=0` turns it off, and with all four given the file is not read. `bench_la.sh` (unless its `-a` arguments set `la_defaults=`), `tools/test_lanczos_packed.py` and `tools/test_lanczos_interrupt.py` pass `la_defaults=0`, so benchmarks, the tune and those validations run exactly what they are given
- msieve plans the unpacked single-copy matrix (`single_copy=1` alone, at its default block_nnz) to get the fit ratio, computed like the planner's `GPU memory:` line, picks the file's rule for its VBITS and applies that rule's flags; it logs `la_defaults:` lines with the fit ratio, the settings and the range they were tuned for, any flags given on the command line, and the tune's VBITS if it recommends another. Only the four storage flags are applied: other arguments in a rule (from a tune `-A` setting) are logged and skipped
- Not used, with a log line: a file tuned on another GPU (the name nvidia-smi gave the tune must match CUDA's; CUDA's first 31 characters are enough), no rules for this VBITS, MPI builds, `use_managed=1`. An explicit `la_defaults=FILE` that cannot be read is an error. Past the last rule, where nothing fit on the card in the tune, its fallback enables single_copy, colbits, rowbits and host_check
- `tools/test_tune_la.py` checks the reader against files `tools/tune_report.py` writes (`tools/test_la_defaults.c`, built with gcc)

### Experimental GPU storage

These options are off unless given on the command line or chosen from a `la_defaults.txt` (Tuned storage defaults above), and can be combined:
- `host_check=1` keeps the check vector `v0` in pinned host memory and borrows the existing SpMV scratch vector for its occasional inner products, including the first three iterations. It is a separate check-vector representation, never a `gpuvec_t` without a device allocation; uploads occur explicitly at its two product call sites. Checkpoint format and integrity checks are unchanged. The planner reserves one fewer GPU vector.
- `colbits=1` bit-packs each block's local column indices at the block's exact fixed bit width `ceil(log2(num_cols))` (1..31 bits, with a trailing zero word for branch-free `__funnelshift_r` gather decoding; 32-bit fallback only past 2^31 columns). `col24=1` has been removed and aliases quietly to `colbits=1` for backward compatibility.
- `colbits_snap=F` (default `0` = off for normal runs, at most `0.5`; automatic fit rescue at `COLBITS_SNAP_RESCUE = 0.15`): power-of-two block-width snapping for `colbits=1`. A forward block whose greedy width w lands just past a power of two P (P < w <= (1+F)·P) ends at P columns instead, saving one bit per nonzero; the columns past P roll into the next blocks (`snap_forward_block`). Interior snaps must save more column bytes than the share (w−P)/w of an extra block's row array and allocation slack; near the end of the matrix the two layouts are compared exactly, and a post-pass unwinds trailing snaps if rolled columns create an orphan stub narrower than half the previous block or fail to reduce total fit cost. Off by default for speed because real skewed-weight matrices on RTX 5070 (15.35M resident: -1.6%; 36.29M streamed: -3.0%) ran faster unsnapped (see LANCZOS_OPTIMIZATION_NOTES.md); when `colbits_snap=` is omitted, msieve still automatically rescues a borderline matrix with `0.15` if snapping keeps an unsnapped-overflowing matrix 100% resident or makes an unstreamable matrix streamable (never for speed when unsnapped already streams). Pass an explicit `colbits_snap=F > 0` to apply snapping unconditionally, or `colbits_snap=0` to disable fit rescue too. Not applied to raw 32-bit columns, two-copy transpose blocks, or the `la_defaults` fit-ratio plan (`raw_fit_ratio`). msieve logs `colbits: N/M forward blocks snapped ...` (noting `fit rescue` when automatic), `colbits: colbits_snap=F requested, but no forward block qualified for snapping`, or `colbits: power-of-two block widths off (colbits_snap=0)`. Note: existing per-card `la_defaults.txt` tunes (5070, 3060, 4080 SUPER) were measured under the older automatic-snapping default; start a fresh `-o` for new tunes rather than adding to an old one.
- `rowbits=1` uses one bit per nonzero and one delimiter per row, with the tile index locating each tile's starting row; blocks where the bitstream would not save space (>31 nonzeros/row) retain raw uint32 pointers. `row16=1` has been removed and aliases to `rowbits=1` for backward compatibility. A tuned rowbits setting requires an enabled tile index and a compatible SpMV engine. Validation status (MPI not yet validated) and all benchmark results are in LANCZOS_OPTIMIZATION_NOTES.md.
- Packed formats require the optional `spmv_engine_run_bits` entry point (and `spmv_engine_run_trans_bits` for single-copy; older `spmvlib=` libraries exporting `spmv_engine_run_csr` or `spmv_engine_run_packed` remain usable for 32-bit columns with `tile_index`/`rowbits`, while older msieve binaries that expected legacy `col24`/`BASE16` detect the symbol change at startup). The old SpMV ABI remains available; requesting compression with an older override library reports an error.
- What to use: on streamed matrices (such as C190 / 28M+ on a 12GB 5070, VBITS=128, single copy) `colbits=1` cuts matrix size and PCIe uploads substantially without kernel slowdown; on a 7M resident matrix it matched or beat the removed `col24` format while using ~13% less sparse VRAM, and on a 15.35M resident matrix `colbits=1 rowbits=1` matched `rowbits=1`-only (`1,351.6` vs `1,349.8 dims/s`) while saving 2.2 GB of VRAM. Row compression (`rowbits=1`) cuts both GPU DRAM reads (up to ~11% faster even on resident 22M matrices) and streamed uploads, while `host_check=1` frees one GPU vector when a run still streams (in historical 2026-10-13 C207 TD 130 measurements before `colbits` and `rowbits` replaced `col24` and `row16`, row compression cut uploads 19% for +12.9% and `host_check` added +1.2%, see LANCZOS_OPTIMIZATION_NOTES.md). The tuner tries `rowbits=1` on the fastest baseline (resident or streamed), then tries `host_check=1` if the winning layout still streams (and when a resident baseline wins, runs the same follow-up on the fastest baseline in the other copy mode). Benchmark other cards before choosing settings; numbers are in LANCZOS_OPTIMIZATION_NOTES.md.
- Matrix transfer counters count actual HtoD uploads, including prefetches, in complete forward/transpose pairs inside the GPU layer. They exclude the first three pairs (including initialization on a fresh solve), omit standalone dependency-verification multiplies, and print one aggregate when the GPU matrix is freed. Resident and managed-memory runs print no transfer summary. Old estimates based on streamed bytes or one-turnaround reuse overcounted transfers; see the 2026-10-04 correction in `LANCZOS_OPTIMIZATION_NOTES.md`. These counters measure bytes, not exposed GPU copy-wait time.

### Key data structures

- `filter_t` (`common/filter/filter.h`): holds `relation_array` (packed blob of `relation_ideal_t`), `relation_ptr` (pointer array into blob), `num_relations`, `num_ideals`, `target_excess`, `lp_file_size`
- `merge_t`: holds `relset_array`, `num_relsets`, `target_density`, `avg_cycle_weight`
- `relation_ideal_t`: variable-size struct; iterate with `next_relation_ptr(r)` macro — do not index directly

### Intermediate files

| File | Produced by | Consumed by |
|------|-------------|-------------|
| `msieve.fb` | `-np` (poly select) | `-ns`, `-nc` |
| `msieve.dat` | sieving | `-nc1` |
| `msieve.dat.lp` | `-nc1` (internal) | `-nc1` |
| `msieve.dat.cyc[.NNN]` | `-nc1` | `-nc2` |
| `msieve.dat.mat.<NNN>.init` | `-nc2` (`all_matbuild=1`, tight RAM) | `-nc2` (`all_matbuild=1`, removed after finalize) |
| `msieve.dat.mat[.NNN]` | `-nc2` | `-nc2` (Lanczos) |
| `msieve.dat.mat.idx[.NNN]` | `-nc2` (MPI mode) | `-nc2` (MPI) |
| `msieve.dat.dep` | `-nc2` | `-nc3` |
| `msieve.dat.chk` / `.bak.chk` | `-nc2` checkpoints | `-ncr` |
