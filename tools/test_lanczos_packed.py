#!/usr/bin/env python3
"""Validate packed/streamed Lanczos and old/new checkpoint interoperability.

Run from the repository after building a CUDA binary, for example:
  python3 tools/test_lanczos_packed.py --baseline bench/.../msieve-baseline-v128
Uses its own synthetic matrix, input and polynomial in bench/; no job files
are read or written. It may be invoked from outside a job directory.
The baseline must have the same VBITS as --binary (default: repository msieve).
"""
import argparse
from array import array
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile


def make_matrix(path, rows=80000, excess=320):
    # The first rows columns form a unit triangular matrix, guaranteeing
    # full row rank; extra columns provide dependencies to recover.
    rng = random.Random(173811)
    with path.open("wb") as out:
        out.write(struct.pack("<III", rows, 16, rows + excess))
        for col in range(rows + excess):
            if col < rows:
                entries = sorted(rng.sample(range(col), min(39, col)) + [col])
            else:
                entries = sorted(rng.sample(range(rows), 40))
            dense = sum(1 << r for r in entries if r < 16)
            sparse = [r for r in entries if r >= 16]
            out.write(struct.pack("<I", len(sparse)))
            out.write(struct.pack("<" + "I" * len(sparse), *sparse))
            out.write(struct.pack("<I", dense))


def verify_dependencies(matrix, deps):
    raw = memoryview(matrix.read_bytes())
    rows, dense, cols = struct.unpack_from("<III", raw)
    values = array("Q")
    values.frombytes(deps.read_bytes())
    assert len(values) == cols and any(values), "missing/nontrivial dependencies"
    sums = [0] * rows
    offset = 12
    for col in range(cols):
        weight, = struct.unpack_from("<I", raw, offset)
        offset += 4
        if values[col]:
            for (row,) in struct.iter_unpack("<I", raw[offset:offset + 4 * weight]):
                sums[row] ^= values[col]
        offset += 4 * weight
        bits, = struct.unpack_from("<I", raw, offset)
        offset += 4
        for r in range(dense):
            if bits & (1 << r):
                sums[r] ^= values[col]
    assert offset == len(raw)
    assert not any(sums), "a dependency does not annihilate the ORIGINAL matrix"


def make_job(directory):
    # Known large primes give a composite without small trial factors. Only
    # linear algebra runs; these simple polynomials share root 2 modulo n.
    n = ((1 << 127) - 1) * ((1 << 521) - 1)
    (directory / "worktodo.ini").write_text(f"{n}\n")
    (directory / "synthetic.fb").write_text(
        f"N {n}\nSKEW 1\nR0 -2\nR1 1\nA0 {n - 8}\nA1 0\nA2 0\nA3 1\n")


def run(binary, prefix, options, restart=False, dump_interval=10000000,
        expect_transfers=None, expect_all_rowbits=False, block_nnz=200000):
    log = Path(str(prefix) + ".log")
    command = [str(binary), "-s", str(prefix), "-l", str(log), "-t", "2",
               "-i", str(prefix.parent / "worktodo.ini"),
               "-nf", str(prefix.parent / "synthetic.fb")]
    if restart:
        command.append("-ncr")
    # The historical transpose planner needs a starting row range >= 20:
    # smaller ranges can stop growing because of its integer 5/4 scaling.
    # la_defaults=0: no tuned storage flags from a la_defaults.txt next to
    # the binary, so each case runs exactly the layout it names.
    command += ["-nc2", f"skip_matbuild=1 la_defaults=0 block_nnz={block_nnz} "
                f"dump_interval={dump_interval} " + options]
    output = prefix.parent / (prefix.name + ".out")
    with output.open("wb") as stream:
        proc = subprocess.Popen(command, cwd=prefix.parent, stdout=stream, stderr=stream)
        try:
            proc.wait(timeout=600)
            assert proc.returncode == 0, f"solver failed: {output}"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    logged = log.read_text(errors="replace")
    text = output.read_text(errors="replace") + logged
    assert "error:" not in text and "lanczos error" not in text, output
    if expect_all_rowbits:
        blocks = re.search(r"SpMV row bitstream: ([1-9]\d*)/(\d+) blocks", logged)
        assert blocks and int(blocks[1]) == int(blocks[2]), log
    verify_dependencies(Path(str(prefix) + ".mat"), Path(str(prefix) + ".dep"))
    if expect_transfers is not None:
        summaries = re.findall(
            r"matrix transfers: ([0-9.]+) MiB/iteration, ([0-9.]+) "
            r"copies/iteration \((\d+) measured iterations\)", logged)
        assert len(summaries) == int(expect_transfers), (output, summaries)
        if expect_transfers:
            assert all(float(value) > 0 for value in summaries[0]), summaries
            assert int(summaries[0][2]) > 1, "only a startup sample was reported"
            halted, = re.findall(r"lanczos halted after (\d+) iterations", logged)
            if restart:
                initial, = re.findall(r"restarting at iteration (\d+)", logged)
                products = int(halted) - int(initial)
            else:
                products = int(halted) + 1  # includes initial B*x
            assert int(summaries[0][2]) == products - 3, summaries
    print(f"PASS full solve and independent dependency check: {prefix.name}", flush=True)
    return logged


def copy_checkpoint(source, destination):
    # All writers have exited. Copy complete, atomically renamed snapshots;
    # never race GPU speed against progress reporting or signal delivery.
    with source.open("rb") as stream:
        rows, dimension, iteration, vbits = struct.unpack("<IIII", stream.read(16))
    assert 0 < dimension < rows and iteration > 0, source
    shutil.copyfile(source, destination)
    print(f"Checkpoint {source.name}: dim={dimension}, iteration={iteration}, "
          f"VBITS={vbits}", flush=True)
    return dimension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--binary", default=str(root / "msieve"))
    parser.add_argument("--work-dir", default=str(root / "bench"))
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    binary, baseline = Path(args.binary).resolve(), Path(args.baseline).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="packed-validation-", dir=work_dir))
    print(f"Validation artifacts: {directory}", flush=True)
    make_job(directory)
    matrix = directory / "synthetic.mat"
    make_matrix(matrix)
    streamed = "single_copy=1 colbits=1 host_check=1 stream_frac=0.6 stream_slots=3"
    baseline_options = "single_copy=1 stream_frac=0.5 stream_slots=2"

    def case(name):
        prefix = directory / name
        Path(str(prefix) + ".mat").symlink_to(matrix)
        return prefix

    # A complete 80k-row solve leaves checkpoints near 20k, 40k and 60k.
    # Its backup is the 40k snapshot, independent of how fast the GPU runs.
    # Resuming with a 60k interval produces a later snapshot before completion.
    # Both intervals are multiples of the 10k integrity-check cadence.
    original = case("original-full")
    run(baseline, original, baseline_options, dump_interval=20000)
    for name, storage in (("u32rows", "rowbits=0"),
                          ("rowbits", "rowbits=1 tile_index=1")):
        options = f"{streamed} {storage}"
        expect_all_rowbits = name == "rowbits"
        logged = run(binary, case(f"{name}-full"), options, expect_transfers=True,
                     expect_all_rowbits=expect_all_rowbits)
        assert re.search(r"packed CSR: [1-9]\d*/\d+ blocks with \d+(?:\.\.\d+)?-bit columns",
                         logged), logged
        resumed = case(f"{name}-restart")
        old_dim = copy_checkpoint(Path(str(original) + ".bak.chk"),
                                  Path(str(resumed) + ".chk"))
        assert 39000 <= old_dim < 50000, "unexpected fixture checkpoint cadence"
        run(binary, resumed, options, restart=True, dump_interval=60000,
            expect_transfers=True, expect_all_rowbits=expect_all_rowbits)
        final = case(f"original-restart-from-{name}")
        new_dim = copy_checkpoint(Path(str(resumed) + ".chk"),
                                  Path(str(final) + ".chk"))
        assert old_dim < new_dim < 70000, "new executable did not advance the checkpoint"
        run(baseline, final, baseline_options, restart=True)

    run(binary, case("two-copy"),
        "colbits=1 host_check=1 stream_frac=0.5 stream_slots=2",
        expect_transfers=True)
    run(binary, case("resident"), "single_copy=1 colbits=1",
        expect_transfers=False)
    cb_two = run(binary, case("rowbits-two-copy"),
        "single_copy=0 colbits=1 rowbits=1 tile_index=1 host_check=1 "
        "stream_frac=0.5 stream_slots=2",
        expect_transfers=True, expect_all_rowbits=True)
    assert re.search(r"packed CSR: [1-9]\d*/\d+ blocks with \d+\.\.\d+-bit columns",
                     cb_two), cb_two
    run(binary, case("rowbits-resident"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1",
        expect_transfers=False, expect_all_rowbits=True)

    # The first block exceeds 31 entries per row and falls back to raw uint32
    # row pointers, while the shorter last block uses row bits.
    mixed = run(binary, case("rowbits-mixed"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1",
        block_nnz=2600000, expect_transfers=False)
    assert "SpMV row bitstream: 1/2 blocks" in mixed, mixed
    assert "1/2 with compressed rows" in mixed, mixed

    # Quiet col24=1 CLI compatibility alias -> colbits=1 (no deprecation note).
    col24_aliased = run(binary, case("col24-alias"),
        "single_copy=1 col24=1 host_check=1",
        expect_transfers=False)
    assert re.search(r"packed CSR: [1-9]\d*/\d+ blocks with \d+(?:\.\.\d+)?-bit columns",
                     col24_aliased), col24_aliased
    assert "deprecated" not in col24_aliased, col24_aliased

    # Deprecated row16=1 CLI compatibility alias -> rowbits=1, plus warning
    # fallback to raw uint32 rows when tile_index=0 prevents rowbits.
    aliased = run(binary, case("row16-alias"),
        "single_copy=1 colbits=1 row16=1 host_check=1",
        expect_transfers=False, expect_all_rowbits=True)
    assert "aliasing row16=1 to rowbits=1" in aliased, aliased
    skipped = run(binary, case("row16-notile"),
        "single_copy=1 colbits=1 row16=1 tile_index=0 host_check=1",
        expect_transfers=False)
    assert "aliasing row16=1 to rowbits=1" in skipped, skipped
    assert "warning: row16=1 was aliased to rowbits=1, but tile_index" in skipped, skipped
    assert "no row compression will be used" in skipped, skipped

    # Power-of-two block widths (colbits_snap): ~33.7k-column greedy
    # blocks snap to 2^15. Default is off (colbits_snap=0) for both
    # resident and already-streamable runs (automatic rescue only triggers
    # when snapping keeps a borderline matrix resident or rescues an
    # unstreamable plan); explicit colbits_snap=0.15 snaps forward blocks
    # in both single-copy and two-copy modes, and reports cleanly when no
    # block qualifies.
    snap_nnz = 1330000
    snap_res_default = run(
        binary, case("colbits-snap-resident-default"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=1",
        block_nnz=snap_nnz, expect_transfers=False, expect_all_rowbits=True)
    assert "power-of-two block widths off (colbits_snap=0)" in snap_res_default, snap_res_default
    snap_str_default = run(
        binary, case("colbits-snap-streamed-default"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1 "
        "stream_frac=0.8 stream_slots=2",
        block_nnz=snap_nnz, expect_transfers=True, expect_all_rowbits=True)
    assert "power-of-two block widths off (colbits_snap=0)" in snap_str_default, snap_str_default
    snap_explicit = run(
        binary, case("colbits-snap-explicit"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=1 colbits_snap=0.15",
        block_nnz=snap_nnz, expect_transfers=False, expect_all_rowbits=True)
    m = re.search(r"colbits: (\d+)/(\d+) forward blocks snapped", snap_explicit)
    assert m and 0 < int(m[1]) <= int(m[2]), snap_explicit
    snap_noqual = run(
        binary, case("colbits-snap-no-qualify"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=1 colbits_snap=0.15",
        block_nnz=1000000, expect_transfers=False, expect_all_rowbits=True)
    assert "requested, but no forward block qualified for snapping" in snap_noqual, snap_noqual
    snap_two = run(
        binary, case("colbits-snap-two-copy"),
        "single_copy=0 colbits=1 rowbits=1 tile_index=1 host_check=1 "
        "stream_frac=1.0 stream_slots=2 colbits_snap=0.15",
        block_nnz=snap_nnz, expect_transfers=True, expect_all_rowbits=True)
    m2 = re.search(r"colbits: (\d+)/(\d+) forward blocks snapped", snap_two)
    assert m2 and 0 < int(m2[1]) <= int(m2[2]), snap_two
    unsnapped = run(
        binary, case("colbits-snap-off"),
        "single_copy=1 colbits=1 rowbits=1 tile_index=1 "
        "stream_frac=0.8 stream_slots=2 colbits_snap=0",
        block_nnz=snap_nnz, expect_transfers=True, expect_all_rowbits=True)
    assert "power-of-two block widths off (colbits_snap=0)" in unsnapped, unsnapped

    # Automatic fit rescue (COLBITS_SNAP_RESCUE = 0.15): when colbits_snap= is
    # omitted, snapping rescues both a borderline resident fit and an
    # unstreamable budget, while explicit colbits_snap=0 suppresses the rescue.
    # The exact integer-MiB max_gpu_mem boundaries depend on vector size (VBITS).
    vbits_m = re.search(r"using VBITS=(\d+)", snap_res_default)
    if vbits_m and int(vbits_m[1]) == 128:
        rescue_res = run(
            binary, case("colbits-snap-rescue-resident"),
            "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=0 "
            "max_gpu_mem=22",
            block_nnz=snap_nnz, expect_transfers=False, expect_all_rowbits=True)
        assert "fit rescue to stay resident" in rescue_res, rescue_res
        rescue_str = run(
            binary, case("colbits-snap-rescue-stream"),
            "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=1 "
            "max_gpu_mem=18",
            block_nnz=snap_nnz, expect_transfers=True, expect_all_rowbits=True)
        assert "fit rescue to stream" in rescue_str, rescue_str
        rescue_off = run(
            binary, case("colbits-snap-rescue-suppressed"),
            "single_copy=1 colbits=1 rowbits=1 tile_index=1 host_check=1 "
            "max_gpu_mem=18 colbits_snap=0",
            block_nnz=snap_nnz, expect_transfers=False, expect_all_rowbits=True)
        assert "power-of-two block widths off (colbits_snap=0)" in rescue_off, rescue_off
        assert "cannot stream the matrix" in rescue_off, rescue_off
        assert "colbits_snap=0.15 may help" in rescue_off, rescue_off
    print("PASS all packed Lanczos integration checks", flush=True)


if __name__ == "__main__":
    main()
