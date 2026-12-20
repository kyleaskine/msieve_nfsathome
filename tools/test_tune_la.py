#!/usr/bin/env python3
"""Checks for tools/tune_report.py and tools/tune_la.sh; no GPU access.

The decision tests build results.tsv files by hand. The integration test
runs the real tune on two tiny synthetic matrices with a fake msieve (it
prints a GPU memory plan and progress at set rates) and a fake
nvidia-smi, and checks the follow-ups, reruns and la_defaults.txt. It
needs gcc (for synthmat) and takes about two minutes.

Run: python3 tools/test_tune_la.py
"""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.dont_write_bytecode = True      # no tools/__pycache__
import tune_report  # noqa: E402

HEADER = ("size ncols weight vbits setting status dims_per_sec eta_full ms_per_iter "
          "sparse_mb streamed_mb copied_mib_per_iter peak_vram_mib base_vram_mib run_dir "
          "peak_rss_mib host_mem_mib gpu_blocks_mb gpu_needed_mb args").split()


def row(size, vbits, setting, rate, args, ncols=7000000, sparse=1000, streamed=0,
        blocks: "float | None" = 9000, needed: "float | None" = 3000.0, status=None):
    values = dict.fromkeys(HEADER, "-")
    values.update({"size": size, "ncols": str(ncols), "weight": "103.59",
                   "vbits": str(vbits), "setting": setting,
                   "status": status or ("OK" if rate else "NOFIT"),
                   "dims_per_sec": str(rate) if rate else "-", "sparse_mb": str(sparse),
                   "streamed_mb": str(streamed),
                   "gpu_blocks_mb": "-" if blocks is None else str(blocks),
                   "gpu_needed_mb": "-" if needed is None else str(needed), "args": args})
    return "\t".join(values[h] for h in HEADER)


def tune_dir(tmp, rows, environment=""):
    d = Path(tmp)
    (d / "results.tsv").write_text("\t".join(HEADER) + "\n" + "\n".join(rows) + "\n")
    (d / "environment.txt").write_text(environment)
    return d


class Decisions(unittest.TestCase):
    def test_followups(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [row("25M", 128, "single", 300, "single_copy=1", streamed=4000),
                    row("25M", 128, "single-colbits", 400, "single_copy=1 colbits=1", streamed=1000),
                    row("25M", 128, "two-colbits", 350, "colbits=1", streamed=2000),
                    row("7M", 128, "single", 900, "single_copy=1")]
            d = tune_dir(tmp, rows)
            # Resident baselines still try rowbits (lower DRAM reads), but never
            # host_check once the best layout fits on the card.
            self.assertEqual(tune_report.Tune(d).followup("7M", "128"),
                             ("single-rowbits", "single_copy=1 rowbits=1"))
            rows.append(row("7M", 128, "single-rowbits", 950, "single_copy=1 rowbits=1"))
            d = tune_dir(tmp, rows)
            self.assertIsNone(tune_report.Tune(d).followup("7M", "128"))
            self.assertEqual(tune_report.Tune(d).followup("25M", "128"),
                             ("single-colbits-rowbits", "single_copy=1 colbits=1 rowbits=1"))
            # Rowbits did not improve throughput, even though it fit.
            rows.append(row("25M", 128, "single-colbits-rowbits", 390,
                            "single_copy=1 colbits=1 rowbits=1"))
            d = tune_dir(tmp, rows)
            self.assertEqual(tune_report.Tune(d).followup("25M", "128"),
                             ("single-colbits-hc", "single_copy=1 colbits=1 host_check=1"))
            rows.append(row("25M", 128, "single-colbits-hc", 410,
                            "single_copy=1 colbits=1 host_check=1", streamed=900))
            d = tune_dir(tmp, rows)
            self.assertIsNone(tune_report.Tune(d).followup("25M", "128"))

    def test_followup_skips_host_check_when_resident_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Borderline matrix: raw streams, colbits fits resident and is faster.
            # Follow-up tests rowbits on top of colbits (not the slower streamed
            # raw baseline), and skips host_check because the winner fits.
            rows = [row("22M", 128, "single", 480, "single_copy=1", streamed=3500),
                    row("22M", 128, "single-colbits", 675, "single_copy=1 colbits=1", streamed=0)]
            self.assertEqual(tune_report.Tune(tune_dir(tmp, rows)).followup("22M", "128"),
                             ("single-colbits-rowbits", "single_copy=1 colbits=1 rowbits=1"))
            rows.append(row("22M", 128, "single-colbits-rowbits", 750,
                            "single_copy=1 colbits=1 rowbits=1", streamed=0))
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, rows)).followup("22M", "128"))
            # Streamed baseline where rowbits eliminates streaming and wins:
            # host_check is skipped since the winning layout is now resident.
            rows = [row("25M", 128, "single-colbits", 400, "single_copy=1 colbits=1", streamed=500),
                    row("25M", 128, "single-colbits-rowbits", 520,
                        "single_copy=1 colbits=1 rowbits=1", streamed=0)]
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, rows)).followup("25M", "128"))

    def test_followup_tries_other_copy_mode_when_resident_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Single copy fits resident and beats streamed two copies, but
            # rowbits (and host_check if still streaming) may bring two copies
            # onto the card where it can win on small-L2 GPUs.
            rows = [row("14M", 128, "single-colbits", 600, "single_copy=1 colbits=1", streamed=0),
                    row("14M", 128, "two", 300, "", streamed=2000),
                    row("14M", 128, "two-colbits", 400, "colbits=1", streamed=800)]
            self.assertEqual(tune_report.Tune(tune_dir(tmp, rows)).followup("14M", "128"),
                             ("single-colbits-rowbits", "single_copy=1 colbits=1 rowbits=1"))
            rows.append(row("14M", 128, "single-colbits-rowbits", 650,
                            "single_copy=1 colbits=1 rowbits=1", streamed=0))
            self.assertEqual(tune_report.Tune(tune_dir(tmp, rows)).followup("14M", "128"),
                             ("two-colbits-rowbits", "colbits=1 rowbits=1"))
            # If two-colbits-rowbits still streams, follow up with host_check.
            still = rows + [row("14M", 128, "two-colbits-rowbits", 500,
                                "colbits=1 rowbits=1", streamed=200)]
            self.assertEqual(tune_report.Tune(tune_dir(tmp, still)).followup("14M", "128"),
                             ("two-colbits-rowbits-hc", "colbits=1 rowbits=1 host_check=1"))
            still.append(row("14M", 128, "two-colbits-rowbits-hc", 680,
                             "colbits=1 rowbits=1 host_check=1", streamed=0))
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, still)).followup("14M", "128"))
            # If two-colbits-rowbits already fits resident, skip host_check.
            fits = rows + [row("14M", 128, "two-colbits-rowbits", 700,
                               "colbits=1 rowbits=1", streamed=0)]
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, fits)).followup("14M", "128"))
            # When the other copy mode's fastest setting already fits resident
            # (while a slower raw setting streams), rowbits goes to the faster
            # resident setting (two-colbits), not the slower streamed raw two.
            res_other = [
                row("14M", 128, "single-colbits", 600, "single_copy=1 colbits=1", streamed=0),
                row("14M", 128, "single-colbits-rowbits", 650,
                    "single_copy=1 colbits=1 rowbits=1", streamed=0),
                row("14M", 128, "two-colbits", 450, "colbits=1", streamed=0),
                row("14M", 128, "two", 300, "", streamed=2000),
            ]
            self.assertEqual(tune_report.Tune(tune_dir(tmp, res_other)).followup("14M", "128"),
                             ("two-colbits-rowbits", "colbits=1 rowbits=1"))
            res_other.append(row("14M", 128, "two-colbits-rowbits", 500,
                                 "colbits=1 rowbits=1", streamed=0))
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, res_other)).followup("14M", "128"))

    def test_followup_when_nothing_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [row("36M", 256, "single", None, "single_copy=1"),
                    row("36M", 256, "single-colbits", None, "single_copy=1 colbits=1")]
            d = tune_dir(tmp, rows)
            self.assertEqual(tune_report.Tune(d).followup("36M", "256"),
                             ("single-colbits-rowbits-hc", tune_report.LEAN))
            rows.append(row("36M", 256, "single-colbits-rowbits-hc", None,
                            tune_report.LEAN))
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, rows)).followup("36M", "256"))
            # if LEAN hit NORAM, dropping rowbits needs more RAM and should not run
            rows[-1] = row("36M", 256, "single-colbits-rowbits-hc", None,
                           tune_report.LEAN, status="NORAM")
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, rows)).followup("36M", "256"))
            # if LEAN was SKIP (e.g. -B prebuilt without rowbits or >31 nnz/row),
            # fall back to single_copy=1 colbits=1 host_check=1
            rows[-1] = row("36M", 256, "single-colbits-rowbits-hc", None,
                           tune_report.LEAN, status="SKIP")
            self.assertEqual(tune_report.Tune(tune_dir(tmp, rows)).followup("36M", "256"),
                             ("single-colbits-hc", tune_report.LEAN_NO_ROWBITS))
            rows.append(row("36M", 256, "single-colbits-hc", None,
                            tune_report.LEAN_NO_ROWBITS))
            self.assertIsNone(tune_report.Tune(tune_dir(tmp, rows)).followup("36M", "256"))
            # out of host RAM: host_check would not help
            d = tune_dir(tmp, [row("36M", 256, "single", None, "single_copy=1",
                                   status="NORAM")])
            self.assertIsNone(tune_report.Tune(d).followup("36M", "256"))

    def test_followup_on_top_of_rowbits_when_it_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("45M", 128, "single-colbits", 150, "single_copy=1 colbits=1", streamed=9000),
                row("45M", 128, "single-colbits-rowbits", 170, "single_copy=1 colbits=1 rowbits=1",
                    streamed=7000)])
            self.assertEqual(tune_report.Tune(d).followup("45M", "128"),
                             ("single-colbits-rowbits-hc",
                              "single_copy=1 colbits=1 rowbits=1 host_check=1"))

    def test_rowbits_followup_respects_tile_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = "single_copy=1 tile_index=0"
            d = tune_dir(tmp, [row("25M", 128, "single", 100, args, streamed=500)])
            self.assertEqual(tune_report.Tune(d).followup("25M", "128"),
                             ("single-hc", args + " host_check=1"))

    def test_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [row("7M", 128, "a", 1000, "single_copy=1"),
                    row("7M", 128, "b", 990, "single_copy=1 colbits=1"),
                    row("7M", 128, "c", 900, ""),
                    row("7M", 256, "d", 950, "single_copy=1"),
                    row("7M", 256, "e", 800, "colbits=1")]
            d = tune_dir(tmp, rows)
            picked = [(c.vbits, c.setting) for c in tune_report.Tune(d).repeats("7M", 3)]
            self.assertEqual(picked, [("128", "a"), ("128", "b")])
            # b already has two runs; a is still close to it
            rows.append(row("7M", 128, "b", 1000, "single_copy=1 colbits=1"))
            d = tune_dir(tmp, rows)
            picked = [(c.vbits, c.setting) for c in tune_report.Tune(d).repeats("7M", 3)]
            self.assertEqual(picked, [("128", "a")])

    def test_tie_goes_to_smaller_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            # MB needed decides, not the GPU memory used (which counts
            # staging buffers) or what streamed
            rows = [row("7M", 128, "single", 1000, "single_copy=1", sparse=2000, needed=3000),
                    row("7M", 128, "single-colbits", 995, "single_copy=1 colbits=1", sparse=2100,
                        needed=2300)]
            d = tune_dir(tmp, rows)
            self.assertEqual(getattr(tune_report.Tune(d).winner("7M", "128"), "setting", None), "single-colbits")
            rows.append(row("7M", 128, "two", 1020, "", needed=6000))
            d = tune_dir(tmp, rows)
            self.assertEqual(getattr(tune_report.Tune(d).winner("7M", "128"), "setting", None), "two")
            # host_check leaves the matrix as it is but streams less
            d = tune_dir(tmp, [
                row("35M", 128, "rowbits", 323.3, "single_copy=1 colbits=1 rowbits=1",
                    needed=11988, streamed=7650),
                row("35M", 128, "rowbits-hc", 323.4,
                    "single_copy=1 colbits=1 rowbits=1 host_check=1", needed=11988,
                    streamed=7294)])
            self.assertEqual(getattr(tune_report.Tune(d).winner("35M", "128"), "setting", None),
                             "rowbits-hc")

    def test_vbits_must_run_at_the_largest_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("7M", 128, "single", 3000, "single_copy=1"),
                row("7M", 256, "single", 3300, "single_copy=1"),
                row("45M", 128, "single", 180, "single_copy=1", ncols=45000000),
                row("45M", 256, "single", None, "single_copy=1", ncols=45000000)])
            self.assertEqual(tune_report.Tune(d).choose_vbits()[0], "128")
            d = tune_dir(tmp, [
                row("7M", 128, "single", 3300, "single_copy=1"),
                row("7M", 256, "single", 3000, "single_copy=1"),
                row("45M", 128, "single", 180, "single_copy=1", ncols=45000000),
                row("45M", 256, "single", 190, "single_copy=1", ncols=45000000)])
            # 45M dominates the total time
            self.assertEqual(tune_report.Tune(d).choose_vbits()[0], "256")

    def test_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, colbits, rowbits = "single_copy=1", "single_copy=1 colbits=1", \
                "single_copy=1 colbits=1 rowbits=1"
            rows = []
            for size, p, winner in (("7M", 0.3, raw), ("14M", 0.6, raw), ("25M", 1.4, colbits),
                                    ("35M", 2.5, colbits), ("45M", 4.0, rowbits)):
                rows.append(row(size, 128, "single", 100, raw, blocks=1000, needed=p * 1000))
                if winner != raw:
                    rows.append(row(size, 128, "w", 200, winner, blocks=1000))
            rows.append(row("60M", 128, "single", None, raw, blocks=1000, needed=9000))
            d = tune_dir(tmp, rows, "name, memory.total [MiB], memory.used [MiB], "
                         "driver_version, compute_cap\nTest GPU, 12227 MiB, 0 MiB, 1, 12.0\n"
                         "WDDM: yes (/dev/dxg)\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tune_report.main(["", "report", str(d)]), 0)
            lines = (d / "la_defaults.txt").read_text().splitlines()
            self.assertEqual([l for l in lines if l.startswith("rule ")], [
                "rule 0.000 1.000 single_copy=1",
                "rule 1.000 3.162 single_copy=1 colbits=1",
                # not past 60M, where nothing fit
                "rule 3.162 9.000 single_copy=1 colbits=1 rowbits=1"])
            self.assertIn("nofit 60M 7000000 103.59 9.000 NOFIT", lines)
            self.assertIn("gpu Test GPU", lines)
            self.assertIn("build make all CUDA=120 VBITS=128", lines)
            self.assertIn("LIBRARY_PATH", (d / "report.txt").read_text())

    def test_nofit_with_a_host_ram_failure_ends_the_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            colbits = "single_copy=1 colbits=1"
            d = tune_dir(tmp, [
                row("25M", 128, "single", 100, "single_copy=1", blocks=1000, needed=1400),
                row("25M", 128, "single-colbits", 200, colbits, blocks=1000),
                row("60M", 128, "single", None, "single_copy=1", blocks=1000, needed=9000),
                row("60M", 128, "single-colbits", None, colbits),
                row("60M", 128, "single-colbits-rowbits-hc", None, tune_report.LEAN,
                    status="NORAM")])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            lines = (d / "la_defaults.txt").read_text().splitlines()
            self.assertIn("nofit 60M 7000000 103.59 9.000 NOFIT/NORAM", lines)
            self.assertIn("rule 0.000 9.000 single_copy=1 colbits=1", lines)

    def test_followup_replaces_a_flag_set_to_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [row("45M", 128, "nopack", 150,
                                   "single_copy=1 colbits=1 col24=0 rowbits=0 host_check=0",
                                   streamed=9000)])
            tune = tune_report.Tune(d)
            self.assertEqual(getattr(tune.winner("45M", "128"), "args", None),
                             frozenset(["single_copy=1", "colbits=1"]))
            self.assertEqual(tune.followup("45M", "128"),
                             ("nopack-rowbits",
                              "single_copy=1 colbits=1 col24=0 host_check=0 rowbits=1"))

    def test_install_needs_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            # two copies only: no single_copy=1 run, so no fit ratio
            d = tune_dir(Path(tmp), [row("7M", 128, "two", 900, "")])
            dest = Path(tmp) / "dest"
            dest.mkdir()
            (dest / "la_defaults.txt").write_text("good\n")
            out = subprocess.run(["bash", str(TOOLS / "tune_la.sh"), "-r", str(d), "-L", str(dest)],
                                 stdout=subprocess.PIPE, text=True, check=True).stdout
            self.assertIn("has no rules", out)
            self.assertEqual((dest / "la_defaults.txt").read_text(), "good\n")
            self.assertFalse((dest / "la_defaults.txt.prev").exists())

    def test_results_from_before_the_args_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            log_dir = d / "job" / "bench" / "7M-v128-single-20261011-012215"
            log_dir.mkdir(parents=True)
            (log_dir / "msieve.log").write_text(
                "Sun Oct 11 01:22:21 2026  GPU memory: 11015 MB free, 748 MB for vectors, "
                "10161 MB for sparse matrix blocks (2718 MB needed)\n")
            old = HEADER[:15]
            # an absolute run_dir from another machine, found by its name
            values = ["7M", "7000000", "103.59", "128", "single", "OK", "3117.0", "0h37m",
                      "40.8", "2704.3", "0.0", "-", "6195", "2450",
                      "/elsewhere/job/bench/7M-v128-single-20261011-012215"]
            (d / "results.tsv").write_text("\t".join(old) + "\n" + "\t".join(values) + "\n")
            (d / "environment.txt").write_text("setting single: single_copy=1\n")
            tune = tune_report.Tune(d)
            self.assertEqual(getattr(tune.winner("7M", "128"), "args_str", None), "single_copy=1")
            self.assertAlmostEqual(tune.fit_ratio("7M", "128") or 0.0, 2718 / 10161)

    def test_removed_row16_is_listed_but_never_chosen(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("35M", 128, "single", 243.0, "single_copy=1", blocks=6743, needed=17379),
                row("35M", 128, "single-col24", 315.9, "single_copy=1 col24=1",
                    blocks=6743, needed=14186),
                row("35M", 128, "single-col24-row16-hc", 327.4,
                    "single_copy=1 col24=1 row16=1 host_check=1",
                    blocks=7277, needed=11988)])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            self.assertEqual(getattr(tune_report.Tune(d).winner("35M", "128"), "setting", None),
                             "single-col24")
            report = (d / "report.txt").read_text()
            self.assertIn("row16 removed, not chosen", report)
            defaults = (d / "la_defaults.txt").read_text().splitlines()
            self.assertEqual([l for l in defaults if l.startswith("rule ")],
                             ["rule 0.000 inf single_copy=1 col24=1"])
            self.assertTrue(all("row16" not in l for l in defaults))

    def test_unknown_args_are_never_chosen(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            old = HEADER[:15]
            values = ["7M", "7000000", "103.59", "128", "{}", "OK", "{}", "-", "-", "2000",
                      "0.0", "-", "-", "-", "-"]
            lines = ["\t".join(old)] + [
                "\t".join(values).format(name, rate) for name, rate in (("nnz", 1200),
                                                                        ("single", 1000))]
            (d / "results.tsv").write_text("\n".join(lines) + "\n")
            # the tune was run again without -A nnz=...
            (d / "environment.txt").write_text("setting single: single_copy=1\n")
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            self.assertEqual(getattr(tune_report.Tune(d).winner("7M", "128"), "setting", None), "single")
            self.assertIn("args unknown, not chosen", (d / "report.txt").read_text())

    def test_settings_from_the_first_definition(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [], "host: a\nsetting nnz: block_nnz=1\n\n"
                         "run again in this directory:\nhost: b\nsetting nnz: colbits=1\n")
            env, settings = tune_report.read_environment(d)
            self.assertEqual((env["host"], settings["nnz"]), ("b", "block_nnz=1"))

    def test_rerun_only_this_tunes_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [row("7M", 64, "single", 1000, "single_copy=1"),
                    row("7M", 128, "nnz", 995, "single_copy=1 block_nnz=1"),
                    # run again with -v 128 and nnz redefined
                    row("7M", 128, "single", 1000, "single_copy=1"),
                    row("7M", 128, "nnz", 700, "single_copy=1 colbits=1")]
            d = tune_dir(tmp, rows)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                tune_report.main(["", "repeats", str(d), "7M", "3", "2"])
            self.assertEqual(out.getvalue(), "")
            labels = sorted(c.label for c in tune_report.Tune(d).at("7M", "128"))
            self.assertEqual(labels, ["nnz [single_copy=1 block_nnz=1]",
                                      "nnz [single_copy=1 colbits=1]", "single"])

    def test_a_host_ram_failure_does_not_end_a_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("7M", 128, "single", 900, "single_copy=1", blocks=1000, needed=500),
                row("60M", 128, "single", None, "single_copy=1", status="NORAM",
                    blocks=1000, needed=9000)])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            lines = (d / "la_defaults.txt").read_text().splitlines()
            self.assertIn("failed 60M 7000000 103.59 9.000 NORAM", lines)
            self.assertIn("rule 0.000 inf single_copy=1", lines)

    def test_same_fit_ratio_one_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 7M and 9M have the same fit ratio but different winners:
            # the larger size's winner gets it
            d = tune_dir(tmp, [
                row("7M", 128, "single", 900, "single_copy=1", needed=500),
                row("7M", 128, "two", 950, "", needed=900),
                row("9M", 128, "single", 800, "single_copy=1", ncols=9000000, needed=500),
                row("9M", 128, "two", 700, "", ncols=9000000, needed=900)])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            lines = (d / "la_defaults.txt").read_text().splitlines()
            self.assertEqual([l for l in lines if l.startswith("rule ")],
                             ["rule 0.000 inf single_copy=1"])
            # the point line for an empty ARGS has no trailing space
            self.assertIn("point 7M 7000000 103.59 0.056 950.0 1 two", lines)

    def test_failure_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("7M", 128, "single", None, "single_copy=1", status="FAIL",
                    blocks=None, needed=None),
                row("7M", 128, "two", 900, ""),
                row("9M", 128, "single", None, "single_copy=1", status="OK",
                    ncols=9000000)])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            report = (d / "report.txt").read_text()
            self.assertIn("no fit ratio for 7M (its single_copy=1 run logged no GPU memory "
                          "plan (FAIL))", report)
            self.assertIn("did not run at 9M (NORATE", report)
            self.assertIn("failed 9M 9000000 103.59 0.333 NORATE",
                          (d / "la_defaults.txt").read_text().splitlines())

    def test_vbits_totals_match_the_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = tune_dir(tmp, [
                row("7M", 64, "single", 5000, "single_copy=1"),
                row("7M", 128, "single", 3000, "single_copy=1"),
                row("7M", 256, "single", 3300, "single_copy=1"),
                row("45M", 128, "single", 200, "single_copy=1", ncols=45000000),
                row("45M", 256, "single", 180, "single_copy=1", ncols=45000000)])
            with contextlib.redirect_stdout(io.StringIO()):
                tune_report.main(["", "report", str(d)])
            report = (d / "report.txt").read_text()
            self.assertIn("VBITS 64   ran at 1 of 2 sizes (not 45M); at most 0.0% behind the "
                          "fastest; not compared on time", report)
            self.assertIn("63h09m for one solve at each size  <- build this", report)
            self.assertIn("70h02m for one solve at each size\n", report)


class Reader(unittest.TestCase):
    """msieve's reader (common/lanczos/gpu/la_defaults.c) on files
    tune_report.py writes"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exe = Path(self.tmp.name) / "test_la_defaults"
        repo = TOOLS.parent
        subprocess.run(["gcc", "-O2", "-Wall", "-Werror", "-I", str(repo / "common/lanczos/gpu"),
                        "-o", str(self.exe), str(TOOLS / "test_la_defaults.c"),
                        str(repo / "common/lanczos/gpu/la_defaults.c")], check=True)

    def read(self, path, gpu, vbits, *ratios):
        out = subprocess.run([str(self.exe), str(path), gpu, str(vbits)] +
                             [str(r) for r in ratios],
                             stdout=subprocess.PIPE, text=True, check=True).stdout
        return out.splitlines()

    def test_rules_from_a_tune(self):
        d = Path(self.tmp.name) / "tune"
        d.mkdir()
        raw, colbits, rowbits = "single_copy=1", "single_copy=1 colbits=1", \
            "single_copy=1 colbits=1 rowbits=1 host_check=1"
        rows = []
        for size, p, winner in (("7M", 0.3, raw), ("25M", 1.4, colbits), ("45M", 4.0, rowbits)):
            rows.append(row(size, 128, "single", 100, raw, blocks=1000, needed=p * 1000))
            if winner != raw:
                rows.append(row(size, 128, "w", 200, winner, blocks=1000))
        rows.append(row("60M", 128, "single", None, raw, blocks=1000, needed=9000))
        tune_dir(d, rows, "name, memory.total [MiB], memory.used [MiB], "
                 "driver_version, compute_cap\nTest GPU, 12227 MiB, 0 MiB, 1, 12.0\n")
        with contextlib.redirect_stdout(io.StringIO()):
            tune_report.main(["", "report", str(d)])
        path = d / "la_defaults.txt"
        self.assertEqual(self.read(path, "Test GPU", 128, 0.5, 1.0, 2.37, 5, 9, 20), [
            raw, colbits, rowbits, rowbits, "past 9", "past 9"])
        self.assertEqual(self.read(path, "", 128, 0.5), [raw])
        self.assertEqual(self.read(path, "Other GPU", 128, 0.5), [
            "not used: %s was tuned on a Test GPU, not this Other GPU" % path])
        self.assertEqual(self.read(path, "Test GPU", 256, 0.5), [
            "not used: %s has no settings for VBITS=256 (tuned: VBITS 128); its build: "
            "make all CUDA=120 VBITS=128" % path])

    def test_two_copies_and_other_arguments(self):
        path = Path(self.tmp.name) / "la_defaults.txt"
        path.write_text("format 1\ngpu G\n\nvbits 256\nrule 0.000 1.000\n"
                        # quiet compatibility alias: col24=1 -> colbits=1
                        "rule 1.000 2.000 single_copy=1 block_nnz=1000 col24=1\n"
                        "rule 2.000 3.000 single_copy=1 col24=0 colbits=0 rowbits=1 row16=0\n"
                        "rule 3.000 3.250 single_copy=1 col24=1 colbits=0\n"
                        "rule 3.250 3.500 single_copy=1 colbits=1 rowbits=1\n"
                        "rule 3.500 4.000 single_copy=1 row16=1 rowbits=0\n"
                        # compatibility alias: old la_defaults.txt with row16=1 -> rowbits=1
                        "rule 4.000 inf single_copy=1 row16=1\n")
        # inf: no GPU memory left for the matrix, still in the last rule
        self.assertEqual(self.read(path, "G", 256, 0.5, 1.5, 2.5, 3.1, 3.3, 3.75, 4.5, "inf"), [
            "(msieve defaults: two copies)", "single_copy=1 colbits=1 | block_nnz=1000",
            "single_copy=1 rowbits=1", "single_copy=1", "single_copy=1 colbits=1 rowbits=1",
            "single_copy=1", "single_copy=1 rowbits=1", "single_copy=1 rowbits=1"])
        # CUDA's name is cut to 31 characters
        long = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        path.write_text("format 1\ngpu %s\n\nvbits 128\nrule 0.000 inf single_copy=1\n" % long)
        self.assertEqual(self.read(path, long[:31], 128, 0.5), ["single_copy=1"])
        self.assertEqual(self.read(path, long, 128, 0.5), ["single_copy=1"])
        # the warning past the rules names the nofit size they end at,
        # not a lower one
        path.write_text("format 1\n\nvbits 128\nnofit 7M 7000000 103.59 0.800 NOFIT\n"
                        "nofit 60M 60000000 103.59 9.000 NOFIT\n"
                        "rule 0.000 9.000 single_copy=1\n")
        self.assertEqual(self.read(path, "", 128, 10), ["past 9"])
        path.write_text("format 2\n")
        self.assertEqual(self.read(path, "G", 256, 0.5), [
            "not used: %s has format 2; this msieve reads format 1" % path])


FAKE_MSIEVE = r'''#!/usr/bin/env python3
import json, os, signal, sys, time
args = sys.argv[1:]
opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("-")}
run = os.path.dirname(opt["-s"])
label = os.readlink(os.path.join(run, "msieve.dat.mat")).rsplit("msieve.dat.mat.", 1)[1]
vbits = os.path.basename(os.path.dirname(os.path.abspath(__file__)))[1:]
nc2 = " ".join(sorted(t for t in opt["-nc2"].split()
                     if t not in ("skip_matbuild=1", "la_defaults=0")))
spec = json.load(open(os.environ["FAKE_TUNE_SPEC"]))
rate, sparse, streamed, blocks, needed = spec.get("%s %s %s" % (label, vbits, nc2),
                                                  [500, 1000, 0, 9000, 1000])
with open(opt["-l"], "a") as log:
    log.write("using VBITS=%s\n" % vbits)
    if "colbits=1" in nc2.split() and not os.environ.get("FAKE_IGNORE_COLBITS"):
        log.write("packed CSR: 5/5 blocks with 16..20-bit columns, 0/5 with compressed rows; "
                  "100.0 MiB saved across all blocks\n")
    if "rowbits=1" in nc2.split() and not os.environ.get("FAKE_IGNORE_ROWBITS"):
        log.write("SpMV row bitstream: 5/5 blocks\n")
    log.write("GPU memory: 11000 MB free, 1000 MB for vectors, %d MB for sparse matrix "
              "blocks (%d MB needed)\n" % (blocks, needed))
print("sparse matrix memory use: %.1f MB" % sparse)
print("streamed from host memory: %.1f MB" % streamed, flush=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
start = time.time()
while True:
    sys.stderr.write("linear algebra completed %d of 1000000000 dimensions (0.0%%, ETA 9h 0m)\r"
                     % int(rate * (time.time() - start)))
    sys.stderr.flush()
    time.sleep(0.02)
'''

FAKE_NVIDIA_SMI = r'''#!/bin/sh
case "$*" in
    *name,memory.total*)
        echo "name, memory.total [MiB], memory.used [MiB], driver_version, compute_cap, pcie.link.gen.max, pcie.link.width.max"
        echo "Fake GPU, 12227 MiB, 100 MiB, 1.0, 12.0, 5, 16" ;;
    *) echo 100 ;;
esac
'''


class Integration(unittest.TestCase):
    def test_tune_with_fake_msieve(self):
        with tempfile.TemporaryDirectory(prefix="tune-test-") as tmp:
            root = Path(tmp)
            commands = root / "commands"
            commands.mkdir()
            (commands / "nvidia-smi").write_text(FAKE_NVIDIA_SMI)
            (commands / "nvidia-smi").chmod(0o755)
            (root / "bin" / "v128").mkdir(parents=True)
            fake = root / "bin" / "v128" / "msieve"
            fake.write_text(FAKE_MSIEVE)
            fake.chmod(0o755)
            raw, colbits = "single_copy=1", "colbits=1 single_copy=1"
            spec = {
                # fits: two equal settings, rerun once each (the others are
            # more than 10% apart)
                "0.02M 128 " + raw: [1000, 3000, 0, 9000, 3000],
                "0.02M 128 " + colbits: [1000, 2300, 0, 9000, 2300],
                # Rowbits is faster than raw on the streamed matrix.
                "0.04M 128 " + raw: [300, 8000, 4000, 8000, 12000],
                "0.04M 128 " + colbits: [400, 8000, 1000, 8000, 9000],
                "0.04M 128 colbits=1 rowbits=1 single_copy=1": [500, 7600, 350, 8000, 8100],
                "0.04M 128 colbits=1 host_check=1 rowbits=1 single_copy=1":
                    [600, 7600, 0, 8300, 8100],
            }
            (root / "spec.json").write_text(json.dumps(spec))
            env = dict(os.environ, FAKE_TUNE_SPEC=str(root / "spec.json"),
                       PATH=str(commands) + os.pathsep + os.environ["PATH"])
            out = root / "out"
            result = subprocess.run(
                ["bash", str(TOOLS / "tune_la.sh"), "-s", "0.02 0.04", "-v", "128",
                 "-c", "single single-colbits", "-T", "4", "-W", "1", "-t", "1",
                 # equal fake rates measure a few % apart on a busy machine
                 "-m", "10",
                 "-B", str(root / "bin"), "-o", str(out), "-L", str(root)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:])
            # installed next to the msieve in -L (never the real source tree)
            self.assertEqual((root / "la_defaults.txt").read_text(),
                             (out / "la_defaults.txt").read_text())
            rows = [line.split("\t") for line in
                    (out / "results.tsv").read_text().splitlines()[1:]]
            runs = [(r[0], r[4]) for r in rows]
            self.assertTrue(all(r[5] == "OK" for r in rows), result.stdout[-3000:])
            # 0.02M is resident: rowbits follow-up runs on whichever of the two
            # equal baselines measured slightly higher, and host_check does not.
            res_rb = [r for r in runs if r[0] == "0.02M" and r[1].endswith("-rowbits")]
            self.assertEqual(len(res_rb), 1, runs)
            self.assertIn(res_rb[0][1], ("single-rowbits", "single-colbits-rowbits"))
            self.assertFalse(any(r[0] == "0.02M" and r[1].endswith("-hc") for r in runs), runs)
            other_runs = [r for r in runs if r != res_rb[0]]
            self.assertEqual(sorted(other_runs), sorted([
                ("0.02M", "single"), ("0.02M", "single-colbits"),
                ("0.02M", "single"), ("0.02M", "single-colbits"),
                ("0.04M", "single"), ("0.04M", "single-colbits"),
                ("0.04M", "single-colbits-rowbits"),
                ("0.04M", "single-colbits-rowbits-hc")]))
            last = next(r for r in rows if r[4] == "single-colbits-rowbits-hc")
            self.assertEqual(last[17:20], ["8300", "8100",
                                           "single_copy=1 colbits=1 rowbits=1 host_check=1"])
            defaults = (out / "la_defaults.txt").read_text().splitlines()
            self.assertIn("recommended_vbits 128", defaults)
            self.assertIn("gpu Fake GPU", defaults)
            rules = [l for l in defaults if l.startswith("rule ")]
            self.assertEqual(rules[-1],
                             "rule 1.000 inf single_copy=1 colbits=1 rowbits=1 host_check=1")
            self.assertEqual((out / "report.txt").read_text().count("<- build this"), 1)
            # report-only mode rewrites the same files
            (out / "la_defaults.txt").unlink()
            subprocess.run(["bash", str(TOOLS / "tune_la.sh"), "-r", str(out)], env=env,
                           stdout=subprocess.DEVNULL, check=True, timeout=60)
            self.assertTrue((out / "la_defaults.txt").exists())
            # A prebuilt binary that ignores rowbits or colbits cannot supply
            # a winning measurement for them. The extra sessions append to the
            # same tune.
            result = subprocess.run(
                ["bash", str(TOOLS / "tune_la.sh"), "-s", "0.02", "-v", "128",
                 "-c", "single", "-A", "ignored=single_copy=1 rowbits=1",
                 "-T", "2", "-W", "1", "-t", "1", "-m", "10", "-P",
                 "-B", str(root / "bin"), "-o", str(out), "-L", str(root)],
                env=dict(env, FAKE_IGNORE_ROWBITS="1"), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
                timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:])
            again = (out / "results.tsv").read_text().splitlines()[1:]
            self.assertEqual(len(again), len(rows) + 2)
            self.assertEqual(again[-1].split("\t")[4:6], ["ignored", "SKIP"])
            result = subprocess.run(
                ["bash", str(TOOLS / "tune_la.sh"), "-s", "0.02", "-v", "128",
                 "-c", "single", "-A", "ignored-cb=single_copy=1 colbits=1",
                 "-T", "2", "-W", "1", "-t", "1", "-m", "10", "-P",
                 "-B", str(root / "bin"), "-o", str(out), "-L", str(root)],
                env=dict(env, FAKE_IGNORE_COLBITS="1"), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
                timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:])
            again = (out / "results.tsv").read_text().splitlines()[1:]
            self.assertEqual(len(again), len(rows) + 4)
            self.assertEqual(again[-1].split("\t")[4:6], ["ignored-cb", "SKIP"])
            environment = (out / "environment.txt").read_text()
            self.assertIn("run again in this directory:", environment)
            self.assertIn("setting single-colbits: single_copy=1 colbits=1", environment)
            # the file it replaced is kept
            self.assertTrue((root / "la_defaults.txt.prev").exists())


if __name__ == "__main__":
    unittest.main()
