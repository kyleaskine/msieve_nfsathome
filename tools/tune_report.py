#!/usr/bin/env python3
"""Decisions for tools/tune_la.sh, from the results.tsv of a tune.

  tune_report.py report DIR
      Write DIR/report.txt and DIR/la_defaults.txt and print the report.
  tune_report.py followup DIR SIZE VBITS [FIRST]
      Print "NAME<TAB>ARGS" for the next follow-up run at this size and
      VBITS, or nothing. Try rowbits on the fastest streamed baseline, then
      try host_check on the faster of the two. If nothing fits, try LEAN
      (falling back to single_copy=1 colbits=1 host_check=1 if rowbits was skipped).
  tune_report.py repeats DIR SIZE PCT [FIRST]
      Print "VBITS<TAB>NAME<TAB>ARGS" for each run at SIZE to repeat: every
      setting run once that is within PCT% of the fastest, overall or at its
      VBITS, when another setting is that close too.

followup and repeats only look at the rows of results.tsv after the first
FIRST (default 0), so a tune run again in the same directory decides from
its own runs.

A setting run more than once counts as the mean of its OK runs. At each
size and VBITS the fastest setting is chosen. Settings within TIE_PCT of
it count as tied, and the tie goes to the one with the smaller matrix (MB
needed in msieve's "GPU memory:" line): on the card it leaves more memory
free, and when streaming it streams less. With the same matrix (host_check
frees a vector, not matrix memory) the one that streams less wins. A setting from before the args
column that environment.txt does not define, or one using a removed format
(row16=1), is listed but never chosen.

VBITS is compiled in, so one VBITS is recommended for every size: one
that ran at the largest size anything ran at, then at the most sizes,
then the least total time for one solve at each size they all ran at.

la_defaults.txt keys the chosen settings on the fit ratio: (MB needed) /
(MB for sparse matrix blocks) in msieve's "GPU memory:" line in the run
with single_copy=1 alone. Up to 1 the unpacked single-copy matrix fits
on the card; above 1 it streams. Rule boundaries lie at 1 when two
neighboring sizes are on either side of it, else at the geometric mean of
their fit ratios. The last rule ends at the lowest fit ratio above the
tuned sizes at which no setting fit on the card (nofit). Sizes that failed
for other reasons, such as host RAM, are listed as failed and do not end
a rule. msieve -nc2 reads the file from next to its executable, or from
la_defaults=FILE (common/lanczos/gpu/la_defaults.c): it computes the fit
ratio from its own plan and applies the rule's single_copy, colbits,
rowbits and host_check to the settings omitted on the command line.
"""

import math
import re
import sys
import time
from pathlib import Path

TIE_PCT = 1.0       # about the run-to-run spread on an idle card
CLOSE_PCT = 3.0     # the tune's default rerun margin, for report notes
BUILTIN_SETTINGS = {   # tune_la.sh's defaults, for tunes without args
    "single": "single_copy=1",
    "single-colbits": "single_copy=1 colbits=1",
    "two": "",
    "two-colbits": "colbits=1",
    # backward-compat names for older pre-args-column results.tsv files
    "single-col24": "single_copy=1 col24=1",
    "two-col24": "col24=1",
}
RAW_SINGLE = frozenset(["single_copy=1"])
LEAN = "single_copy=1 colbits=1 rowbits=1 host_check=1"
LEAN_NO_ROWBITS = "single_copy=1 colbits=1 host_check=1"
# the storage flags msieve also takes as =0: the same as leaving them out
# here (the tune passes la_defaults=0 through bench_la.sh); col24=0 and
# row16=0 kept for backward-compat parsing of older results.tsv files
FLAG_NAMES = ("single_copy", "colbits", "rowbits", "host_check")
OFF_FLAGS = frozenset(n + "=0" for n in FLAG_NAMES) | {"col24=0", "row16=0"}
# removed formats: historical runs are listed in report.txt, never chosen
REMOVED_FLAGS = frozenset(["row16=1"])
GPU_MEMORY = re.compile(r"GPU memory: \d+ MB free, \d+ MB for vectors, "
                        r"(\d+) MB for sparse matrix blocks \((\d+) MB needed\)")
INF = float("inf")


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def hours_text(hours):
    minutes = int(round(hours * 60))
    return "%dh%02dm" % (minutes // 60, minutes % 60)


def ratio_text(p, digits=2):
    return "inf" if p == INF else "%.*f" % (digits, p)


def is_nofit(status):
    """A size's '/'-joined statuses: nothing fit on the card. Runs that
    ran out of host RAM or crashed say nothing either way; NORATE ran."""
    statuses = set(status.split("/"))
    return "NOFIT" in statuses and statuses <= {"NOFIT", "NORAM", "FAIL"}


def with_flag(args_str, name):
    """args_str with NAME=1, replacing any NAME= already there"""
    kept = [t for t in args_str.split() if not t.startswith(name + "=")]
    return " ".join(kept + [name + "=1"])


def read_environment(tune_dir):
    """(fields of environment.txt, {setting name: args}). A tune run again
    in the same directory appends to the file: the machine fields come
    from the last run, a setting's args from the first that defines it
    (the one rows without an args column ran with)."""
    env, defined = {}, {}
    try:
        lines = (tune_dir / "environment.txt").read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    for i, line in enumerate(lines):
        if line.startswith("host: "):
            env["host"] = line[6:].strip()
        elif line.startswith("source: "):
            env["source"] = line[8:].strip()
        elif line.startswith("WDDM: "):
            env["wddm"] = line[6:].split()[0] if line[6:].split() else ""
        elif line.startswith("setting "):
            m = re.match(r"setting (\S+): (.*)$", line)
            if m:
                args = m.group(2).strip()
                defined.setdefault(m.group(1), "" if args == "(defaults)" else args)
        elif line.startswith("name, memory.total") and i + 1 < len(lines):
            fields = [f.strip() for f in lines[i + 1].split(",")]
            if len(fields) >= 5:
                env["gpu"] = fields[0]
                env["gpu_mem_mib"] = fields[1].split()[0] if fields[1] else ""
                env["compute_cap"] = fields[4]
    return env, dict(BUILTIN_SETTINGS, **defined)


def read_results(tune_dir):
    """Rows as dicts; a field missing from a short row (written before
    its column existed) is None."""
    lines = (tune_dir / "results.tsv").read_text(errors="replace").splitlines()
    if not lines:
        return []
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        fields = line.split("\t")
        rows.append({h: (fields[i] if i < len(fields) else None)
                     for i, h in enumerate(header)})
    return rows


class Run:
    def __init__(self, row, settings, tune_dir):
        self.size = row.get("size") or ""
        self.ncols = int(number(row.get("ncols")) or 0)
        self.weight = number(row.get("weight")) or 0.0
        self.vbits = row.get("vbits") or ""
        self.setting = row.get("setting") or ""
        self.status = row.get("status") or ""
        self.rate = number(row.get("dims_per_sec")) if self.status == "OK" else None
        if self.rate is not None and self.rate <= 0:
            self.rate = None
        args = row.get("args")
        if args is None:            # tunes from before the args column
            args = settings.get(self.setting)
        # None when unknown: a setting environment.txt does not define
        self.args_str = " ".join(args.split()) if args is not None else None
        self.args = (frozenset(t for t in args.split() if t not in OFF_FLAGS)
                     if args is not None else None)
        self.sparse = number(row.get("sparse_mb"))
        self.streamed = number(row.get("streamed_mb"))
        self.host_mem = number(row.get("host_mem_mib"))
        self.blocks = number(row.get("gpu_blocks_mb"))
        self.needed = number(row.get("gpu_needed_mb"))
        if (self.blocks is None or self.needed is None) and self.status != "SKIP":
            self.blocks, self.needed = self.gpu_memory_from_log(row.get("run_dir") or "",
                                                                tune_dir)

    @staticmethod
    def gpu_memory_from_log(run_dir, tune_dir):
        """MB for sparse blocks and MB needed, from the run's msieve.log;
        a tune directory copied elsewhere is looked up by name."""
        if not run_dir or run_dir == "-":
            return None, None
        path = Path(run_dir)
        if not path.is_dir():
            path = tune_dir / "job" / "bench" / path.name
        try:
            with open(path / "msieve.log", errors="replace") as log:
                for line in log:
                    m = GPU_MEMORY.search(line)
                    if m:
                        return float(m.group(1)), float(m.group(2))
        except OSError:
            pass
        return None, None


class Config:
    """All runs of one setting (name and args) at one size and VBITS."""

    def __init__(self, size, vbits, setting, order):
        self.size, self.vbits, self.setting, self.order = size, vbits, setting, order
        self.label = setting
        self.runs = []

    @property
    def args(self):
        return self.runs[0].args

    @property
    def args_str(self):
        return self.runs[0].args_str

    @property
    def removed(self):
        return self.args is not None and not self.args.isdisjoint(REMOVED_FLAGS)

    @property
    def ok_runs(self):
        return [r for r in self.runs if r.rate is not None]

    @property
    def mean(self):
        ok = self.ok_runs
        return sum(r.rate for r in ok) / len(ok) if ok else None

    @property
    def matrix_mb(self):
        """MB needed for the whole sparse matrix in this layout (the same
        for every run: it does not depend on the free memory)"""
        values = [r.needed for r in self.runs if r.needed is not None]
        return values[0] if values else None

    @property
    def streamed(self):
        values = [r.streamed for r in self.ok_runs if r.streamed is not None]
        return max(values) if values else None

    @property
    def host_mem(self):
        values = [r.host_mem for r in self.runs if r.host_mem is not None]
        return max(values) if values else None

    @property
    def status(self):
        if self.ok_runs:
            return "OK"
        statuses = [r.status for r in self.runs]
        # bench_la.sh reports OK with no rate when no progress was seen
        return "NORATE" if "OK" in statuses else statuses[-1]


class Tune:
    def __init__(self, tune_dir, first=0):
        """Runs from the rows of results.tsv after the first FIRST"""
        self.dir = Path(tune_dir)
        self.env, self.settings = read_environment(self.dir)
        every = [Run(row, self.settings, self.dir) for row in read_results(self.dir)]
        # args each name has been used with, for new follow-up names
        self.names = {n: {frozenset(a.split())} for n, a in self.settings.items()}
        for r in every:
            if r.args is not None:
                self.names.setdefault(r.setting, set()).add(r.args)
        self.runs = every[first:]
        self.sizes = []         # labels, in the order they were run
        self.size_info = {}     # label -> (ncols, weight)
        self.vbits = []
        self.configs = {}       # (size, vbits) -> [Config] in run order
        index = {}
        for r in self.runs:
            if r.size not in self.size_info:
                self.sizes.append(r.size)
                self.size_info[r.size] = (r.ncols, r.weight)
            if r.vbits not in self.vbits:
                self.vbits.append(r.vbits)
            key = (r.size, r.vbits, r.setting, r.args)
            if key not in index:
                group = self.configs.setdefault((r.size, r.vbits), [])
                index[key] = Config(r.size, r.vbits, r.setting, len(group))
                group.append(index[key])
            index[key].runs.append(r)
        self.vbits.sort(key=lambda v: int(v) if v.isdigit() else 0)
        # a name run with different args at one size and VBITS (redefined
        # in a later tune in this directory): show the args
        for group in self.configs.values():
            for c in group:
                if sum(o.setting == c.setting for o in group) > 1:
                    c.label = "%s [%s]" % (c.setting, c.args_str if c.args is not None
                                           else "args unknown")

    def at(self, size, vbits=None):
        if vbits is not None:
            return list(self.configs.get((size, vbits), []))
        return [c for v in self.vbits for c in self.configs.get((size, v), [])]

    def ok(self, size, vbits=None):
        """settings with a rate and supported known args: the ones that can be chosen"""
        return [c for c in self.at(size, vbits)
                if c.mean is not None and c.args is not None and not c.removed]

    def fit_ratio(self, size, vbits):
        for c in self.at(size, vbits):
            if c.args == RAW_SINGLE:
                for r in c.runs:
                    if r.blocks is not None and r.needed is not None:
                        return r.needed / r.blocks if r.blocks > 0 else INF
        return None

    def no_ratio_reason(self, size, vbits):
        raw = [c for c in self.at(size, vbits) if c.args == RAW_SINGLE]
        if not raw:
            return "no single_copy=1 run there"
        return "its single_copy=1 run logged no GPU memory plan (%s)" % "/".join(
            sorted({c.status for c in raw}))

    def winner(self, size, vbits):
        configs = self.ok(size, vbits)
        if not configs:
            return None
        best = max(c.mean for c in configs)
        tied = [c for c in configs if c.mean >= best * (1 - TIE_PCT / 100)]
        return min(tied, key=lambda c: (c.matrix_mb if c.matrix_mb is not None else INF,
                                        c.streamed if c.streamed is not None else INF,
                                        c.order))

    def unique_name(self, name, args):
        """name, changed if it has been used for other args"""
        while name in self.names and self.names[name] != {args}:
            name += "-x"
        return name

    def followup(self, size, vbits):
        configs = self.at(size, vbits)
        ok = self.ok(size, vbits)

        def tried(args):
            return any(c.args == args for c in configs)

        # nothing fit on the card: host_check frees a vector, which can
        # leave enough room to stream. If rowbits could not be used (e.g.
        # SKIP on a prebuilt -B binary or >31 nonzeros/row), try without it.
        statuses = {c.status for c in configs if c.args is not None and not c.removed}
        if not ok and "NOFIT" in statuses:
            lean_flags = frozenset(LEAN.split())
            if not tried(lean_flags):
                return self.unique_name("single-colbits-rowbits-hc", lean_flags), LEAN
            lean_statuses = {c.status for c in configs if c.args == lean_flags}
            if lean_statuses == {"SKIP"}:
                fallback_flags = frozenset(LEAN_NO_ROWBITS.split())
                if not tried(fallback_flags):
                    return (self.unique_name("single-colbits-hc", fallback_flags),
                            LEAN_NO_ROWBITS)
        def next_for(base):
            layouts = {base.args}
            if "tile_index=0" not in base.args:
                args = base.args | {"rowbits=1"}
                if not tried(args):
                    return (self.unique_name(base.setting + "-rowbits", args),
                            with_flag(base.args_str, "rowbits"))
                layouts.add(args)
            top = max((c for c in ok if c.args in layouts), key=lambda c: c.mean)
            if (top.streamed or 0) > 0:
                check = top.args | {"host_check=1"}
                if not tried(check):
                    return (self.unique_name(top.setting + "-hc", check),
                            with_flag(top.args_str, "host_check"))
            return None

        # Try rowbits=1 on the fastest eligible baseline (resident or streamed):
        # row bitstreams cut GPU DRAM reads even when the matrix fits on the
        # card, and shrink streamed blocks further when it does not. Only try
        # host_check=1 when the best layout still streams.
        bases = [c for c in ok if c.args.isdisjoint({"rowbits=1", "host_check=1"})]
        if not bases:
            return None
        base = max(bases, key=lambda c: c.mean)
        step = next_for(base)
        if step is not None:
            return step
        # When a resident baseline wins, also try rowbits (and host_check if it
        # still streams) on the fastest baseline in the other copy mode (e.g.
        # two copies when single copy fits), whether or not that setting
        # streamed — otherwise a slower streamed setting in the other mode
        # would be chosen over a faster resident one, and rowbits can bring
        # two copies onto the card where it may win on small-L2 GPUs.
        if not (base.streamed or 0) > 0:
            base_sc = "single_copy=1" in base.args
            other = [c for c in bases if ("single_copy=1" in c.args) != base_sc]
            if other:
                return next_for(max(other, key=lambda c: c.mean))
        return None

    def repeats(self, size, pct):
        groups = [self.ok(size)] + [self.ok(size, v) for v in self.vbits]
        chosen = []
        for group in groups:
            if not group:
                continue
            best = max(c.mean for c in group)
            close = [c for c in group if c.mean >= best * (1 - pct / 100)]
            if len(close) < 2:
                continue
            for c in close:
                if len(c.ok_runs) < 2 and c not in chosen:
                    chosen.append(c)
        order = {v: i for i, v in enumerate(self.vbits)}
        chosen.sort(key=lambda c: (order[c.vbits], c.order))
        return chosen

    def choose_vbits(self):
        """(VBITS, {vbits: {size: winner}}, {size: fastest}, largest size,
        the sizes the choice compared total times over)"""
        sizes = [s for s in self.sizes if self.ok(s)]
        wins = {v: {s: self.winner(s, v) for s in sizes if self.winner(s, v)}
                for v in self.vbits}
        if not sizes:
            return None, wins, {}, None, []
        fastest = {s: max(c.mean for c in self.ok(s)) for s in sizes}
        largest = max(sizes, key=lambda s: self.size_info[s])
        candidates = [v for v in self.vbits if largest in wins[v]]
        most = max(len(wins[v]) for v in candidates)
        candidates = [v for v in candidates if len(wins[v]) == most]
        common = [s for s in sizes if all(s in wins[v] for v in candidates)]
        choice = min(candidates, key=lambda v: (self.solve_hours(wins[v], common),
                                                int(v) if v.isdigit() else 0))
        return choice, wins, fastest, largest, common

    def solve_hours(self, wins, sizes):
        return sum(self.size_info[s][0] / wins[s].mean / 3600 for s in sizes)

    def rules(self, vbits, wins):
        """([[low, high, Config, [(fit ratio, size, Config)]]], [(size, why)]
        for sizes without a fit ratio, [(fit ratio, size, status)] for
        sizes nothing ran at)"""
        points, unkeyed, failed = [], [], []
        for s in self.sizes:
            p = self.fit_ratio(s, vbits)
            tried = [c for c in self.at(s, vbits)
                     if c.status != "SKIP" and c.args is not None and not c.removed]
            if s in wins:
                if p is None:
                    unkeyed.append((s, self.no_ratio_reason(s, vbits)))
                else:
                    points.append((p, s, wins[s]))
            elif tried:
                failed.append((p, s, "/".join(sorted({c.status for c in tried}))))
        # sizes with the same fit ratio share one rule: the largest one's
        points.sort(key=lambda t: (t[0], -self.size_info[t[1]][0]))
        rules = []
        for i, point in enumerate(points):
            p, _, c = point
            if rules and (rules[-1][2].args == c.args or points[i - 1][0] == p):
                rules[-1][3].append(point)
                continue
            low = 0.0
            if rules:
                q = points[i - 1][0]
                if q <= 1 < p:
                    low = 1.0
                elif p == INF:
                    low = 2 * q
                else:
                    low = math.sqrt(q * p)
                rules[-1][1] = low
            rules.append([low, INF, c, [point]])
        # no rule reaches a fit ratio at which nothing fit on the card
        if rules:
            above = [p for p, _, status in failed
                     if is_nofit(status) and p is not None and p > points[-1][0]]
            if above:
                rules[-1][1] = min(above)
        return rules, unkeyed, failed

    def runner_up_note(self, winner):
        others = [c for c in self.ok(winner.size, winner.vbits) if c is not winner]
        if not others:
            return ""
        other = max(others, key=lambda c: c.mean)
        once = len(winner.ok_runs) < 2 and len(other.ok_runs) < 2
        if other.mean > winner.mean:
            if (other.matrix_mb or 0) > (winner.matrix_mb or 0):
                why = "larger matrix"
            elif (other.streamed or 0) > (winner.streamed or 0):
                why = "streams more"
            else:
                why = "ran later"
            note = "tied with %s (%.1f%% faster, %s)" % (
                other.label, 100 * (other.mean / winner.mean - 1), why)
        else:
            gap = 100 * (winner.mean / other.mean - 1)
            note = "%.1f%% ahead of %s" % (gap, other.label)
            once = once and gap < CLOSE_PCT
        return note + (", one run each" if once else "")


def build_command(env, vbits):
    cap = (env.get("compute_cap") or "").replace(".", "").strip()
    return "make all CUDA=%s VBITS=%s" % (cap or "<compute capability>", vbits)


def span_text(low, high):
    if low == 0 and high == INF:
        return "any fit ratio"
    if low == 0:
        return "fit ratio below %s" % ratio_text(high)
    if high == INF:
        return "fit ratio %s and up" % ratio_text(low)
    return "fit ratio %s to %s" % (ratio_text(low), ratio_text(high))


def write_report(tune):
    env = tune.env
    out = []
    try:
        out.append((tune.dir / "environment.txt").read_text(errors="replace").rstrip("\n"))
        out.append("")
    except OSError:
        pass
    choice, wins, fastest, largest, common = tune.choose_vbits()
    width = max([len(c.label) for s in tune.sizes for c in tune.at(s)] + [14])

    unknown = False
    removed = False
    for s in tune.sizes:
        ncols, weight = tune.size_info[s]
        ratios = ["%s at VBITS %s" % (ratio_text(p), v) for v in tune.vbits
                  for p in [tune.fit_ratio(s, v)] if p is not None]
        out.append("size %s: %d columns, %.2f nonzeros/column%s" % (
            s, ncols, weight, "; fit ratio " + ", ".join(ratios) if ratios else ""))
        configs = tune.at(s)
        configs.sort(key=lambda c: -(c.mean or 0))
        for c in configs:
            marks = []
            if c.args is None:
                marks.append("args unknown, not chosen")
                unknown = True
            elif c.removed:
                marks.append("row16 removed, not chosen")
                removed = True
            elif c.mean is not None and c.mean == fastest.get(s):
                marks.append("fastest")
            if wins.get(c.vbits, {}).get(s) is c:
                marks.append("VBITS %s pick" % c.vbits)
            n, n_ok = len(c.runs), len(c.ok_runs)
            runs = "" if n == 1 else "(%d runs)" % n if n == n_ok else "(%d of %d OK)" % (n_ok, n)
            host = "%6d" % c.host_mem if c.host_mem is not None else "     -"
            out.append("  VBITS %-4s %-*s %-6s %9s dims/s %-11s full run %-8s host RAM %s MB%s" % (
                c.vbits, width, c.label, c.status,
                "%.1f" % c.mean if c.mean is not None else "-", runs,
                hours_text(ncols / c.mean / 3600) if c.mean else "-", host,
                "  <- " + ", ".join(marks) if marks else ""))
    if unknown:
        out.append("(args unknown: rows from before results.tsv had an args column, for a "
                   "setting environment.txt does not define)")
    if removed:
        out.append("(row16 removed: historical row16=1 runs are listed for reference, "
                   "not chosen for la_defaults.txt)")

    out.append("")
    if choice is None:
        out.append("No setting ran successfully; nothing to recommend.")
    else:
        sizes = [s for s in tune.sizes if s in fastest]
        out.append("VBITS (compiled in, so one build has to serve every size)")
        for v in tune.vbits:
            w = wins[v]
            if not w:
                out.append("  VBITS %-4s ran at none of the sizes" % v)
                continue
            missing = [s for s in sizes if s not in w]
            worst = max(w, key=lambda s: 1 - w[s].mean / fastest[s])
            behind = 100 * (1 - w[worst].mean / fastest[worst])
            if not all(s in w for s in common):
                total = "not compared on time"
            elif len(common) == len(sizes):
                total = "%s for one solve at each size" % hours_text(tune.solve_hours(w, common))
            else:
                total = "%s for one solve at each of %s" % (
                    hours_text(tune.solve_hours(w, common)), ", ".join(common))
            out.append("  VBITS %-4s ran at %d of %d sizes%s; at most %.1f%% behind the "
                       "fastest%s; %s%s" % (
                           v, len(w), len(sizes),
                           " (not %s)" % ", ".join(missing) if missing else "",
                           behind, " (%s)" % worst if behind >= 0.05 else "", total,
                           "  <- build this" if v == choice else ""))
        out.append("  Chosen as the VBITS that ran at the largest size anything ran at (%s), "
                   "then at the most sizes, then the least total time over the sizes those "
                   "all ran at. Tune the sizes you actually run: the largest dominate." % largest)
        out.append("  Build: %s" % build_command(env, choice))
        if env.get("wddm") == "yes":
            out.append("  (on WSL, first: export LIBRARY_PATH=/usr/lib/wsl/lib:$LIBRARY_PATH)")
        out.append("  la_defaults.txt goes next to that msieve (tune_la.sh installs it in its "
                   "source tree): -nc2 uses the settings below for the flags not given on its "
                   "command line.")

        out.append("")
        out.append("Settings at each VBITS, by fit ratio (also in la_defaults.txt)")
        out.append("  fit ratio: MB needed / MB for sparse matrix blocks in msieve's \"GPU memory:\" "
                   "line with single_copy=1 alone. Up to 1 the unpacked matrix fits on the card; "
                   "above 1 it streams. It grows with the matrix, its density and VBITS, and as "
                   "free GPU memory shrinks. Ties within %.0f%% go to the smaller matrix (MB "
                   "needed), then to the one that streams less." % TIE_PCT)
        for v in tune.vbits:
            if not wins[v]:
                continue
            rules, unkeyed, failed = tune.rules(v, wins[v])
            out.append("  VBITS %s%s:" % (v, " (recommended)" if v == choice else ""))
            for low, high, c, points in rules:
                out.append("    %s: %s" % (span_text(low, high),
                                           c.args_str or "(msieve defaults: two copies)"))
                for p, s, w in points:
                    note = tune.runner_up_note(w)
                    out.append("      %s (%s): %s %.1f dims/s%s" % (
                        s, ratio_text(p), w.label, w.mean, "; " + note if note else ""))
            for p, s, status in failed:
                out.append("    did not run at %s (%s%s)" % (
                    s, status, ", fit ratio %s" % ratio_text(p) if p is not None else ""))
            for s, why in unkeyed:
                out.append("    no fit ratio for %s (%s), so not in la_defaults.txt" % (s, why))
    text = "\n".join(out) + "\n"
    (tune.dir / "report.txt").write_text(text)
    return text, choice, wins


def write_defaults(tune, choice, wins):
    env = tune.env
    out = [
        "# msieve -nc2 settings measured by tools/tune_la.sh (tools/tune_report.py).",
        "# tools/tune_la.sh installs it next to ./msieve in its source tree (build",
        "# that with recommended_vbits); elsewhere, copy it next to the msieve",
        "# executable or pass -nc2 la_defaults=FILE. msieve then computes the fit ratio and",
        "# applies the matching rule's single_copy, colbits, rowbits and host_check",
        "# to those not given on the command line (=1 or =0); la_defaults=0",
        "# turns this off. Only rules for msieve's VBITS on the same GPU apply.",
        "#",
        "# fit_ratio: (MB needed) / (MB for sparse matrix blocks) in msieve's",
        "# \"GPU memory:\" line with single_copy=1 alone. Up to 1 the unpacked",
        "# single-copy matrix fits on the card; above 1 it streams.",
        "# rule LOW HIGH ARGS: -nc2 ARGS for LOW <= fit_ratio < HIGH (ARGS may be",
        "#   empty: msieve's defaults). The last rule ends at the lowest nofit",
        "#   FIT_RATIO above the tuned sizes, if there is one.",
        "# point SIZE NCOLS WEIGHT FIT_RATIO DIMS_PER_SEC RUNS SETTING ARGS: the",
        "#   setting chosen at a tuned size",
        "# nofit SIZE NCOLS WEIGHT FIT_RATIO STATUS: no setting fit on the card",
        "#   (STATUS may also list NORAM or FAIL runs)",
        "# failed SIZE NCOLS WEIGHT FIT_RATIO STATUS: nothing ran, for another",
        "#   reason (NORAM: not enough host RAM; FAIL; NORATE: no progress seen)",
        "format 1",
        "tune %s" % tune.dir.resolve(),
        "written %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
    ]
    for key in ("host", "source"):
        if env.get(key):
            out.append("%s %s" % (key, env[key]))
    if env.get("gpu"):
        out.append("gpu %s" % env["gpu"])
    for key in ("gpu_mem_mib", "compute_cap", "wddm"):
        if env.get(key):
            out.append("%s %s" % (key, env[key]))
    if choice is not None:
        out.append("recommended_vbits %s" % choice)
        out.append("build %s" % build_command(env, choice))
    for v in tune.vbits:
        if not wins.get(v):
            continue
        rules, unkeyed, failed = tune.rules(v, wins[v])
        out.append("")
        out.append("vbits %s" % v)
        for low, high, c, points in rules:
            for p, s, w in points:
                ncols, weight = tune.size_info[s]
                out.append(("point %s %d %.2f %s %.1f %d %s %s" % (
                    s, ncols, weight, ratio_text(p, 3), w.mean, len(w.ok_runs),
                    w.setting, w.args_str)).rstrip())
        for p, s, status in failed:
            ncols, weight = tune.size_info[s]
            out.append("%s %s %d %.2f %s %s" % (
                "nofit" if is_nofit(status) else "failed", s, ncols, weight,
                ratio_text(p, 3) if p is not None else "-", status))
        for s, why in unkeyed:
            out.append("# no fit_ratio for %s (%s): left out" % (s, why))
        for low, high, c, points in rules:
            out.append(("rule %s %s %s" % (ratio_text(low, 3), ratio_text(high, 3),
                                           c.args_str)).rstrip())
    (tune.dir / "la_defaults.txt").write_text("\n".join(out) + "\n")


def main(argv):
    first = int(argv[-1]) if len(argv) == 6 and argv[-1].isdigit() else 0
    if len(argv) == 3 and argv[1] == "report":
        tune = Tune(argv[2])
        text, choice, wins = write_report(tune)
        write_defaults(tune, choice, wins)
        sys.stdout.write(text)
        return 0
    if len(argv) in (5, 6) and argv[1] == "followup":
        f = Tune(argv[2], first).followup(argv[3], argv[4])
        if f:
            print("%s\t%s" % f)
        return 0
    if len(argv) in (5, 6) and argv[1] == "repeats":
        for c in Tune(argv[2], first).repeats(argv[3], float(argv[4])):
            print("%s\t%s\t%s" % (c.vbits, c.setting, c.args_str))
        return 0
    sys.stderr.write(__doc__ or "")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
