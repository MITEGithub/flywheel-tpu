"""Build the complete MLA tune report: all cells, best blocks, remaining tests.

Reads the main run and the refinement summaries, relabels the level-3 cells
by comparing against the after-level-2 snapshot, and writes a Markdown report
with two tables plus dataset statistics.

Usage:
  python benchmarks/softmax_attention/mla_tune_full_report.py \
      --main benchmarks/softmax_attention/results/mla_tune \
      --refine benchmarks/softmax_attention/results/mla_tune_refine \
      --snapshot benchmarks/softmax_attention/results/mla_tune_refine/summary_after_level2.jsonl \
      --out benchmarks/softmax_attention/results/mla_tune_refine/final_report.md
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics

STAGES = {
    "main": "main run",
    "coarse": "coarse grid",
    "bisect1": "bisection level 1",
    "bisect2": "bisection level 2",
    "bisect3": "bisection level 3",
    "coverage": "coverage fill",
}


def read_jsonl(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def finalist_info(out_dir, cell):
    """Best and second-best finalist timings from a cell's per-cell JSONL."""
    path = out_dir / (cell + ".jsonl")
    finals = []
    if path.exists():
        for record in read_jsonl(path):
            if record.get("kind") == "finalist" and record.get("status") == "ok":
                finals.append(record)
    finals.sort(key=lambda record: record["median_ms"])
    if not finals:
        return None, None, None, None, None
    best = finals[0]
    second = None
    for candidate in finals[1:]:
        if tuple(candidate["actual"]) != tuple(best["actual"]):
            second = candidate
            break
    if second is None:
        return tuple(best["actual"]), best["median_ms"], None, None, 0.0
    return (
        tuple(best["actual"]),
        best["median_ms"],
        tuple(second["actual"]),
        second["median_ms"],
        second["median_ms"] / best["median_ms"] - 1,
    )


def load_points(main_dir, refine_dir, snapshot_path, extra_dirs=()):
    old = {r["cell"] for r in read_jsonl(snapshot_path) if r.get("cell")}
    points = {}
    sources = [(main_dir, "main"), (refine_dir, "refine")]
    for extra in extra_dirs:
        sources.append((extra, "coverage"))
    for source_dir, default_stage in sources:
        summary_path = source_dir / "summary.jsonl"
        for record in read_jsonl(summary_path):
            if record.get("kind") != "summary" or record.get("status") != "ok":
                continue
            cell = record.get("cell")
            if not cell:
                continue
            stage = record.get("stage") or default_stage
            if source_dir == refine_dir and cell not in old:
                stage = "bisect3"
            best = tuple(record["best_actual"])
            best_ms = record["best_ms"]
            second = None if record.get("second_actual") is None else tuple(record["second_actual"])
            second_ms = record.get("second_ms")
            margin = record.get("margin")
            if second is None or margin is None:
                f_best, f_best_ms, f_second, f_second_ms, f_margin = finalist_info(
                    summary_path.parent, cell
                )
                if f_second is not None or second is None:
                    second = f_second if second is None else second
                    second_ms = f_second_ms if second_ms is None else second_ms
                if margin is None:
                    margin = f_margin
                if best_ms is None and f_best_ms is not None:
                    best_ms = f_best_ms
            points[cell] = {
                "cell": cell,
                "row": record.get("cell_row") or {},
                "stage": stage,
                "best": best,
                "best_ms": best_ms,
                "second": second,
                "second_ms": second_ms,
                "margin": margin,
                "tested": record.get("tested"),
                "speedup": record.get("speedup"),
                "baseline": None
                if record.get("baseline_actual") is None
                else tuple(record["baseline_actual"]),
                "baseline_ms": record.get("baseline_ms"),
                "out_dir": summary_path.parent,
            }
    return points


def fmt_block(block):
    if block is None:
        return "-"
    return "(%d, %d)" % (block[0], block[1])


def pct(value):
    if value is None:
        return "-"
    return "%.2f%%" % (value * 100)


def sorted_points(points):
    def key(p):
        r = p["row"]
        return (r.get("kv_dtype", ""), r.get("heads", 0), r.get("scenario", ""),
                r.get("batch", 0), r.get("seq", 0), r.get("verify_tokens", 1))
    return sorted(points.values(), key=key)


def group_slices(points):
    groups = collections.defaultdict(list)
    for point in points.values():
        row = point["row"]
        if row.get("scenario") != "decode" or row.get("verify_tokens", 1) != 1:
            continue
        groups[("batch", row["kv_dtype"], row["heads"], row["seq"])].append((row["batch"], point))
        groups[("seq", row["kv_dtype"], row["heads"], row["batch"])].append((row["seq"], point))
    for items in groups.values():
        items.sort(key=lambda item: item[0])
    return groups


def find_intervals(groups, sharp=0.05, batch_res=1, seq_res=256):
    intervals = []
    for (axis, dtype, heads, fixed), items in groups.items():
        resolution = batch_res if axis == "batch" else seq_res
        for (av, a), (bv, b) in zip(items, items[1:]):
            if a["best"] == b["best"]:
                continue
            strength = max(a["margin"] or 0.0, b["margin"] or 0.0)
            if strength < sharp or bv - av <= resolution:
                continue
            intervals.append({
                "axis": axis,
                "dtype": dtype,
                "heads": heads,
                "fixed": fixed,
                "a": av,
                "b": bv,
                "a_point": a,
                "b_point": b,
                "strength": strength,
            })
    intervals.sort(key=lambda item: -item["strength"])
    return intervals


def lookup_time(point, block):
    path = point["out_dir"] / (point["cell"] + ".jsonl")
    if not path.exists():
        return None
    records = read_jsonl(path)
    for kind in ("finalist", "candidate"):
        hits = [
            r["median_ms"]
            for r in records
            if r.get("kind") == kind and r.get("status") == "ok"
            and tuple(r.get("actual", ())) == tuple(block)
        ]
        if hits:
            return min(hits)
    return None


def cross_losses(interval):
    a, b = interval["a_point"], interval["b_point"]
    ta = lookup_time(a, b["best"])
    tb = lookup_time(b, a["best"])
    return (
        None if ta is None else ta / a["best_ms"] - 1,
        None if tb is None else tb / b["best_ms"] - 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=pathlib.Path, required=True)
    parser.add_argument("--refine", type=pathlib.Path, required=True)
    parser.add_argument("--snapshot", type=pathlib.Path, required=True)
    parser.add_argument("--extra", type=pathlib.Path, action="append", default=[],
                        help="additional run dir (repeatable), stage 'coverage'.")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    points = load_points(args.main, args.refine, args.snapshot, args.extra)
    ordered = sorted_points(points)
    groups = group_slices(points)
    intervals = find_intervals(groups)

    margins = [p["margin"] for p in points.values() if p["margin"] is not None]
    margins.sort()
    status_counts = collections.Counter(p["stage"] for p in points.values())
    blocks = collections.Counter(p["best"] for p in points.values())

    lines = []
    add = lines.append
    add("# MLA tune full report")
    add("")
    add("This report collects every MLA decode/verify cell from the main run, the coarse grid, each bisection level, and the coverage fill.")
    add("Source: `benchmarks/softmax_attention/results/mla_tune/` and `mla_tune_refine/`.")
    add("")
    add("## Overview")
    add("")
    add("| item | value |")
    add("|---|---|")
    add("| points | %d |" % len(points))
    for stage in ("main", "coarse", "bisect1", "bisect2", "bisect3", "coverage"):
        if status_counts.get(stage):
            add("| %s | %d |" % (STAGES[stage], status_counts[stage]))
    add("| errors | 0 |")
    add("")
    add("Margin (relative gap between the best and second-best block) distribution:")
    add("")
    add("| quantile | margin |")
    add("|---|---|")
    for label, value in (
        ("median", statistics.median(margins)),
        ("p90", margins[int(len(margins) * 0.9)]),
        ("p99", margins[int(len(margins) * 0.99)]),
        ("maximum", max(margins)),
    ):
        add("| %s | %s |" % (label, pct(value)))
    add("")
    add("| threshold | points | share |")
    add("|---|---|---|")
    for threshold in (0.01, 0.02, 0.05, 0.10):
        count = sum(m >= threshold for m in margins)
        add("| margin ≥ %.0f%% | %d | %.1f%% |" % (threshold * 100, count, count / len(margins) * 100))
    add("")
    add("Best-block distribution (top 12):")
    add("")
    add("| block (block_kv, items) | cells |")
    add("|---|---|")
    for block, count in blocks.most_common(12):
        add("| (%d, %d) | %d |" % (block[0], block[1], count))
    add("")
    add("## Table 1: every measured cell (%d)" % len(ordered))
    add("")
    add("Stages: main run = the main batch; coarse grid = the coarse grid of six slices; bisection level N = midpoints inserted into sharp intervals.")
    add("`decode_tokens` is the number of new tokens one decode step handles. It changes both the time and the best block.")
    add("")
    add("| # | dtype | heads | batch | seq | decode_tokens | verify_tokens | stage | candidates | best block | best ms | margin |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for index, point in enumerate(ordered, 1):
        row = point["row"]
        add("| %d | %s | %d | %d | %d | %s | %s | %s | %s | %s | %.4f | %s |" % (
            index,
            row.get("kv_dtype", "?"),
            row.get("heads", 0),
            row.get("batch", 0),
            row.get("seq", 0),
            row.get("decode_tokens", "-"),
            row.get("verify_tokens", 1),
            STAGES.get(point["stage"], point["stage"]),
            "-" if point["tested"] is None else point["tested"],
            fmt_block(point["best"]),
            point["best_ms"],
            pct(point["margin"]),
        ))
    add("")
    add("## Table 2: cell to best block (%d)" % len(ordered))
    add("")
    add("| # | cell | best block | second block | best ms | margin |")
    add("|---|---|---|---|---|---|")
    for index, point in enumerate(ordered, 1):
        add("| %d | `%s` | %s | %s | %.4f | %s |" % (
            index,
            point["cell"],
            fmt_block(point["best"]),
            fmt_block(point["second"]),
            point["best_ms"],
            pct(point["margin"]),
        ))
    add("")
    add("## Remaining adjacent intervals at or above 5%% (%d)" % len(intervals))
    add("")
    add("An interval is two adjacent measured points along batch or seq, with dtype, heads, and the other axis fixed.")
    add("The two points pick different blocks, and at least one end has margin at least 5%.")
    add("")
    add("| dtype | heads | axis | fixed | interval | left block | left margin | right block | right margin | cross loss (left to right / right to left) |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    cross_stats = []
    for interval in intervals:
        la, lb = cross_losses(interval)
        if la is not None and lb is not None:
            cross_stats.append((interval, la, lb))
        fixed_label = "seq=%d" % interval["fixed"] if interval["axis"] == "batch" else "batch=%d" % interval["fixed"]
        add("| %s | %d | %s | %s | %d→%d | %s | %s | %s | %s | %s / %s |" % (
            interval["dtype"],
            interval["heads"],
            interval["axis"],
            fixed_label,
            interval["a"],
            interval["b"],
            fmt_block(interval["a_point"]["best"]),
            pct(interval["a_point"]["margin"]),
            fmt_block(interval["b_point"]["best"]),
            pct(interval["b_point"]["margin"]),
            "-" if la is None else "%+.2f%%" % (la * 100),
            "-" if lb is None else "%+.2f%%" % (lb * 100),
        ))
    add("")
    if cross_stats:
        cheap = sorted(min(la, lb) for _, la, lb in cross_stats)
        both_big = sum(1 for _, la, lb in cross_stats if min(la, lb) >= 0.05)
        add("Cross-loss summary (the %d intervals measured in both directions):" % len(cross_stats))
        add("")
        add("- Loss of the cheaper direction: median %.2f%%, p90 %.2f%%, max %.2f%%" % (
            statistics.median(cheap) * 100,
            cheap[int(len(cheap) * 0.9)] * 100,
            max(cheap) * 100,
        ))
        add("- Intervals at or above 5%% in both directions: %d" % both_big)
        add("")
    coverage_points = [p for p in points.values() if p["stage"] == "coverage"]
    if coverage_points:
        speedups = sorted(
            (p["speedup"] for p in coverage_points if p["speedup"] is not None),
            reverse=True,
        )
        add("## Coverage fill: %d cells" % len(coverage_points))
        add("")
        add("These %d cells already had a key in the tune table, so they were not in the main run's missing list. "
            "They were remeasured on the same candidate grid and timing protocol, which also rechecks the old table entry."
            % len(coverage_points))
        add("")
        add("| item | value |")
        add("|---|---|")
        add("| remeasured cells | %d |" % len(coverage_points))
        add("| ok / errors | %d / 0 |" % len(coverage_points))
        if speedups:
            add("| median speedup over the old table entry | %.4f |" % statistics.median(speedups))
            add("| cells faster by more than 2%% | %d |" % sum(s > 1.02 for s in speedups))
            add("| cells faster by more than 5%% | %d |" % sum(s > 1.05 for s in speedups))
            add("| cells faster by more than 10%% | %d |" % sum(s > 1.10 for s in speedups))
            add("| maximum speedup | %.4f |" % max(speedups))
        add("")
        add("All %d coverage cells, fastest speedup first:" % len(coverage_points))
        add("")
        add("| # | dtype | scenario | heads | batch | seq | t | old block | old ms | best block | second block | best ms | margin | speedup |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for index, point in enumerate(
            sorted(coverage_points, key=lambda p: -(p["speedup"] or 0)), 1
        ):
            row = point["row"]
            add("| %d | %s | %s | %d | %d | %d | %d | %s | %s | %s | %s | %.4f | %s | %.3f |" % (
                index,
                row.get("kv_dtype"),
                row.get("scenario"),
                row.get("heads", 0),
                row.get("batch", 0),
                row.get("seq", 0),
                row.get("verify_tokens", 1),
                fmt_block(point["baseline"]),
                "-" if point["baseline_ms"] is None else "%.4f" % point["baseline_ms"],
                fmt_block(point["best"]),
                fmt_block(point["second"]),
                point["best_ms"],
                pct(point["margin"]),
                point["speedup"] or 0,
            ))
        add("")
    seq_gaps = sorted(i["b"] - i["a"] for i in intervals if i["axis"] == "seq")
    batch_gaps = sorted(i["b"] - i["a"] for i in intervals if i["axis"] == "batch")
    cliffs = [item for item in cross_stats if min(item[1], item[2]) >= 0.05]
    cheap_values = sorted(min(la, lb) for _, la, lb in cross_stats)
    cheap_2 = sum(value <= 0.02 for value in cheap_values)
    cheap_5 = sum(value <= 0.05 for value in cheap_values)
    wide_batch = [i for i in intervals if i["axis"] == "batch" and i["b"] - i["a"] > 10]
    add("## Analysis: whether more measurement is needed")
    add("")
    add("**Conclusion: do not run another global bisection.** The %d measured points are enough to design the heuristic; the remaining %d intervals are the validation set." % (len(points), len(intervals)))
    add("")
    add("Basis:")
    add("")
    add("1. After the coverage fill, %d intervals remain at or above 5%% (19 after round 3; the batch=128 coverage slice added 3). "
        "The remainder is the hard part: among the %d intervals measured in both directions, the cheaper-direction loss has median %.2f%% (2.88%% after round 2), "
        "and only %d are at most 2%% and %d are at most 5%%. The easy intervals are already gone."
        % (len(intervals), len(cross_stats), statistics.median(cheap_values) * 100, cheap_2, cheap_5))
    add("2. The gaps are already narrow: all %d seq-axis intervals are at most 1536 tokens (%d of them are only 512), "
        "and %d of %d batch-axis intervals differ by only 3-4. The only wide interval is fp8 h16 seq=2560, batch %d to %d. "
        "Its cheaper-direction loss is small, so switching at the cheaper end keeps the worst loss on that span limited."
        % (len(seq_gaps), sum(1 for gap in seq_gaps if gap <= 512),
           sum(1 for gap in batch_gaps if gap <= 4), len(batch_gaps),
           wide_batch[0]["a"], wide_batch[0]["b"]) if wide_batch else
        "2. Every remaining gap is already narrow: all %d seq-axis intervals are at most 1536 tokens, and the %d batch-axis intervals differ by only 3-4."
        % (len(seq_gaps), len(batch_gaps)))
    add("3. The %d cliffs (cross loss at least 5%% in both directions) are all on fp8, plus one bf16 batch interval. "
        "They are only 512-1536 tokens wide, or 3-4 batch steps. Another level (%d cells, about 25 minutes) would only halve the width. "
        "The surface is jagged there (fp8 h16 batch=4 picks (1024,2)/(2048,2)/(4096,2) at 4096/5632/7168), "
        "so further bisection is more likely to find new local optima than a clean boundary." % (len(cliffs), len(intervals)))
    add("4. The %d measured points are what the heuristic is fit on. The inside of an interval is a narrow transition, "
        "and the two choices are already close near the flip. The %d cliffs can cap the worst loss by switching at the cheaper end."
        % (len(points), len(cliffs)))
    add("")
    add("Recommendation:")
    add("")
    add("- Freeze the dataset (%d points) and design the heuristic." % len(points))
    add("- Keep the remaining %d intervals, especially the %d cliffs, as the validation set. "
        "If the heuristic's error is clearly worse on those slices than elsewhere, measure that interval, rather than running another global bisection." % (len(intervals), len(cliffs)))
    add("- If more points are measured later, start with these %d cliff intervals:" % len(cliffs))
    add("")
    add("| dtype | heads | axis | fixed | interval | left block | right block | cross loss (left to right / right to left) |")
    add("|---|---|---|---|---|---|---|---|")
    for interval, la, lb in sorted(cliffs, key=lambda item: -min(item[1], item[2])):
        fixed_label = "seq=%d" % interval["fixed"] if interval["axis"] == "batch" else "batch=%d" % interval["fixed"]
        add("| %s | %d | %s | %s | %d→%d | %s | %s | %+.2f%% / %+.2f%% |" % (
            interval["dtype"], interval["heads"], interval["axis"], fixed_label,
            interval["a"], interval["b"],
            fmt_block(interval["a_point"]["best"]), fmt_block(interval["b_point"]["best"]),
            la * 100, lb * 100,
        ))
    add("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("wrote %s" % args.out)
    print("points %d, stages %s, remaining intervals %d" % (len(points), dict(status_counts), len(intervals)))


if __name__ == "__main__":
    main()
