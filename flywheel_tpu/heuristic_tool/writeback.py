"""Replace the price literal between the operator's markers.

The design leaves one choice open and the user picked the suggested option:
the whole region is replaced, comments included. Comments therefore belong
outside the markers, and the tool never tries to preserve an edit made inside.

Every condition in the design is checked before the file is touched, and the
change is verified twice before it is kept:

  * the new text must equal the old text outside the two marker lines;
  * ``git diff`` must report hunks only inside the region.

If either check, or the operator's own tests, fails, the original bytes are
restored. The marker pair itself is never rewritten.
"""

from __future__ import annotations

import difflib
import math
import os
import pathlib
import re
import subprocess
import sys
from typing import Any

from . import contract, store

MARKER_EXIT = 6
# Note (david): the tool's own uncommitted files are not "someone else's
# change"; they can never leak into the marker region, which is checked on its
# own. Anything else outside the experiment dir refuses the write.
TOOL_PATHS = (
    "flywheel_tpu/heuristic_tool/",
    "tests/heuristic_tool/",
    "docs/heuristic_tool.md",
)


def find_markers(
    lines: list[str], source: contract.PriceSource
) -> tuple[int, int]:
    """(begin index, end index), or exit 6 with the lines to add."""
    begin, end = source.begin_marker.strip(), source.end_marker.strip()
    begins = [i for i, line in enumerate(lines) if line.strip() == begin]
    ends = [i for i, line in enumerate(lines) if line.strip() == end]
    if len(begins) == 1 and len(ends) == 1 and begins[0] < ends[0]:
        return begins[0], ends[0]
    problems = []
    if not begins:
        problems.append(f"missing begin marker {begin!r}")
    elif len(begins) > 1:
        problems.append(f"begin marker appears {len(begins)} times")
    if not ends:
        problems.append(f"missing end marker {end!r}")
    elif len(ends) > 1:
        problems.append(f"end marker appears {len(ends)} times")
    if begins and ends and begins[0] >= ends[0]:
        problems.append("begin marker is after the end marker")
    raise contract.ToolError(
        f"{source.path}: {'; '.join(problems)}. Add exactly these two lines "
        f"around the price literal:\n  {begin}\n  {end}",
        MARKER_EXIT,
    )


def render(op: Any, weights: dict[str, float], structural: dict) -> str:
    renderer = getattr(op, "render_prices", None)
    if not callable(renderer):
        raise contract.ContractError(
            f"{op.name}: write-back needs render_prices(weights, constants)"
        )
    text = renderer(weights, structural)
    if not text.endswith("\n"):
        text += "\n"
    for marker in (
        op.price_source().begin_marker.strip(),
        op.price_source().end_marker.strip(),
    ):
        if any(line.strip() == marker for line in text.splitlines()):
            raise contract.ContractError(
                "render_prices() produced a line equal to a marker; the "
                "region would nest"
            )
    return text


def check_region_only(
    old_text: str,
    new_text: str,
    begin: int,
    end: int,
    rendered_line_count: int,
) -> None:
    """Raise unless only lines strictly between the markers changed."""
    old = old_text.splitlines(keepends=True)
    new = new_text.splitlines(keepends=True)
    prefix = old[: begin + 1]
    suffix = old[end:]
    expected_middle = rendered_line_count
    if new[: len(prefix)] != prefix:
        raise contract.ToolError(
            "write-back changed text before the begin marker", 1
        )
    if suffix:
        if new[-len(suffix) :] != suffix:
            raise contract.ToolError(
                "write-back changed text after the end marker", 1
            )
    elif new != prefix:
        raise contract.ToolError(
            "write-back changed text after the end marker", 1
        )
    if len(new) != len(prefix) + expected_middle + len(suffix):
        raise contract.ToolError(
            "write-back changed lines outside the marker region", 1
        )


def parse_hunks(diff_text: str) -> list[dict]:
    """Parse ``git diff -U0`` hunk headers into 1-based ranges."""
    hunks = []
    pattern = re.compile(
        r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
        r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
    )
    # The start line stays 1-based; the design counts a 0-count range as one
    # line at the position, which -U0 only emits with a count for a hunk that
    # changes the region. Treat a missing count as 1.
    for line in diff_text.splitlines():
        match = pattern.match(line)
        if match:
            hunks.append(
                {
                    "old_start": int(match.group("old_start")),
                    "old_count": int(match.group("old_count") or 1),
                    "new_start": int(match.group("new_start")),
                    "new_count": int(match.group("new_count") or 1),
                }
            )
    return hunks


def hunks_within(
    hunks: list[dict],
    begin_index: int,
    end_index: int,
    rendered_line_count: int,
) -> bool:
    """True when every changed line is strictly between the marker lines.

    Indices are 0-based in the file; hunk ranges are converted by subtracting
    one. The new region occupies
    ``[begin_index + 1, begin_index + rendered_line_count]`` in the new file.
    """
    old_lo, old_hi = begin_index + 1, end_index  # exclusive upper bound
    new_lo = begin_index + 1
    new_hi = begin_index + rendered_line_count + 1
    for hunk in hunks:
        old_start = hunk["old_start"] - 1
        old_stop = old_start + max(hunk["old_count"], 1)
        new_start = hunk["new_start"] - 1
        new_stop = new_start + max(hunk["new_count"], 1)
        if hunk["old_count"] == 0:
            old_start, old_stop = old_lo, old_lo
        if hunk["new_count"] == 0:
            new_start, new_stop = new_lo, new_lo
        if hunk["old_count"] != 0 and not (
            old_lo <= old_start and old_stop <= old_hi
        ):
            return False
        if hunk["new_count"] != 0 and not (
            new_lo <= new_start and new_stop <= new_hi
        ):
            return False
    return True


def _git(repo_root: pathlib.Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        check=False,
        text=True,
    )


def _status_problems(
    repo_root: pathlib.Path, price_rel: str, exp_rel: str | None
) -> list[str]:
    result = _git(repo_root, ["status", "--porcelain"])
    if result.returncode:
        return []
    problems = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"').rstrip("/")
        if path == price_rel:
            continue
        if exp_rel and (
            path == exp_rel
            or path.startswith(exp_rel + "/")
            or exp_rel.startswith(path + "/")
        ):
            continue
        if any(
            path == allowed.rstrip("/") or path.startswith(allowed)
            for allowed in TOOL_PATHS
        ):
            continue
        problems.append(line)
    return problems


def _outside_marker_changes(
    repo_root: pathlib.Path, price_rel: str, begin: int, end: int
) -> list[str]:
    """Uncommitted hunks in the price file that are outside its markers."""
    result = _git(
        repo_root, ["diff", "--no-color", "-U0", "--", price_rel]
    )
    if result.returncode or not result.stdout.strip():
        return []
    if not hunks_within(parse_hunks(result.stdout), begin, end, end - begin - 1):
        return [result.stdout]
    return []


def run_tests(op: Any, repo_root: pathlib.Path) -> str:
    tests = getattr(op, "existing_tests", None)
    paths = list(tests()) if callable(tests) else []
    if not paths:
        return "no existing tests declared for this operator; skipped"
    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *paths],
        cwd=repo_root,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if result.returncode:
        raise contract.ToolError(
            "the operator's existing tests failed after write-back; the "
            "marker region was restored:\n"
            + (result.stdout[-3000:] + result.stderr[-2000:]),
            1,
        )
    summary = result.stdout.strip().splitlines()
    return summary[-1] if summary else "tests passed"


def run(
    op: Any,
    exp: Any,
    *,
    yes: bool = False,
    confirm_over_threshold: bool = False,
    dry_run: bool = False,
    repo_root: pathlib.Path | None = None,
    out=None,
) -> int:
    import sys as _sys

    out = out or _sys.stdout
    repo_root = pathlib.Path(repo_root or store.repo_root())
    exp = pathlib.Path(exp)

    if not yes:
        raise contract.ToolError(
            "write-back changes source code; pass --yes only after you have "
            "chosen it for this round",
            2,
        )
    scores = store.read_json(store.scores_path(exp))
    if scores is None:
        raise contract.ToolError(
            f"no scores.json at {store.scores_path(exp)}; a write needs this "
            "round's score",
            4,
        )
    if scores.get("failures"):
        raise contract.ToolError(
            "scores.json has failures; a complete round is required before "
            "write-back",
            2,
        )
    model = store.read_json(store.model_path(exp))
    if model is None:
        raise contract.ToolError(
            f"no model.json at {store.model_path(exp)}", 4
        )
    model_sha = store.sha256_file(store.model_path(exp))
    if model_sha != scores.get("model_sha256"):
        raise contract.ToolError(
            "model.json changed since scores.json was written; a write-back "
            "needs a score from this exact model",
            4,
        )
    weights = model.get("weights") or {}
    if list(weights.keys()) != list(op.feature_keys) or set(weights) != set(
        op.feature_keys
    ):
        raise contract.ToolError(
            "model weights keys do not match feature_keys: "
            f"{sorted(weights)} vs {list(op.feature_keys)}",
            2,
        )
    # Pinned prices are written exactly as the operator declares them; the
    # fitted/free prices come from model.json. Both are part of ``weights`` and
    # render_prices() writes every feature_key, so the literal is complete.
    fixed = getattr(op, "fixed_weights", None) or {}
    mismatched = [
        key
        for key, value in fixed.items()
        if not math.isclose(float(weights.get(key, math.nan)), float(value))
    ]
    if mismatched:
        raise contract.ToolError(
            "model weights disagree with the operator's fixed_weights for "
            f"{sorted(mismatched)}; refit before writing",
            2,
        )
    max_regret = scores.get("max_regret")
    if max_regret is None:
        raise contract.ToolError(
            "scores.json has no max_regret; nothing was scored", 4
        )
    threshold = float(scores.get("suggested_max_regret", 0.02))
    if max_regret > threshold:
        print(
            f"max regret {max_regret * 100:.3f}% is above the "
            f"{threshold * 100:.0f}% suggested line: write-back is NOT "
            "recommended",
            file=out,
        )
        if not confirm_over_threshold:
            raise contract.ToolError(
                "pass --confirm-over-threshold for a second confirmation",
                2,
            )

    source = op.price_source()
    path = contract.resolve_path(source.path, repo_root)
    if not path.exists():
        raise contract.ToolError(
            f"price file {path} does not exist", MARKER_EXIT
        )
    original_text = path.read_text(encoding="utf-8")
    lines = original_text.splitlines(keepends=True)
    begin, end = find_markers(lines, source)

    rendered = render(
        op, weights, model.get("structural_constants") or {}
    )
    rendered_lines = rendered.splitlines(keepends=True)
    new_text = (
        "".join(lines[: begin + 1]) + rendered + "".join(lines[end:])
    )
    check_region_only(original_text, new_text, begin, end, len(rendered_lines))

    price_rel = str(path.relative_to(repo_root))
    try:
        exp_rel = str(exp.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        exp_rel = None
    problems = _status_problems(repo_root, price_rel, exp_rel)
    if problems:
        raise contract.ToolError(
            "the worktree is not clean outside this tool's own files; "
            "refusing to write:\n  " + "\n  ".join(problems),
            2,
        )
    outside = _outside_marker_changes(repo_root, price_rel, begin, end)
    if outside:
        raise contract.ToolError(
            "the price file already has uncommitted changes outside the "
            "markers; refuse to mix them into this write",
            2,
        )

    if dry_run:
        print(
            "".join(
                difflib.unified_diff(
                    original_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=str(path),
                    tofile=str(path),
                )
            ),
            file=out,
        )
        return 0

    path.write_text(new_text, encoding="utf-8")
    try:
        diff = _git(
            repo_root, ["diff", "--no-color", "-U0", "--", price_rel]
        )
        if diff.returncode:
            raise contract.ToolError(
                f"git diff failed: {diff.stderr.strip()}", 1
            )
        hunks = parse_hunks(diff.stdout)
        if not hunks:
            raise contract.ToolError(
                "write-back produced no diff in the price file", 1
            )
        if not hunks_within(hunks, begin, end, len(rendered_lines)):
            raise contract.ToolError(
                "git diff shows a change outside the marker region; "
                "restoring the file",
                1,
            )
        test_summary = run_tests(op, repo_root)
    except BaseException:
        path.write_text(original_text, encoding="utf-8")
        raise

    store.write_json(
        store.writeback_path(exp),
        {
            "op": op.name,
            "chip": op.chip_dtype_key[0],
            "dtype": op.chip_dtype_key[1],
            "file": price_rel,
            "markers": {
                "begin": source.begin_marker,
                "end": source.end_marker,
            },
            "weights": weights,
            "structural_constants": model.get("structural_constants") or {},
            "model_sha256": model_sha,
            "scores_sha256": store.sha256_file(store.scores_path(exp)),
            "max_regret": max_regret,
            "wrote_at_utc": store.utc_now(),
            "tests": test_summary,
        },
    )
    print(f"wrote {price_rel} between the markers", file=out)
    print(
        "".join(
            difflib.unified_diff(
                original_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=price_rel,
                tofile=price_rel,
            )
        ),
        file=out,
    )
    print(f"tests: {test_summary}", file=out)
    return 0
