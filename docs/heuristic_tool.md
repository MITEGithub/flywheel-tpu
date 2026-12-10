# Block-size heuristic tool

`python -m flywheel_tpu.heuristic_tool --op <op> <command>`

The design it implements is `flywheel-tpu-history/heuristic-tool-design.md`.
One experiment is one directory, `results/<op>_heuristic/<date>/` unless
`--exp` says otherwise. `cells.jsonl` lists the fit shapes; `--exp` paths are
relative to the repository root.

## Commands

| command | reads | writes | exit |
|---|---|---|---|
| `list` | cells | nothing | 0; 2 if the contract is incomplete |
| `import` | a source measurement JSONL | `cells.jsonl`, `measurements/` | 0; 4 without usable rows |
| `check` | candidate cells, `--seen` logs | nothing | 0; 1 if a shape was seen or has no legal config |
| `smoke` | cells | `smoke.jsonl` | 0 even with OOM; 3 if the TPU lock is busy |
| `measure` | cells, smoke (or `--plan`) | `measurements/<cell>.jsonl` | 0; 4 without smoke |
| `fit` | measurements | `model.json` | 0; 4 without a successful measurement; 6 with `--fail-on-excluded` and an incomplete lattice |
| `fit --sweep FILE` | measurements, a variants JSON | nothing | scores each variant by LOSO and prints the best; writes no model |
| `freeze` | model, `--cells` | `frozen_predictions.json`, `heldout_cells.jsonl` | 0; 2 on a fit/burned collision |
| `score` | frozen, measurements | `scores.json` (incl. `cost_vs_time`), `burned_cells.json` | 0; 1 if a pick was unmeasured or failed to build |
| `iterate` | new features, old measurements | `model.json` | 0; 5 if the new legal set has an untested config |
| `write` | model, scores | the literal between the markers, `write_back.json` | 0; 4 without this round's score, 6 without a marker |

`smoke` and `measure` are the only commands that may claim the TPU. Everything
else runs with `JAX_PLATFORMS=cpu`. Both run in-process on the machine that
launches them: `smoke` calls the operator's `compile_probe`, and `measure`
calls `measure_probe` under a local flock. This repository does not upload a
plan or open an SSH session. A machine without a TPU cannot run those two
commands; run them on the machine that has one.

`local_runner_path()`, when an operator defines it, names a script you run
yourself on that machine. The tool does not upload it. Only `kda`, `gdn` and
equal-length `fwd` define one: `ops/kda_local_runner.py`,
`ops/gdn_local_runner.py`, `ops/fwd_local_runner.py`.

`measure --plan <file>` times an explicit `{shape, config}` list (the runner's
`{"plans": [...]}` JSON or a JSONL) and skips both the smoke gate and
`legal()`. It exists to audit the lattice: a config that `legal()` dropped can
still be timed, then imported, and the next `fit` prints it in the lattice
audit.

`fit` audits the lattice on every run: a measured config outside `legal()`
that beats the best in-lattice config on its shape is printed with its
speedup, and recorded in `model.json` under `fit.excluded_faster`.
`--fail-on-excluded` turns that into exit 6.

`fit --sweep FILE` reads `{"variants": [{"name": ..., "overrides": {...}}]}`
and refits the prices under each variant without writing `model.json`: the
operator's `apply_variant(overrides)` sets and restores its module constants
(e.g. `fold_theta`, `width_beta`, `width_include_fold`), then the same
relative-error solve and leave-one-shape-out scoring run per variant. Use it
for structural choices (θ, β, fold-in-steps) instead of one-off scripts; the
LOSO-best variant is printed.

`import` reads either an event log (`"event": "measurement"` / `"error"`, as
the FWD distance script writes) or plain rows. It merges into the experiment,
so a screen file plus a later held-out file can both land in one directory.
`check` is the guard before that batch is frozen: it compares candidate
canonical shapes against the fit set, `burned_cells.json`, and every
`--seen` JSONL, and refuses a shape it has seen.

A complete round:

```
list -> smoke -> measure -> fit -> freeze --cells heldout.jsonl
     -> smoke --cells heldout_cells.jsonl
     -> measure --cells heldout_cells.jsonl
     -> score -> write --yes
```

The second smoke/measure round passes `--cells heldout_cells.jsonl`: the
held-out shapes must stay out of `cells.jsonl` (the fit set), so they are
smoke'd and timed through the override. `freeze` copies the batch to
`heldout_cells.jsonl`, which is the file to reuse.

`score` also fits one through-origin scale (ms per cost unit) over every
measured legal config of the batch and prints, per cell, the predicted vs
measured ms for the pick and the oracle, the cost ratio against the time
ratio, and whether the ranking agrees. A large price error with an agreeing
rank is a level (pricing) error; a disagreeing rank is what produced the
regret. The summary is stored under `scores.json.cost_vs_time`. `score` records
the whole frozen batch in `burned_cells.json`, including when it fails, so that
batch is not a fresh held-out later.

`iterate` re-solves the prices from the existing measurements using the
operator's current `features`; it never measures. A re-fit whose payload is
otherwise unchanged keeps the existing `model.json` bytes (the timestamp alone
would move), so `score` still accepts a batch frozen against that model. If
`legal()` grew, the new configs must be smoke'd and measured first. A new
model invalidates the old `scores.json`, so `write` then refuses until a new
batch is frozen and scored.

## Write-back decision

The user chose the suggested option: **replace the whole marker region**,
comments included. Comments belong outside the two marker lines. The tool
keeps the markers themselves, verifies that the text outside them is
byte-identical, and then requires `git diff -U0` to report hunks only inside
the region. If the diff escapes, or the operator's own tests fail, the original
bytes are restored.

## External operators and the generic cost function

`--op` accepts three forms; the bare names keep working and are listed by
`--help`:

```
python -m flywheel_tpu.heuristic_tool --op kda list
python -m flywheel_tpu.heuristic_tool --op my_pkg.my_operator list
python -m flywheel_tpu.heuristic_tool --op /abs/path/op.py list
```

The second and third forms resolve as follows (`ops.get` in
`flywheel_tpu/heuristic_tool/ops/__init__.py`):

* a dotted (or top-level) module name is imported with `importlib.import_module`;
* a path ending in `.py`, or containing `/`, is loaded with
  `importlib.util.spec_from_file_location`. Relative paths resolve against the
  repository root, like `--exp` and `--cells`.

External modules use the same contract as the built-ins and must expose a
module-level `OP` object. `list`'s default experiment directory is
`results/<op.name>_heuristic/<date>`, so a `.py` path does not leak slashes
into the path.

`legal()` is required and has no generic default. The contract makes the
built-in/external split explicit rather than leaving it to this document:
`ops.get` marks every in-tree operator with `builtin = True` (read by
`contract.is_builtin`), and `contract.validate` raises a `ContractError`
(exit 2) that says an external operator must supply its own `legal(shape)`.
Only the kernel author knows which tiles compile, so the tool never invents
one.

`features()` is optional. When an operator has neither `features()` nor
`feature_keys`, `contract.validate` installs the generic workload-only basis.
It is defined in exactly one place, `flywheel_tpu/heuristic_tool/contract.py`
(`GENERIC_FEATURE_KEYS`, `generic_features`):

| key | formula |
|---|---|
| `shape_scale` | product of every numeric scalar in `shape` (nested dicts/lists walked; booleans and strings skipped); `0.0` if there are none |
| `config_scale` | the same product over `config`; `0.0` if there are none |
| `const` | exactly `1.0` |

Dict values are multiplied in sorted key order so the value is deterministic.
The key order is fixed, and `fit`, `model.json`, `score` and `write` all use
it, so they agree. These are work counts, not kernel physics: they cannot
express a tile-width efficiency or a pipeline cliff, so a real operator that
wants accuracy should still supply `features()`. When `features()` is present
it is authoritative and the generic basis is never used.

`write` still needs the operator's own `render_prices(weights, constants)`
(and a `price_source()` pointing at the markers): the tool cannot invent the
Python syntax of the user's price file. That hook is orthogonal to
`features()` — a generic-feature operator with `render_prices()` can complete
the whole chain.

The registration, generic-feature and legal-contract paths are covered on CPU
by `tests/heuristic_tool/test_registration.py`,
`test_generic_features.py` and `test_legal_contract.py`, including a full
fit → freeze → score → write round on a `features()`-less operator with
synthetic measurements. None of it has been run against a TPU.

## Default operators

`--op` with a built-in name uses the production cost already in this
repository. `features()` is that cost. The generic three-term basis is never
installed for these names. An operator that is not in the repo, and that omits
`features()`, gets the generic basis above.

`features()` prices a fit or a measurement (realized lengths, or a trial
`bases`, when the operator has them). `predict_features()`, when present, is
what selection uses: compile time cannot see per-sequence lengths, so it prices
the shared length prior and ignores realized lengths and trial bases.

| name | production cost | chip / dtype |
|---|---|---|
| `kda` | `const, program, tiles, dma, state, conv, math, pad` | TPU v6 / bfloat16 |
| `gdn` | `const, program, step, tile, dma, halo, chunk_math, state_math, conv_math, pad` | TPU v6 / bfloat16 |
| `fwd` | `program, tiles, q_dma, mma` (equal-length only) | TPU v6e / bfloat16 |
| `fwd_varlen` | `const, program, tiles, q_dma, kv_dma, mma, pad, processed` | TPU v6e / bfloat16 |
| `paged` | `const, program, kv_stage, qtiles, pad, fragments, work` | TPU v6 / bfloat16 |
| `bwd` | `compute, compute_underfill, compute_overflow, compute_d64_overflow, vector, mask, dma, steps, tiles` | TPU v6 / bfloat16 |
| `kvcache` | `const, load, steps` (packed paged decode) | TPU v6 / bfloat16 |
| `kvcache_contiguous` | `items, full, partial, keys, occ_item, occ_stage` (no page table) | TPU v6 / bfloat16 |
| `mla_decode` | `columns, steps` | TPU v6e / bfloat16 |
| `mla_prefill` | `work, blocks, rows, q_tokens, item_rows` (`work` stays 1) | TPU v6e / bfloat16 |

KDA, GDN and equal-length FWD each have a local timing script. The other seven
do not. What each operator costs, and which shapes it covers, is one file per
operator in `docs/block_heuristics.md`. Prices are written back through each
operator's `price_source()` markers.

## KDA adaptation

`flywheel_tpu/heuristic_tool/ops/kda.py` maps the existing KDA module:

* `legal` <- `candidates(... bases_at_mean(batch mean))`, returned as
  `{"tile": int, "chunk": int}` dicts (so they compare equal to measured
  configs);
* `features` <- `feature_terms_for_lengths(...)` (exact ragged lengths) and
  `predict_features` <- `expected_feature_terms(...)` (prior at the batch
  mean), with eight keys: `const, program, tiles, dma, state, conv, math, pad`;
* `default_config` <- `(128, 64)`;
* `chip_dtype_key` <- `("TPU v6", "bfloat16")`;
* `price_source` <- the `TPU_V6_BF16` literal between the two markers in
  `flywheel_tpu/linear_attention/kda_block_heuristic.py`.

The pipeline cliff (`TILE_STREAM_LIMIT` / `SERIALIZED_FACTOR`) is not a linear
term. `structural_factor()` returns the multiplier above the threshold, and
`fit` excludes those rows from the least-squares system; the constants are
recorded separately in `model.json` under `structural_constants`. This mirrors
the KDA distiller, which fits fast-regime rows and keeps the cliff ratio out of
the linear solve.

## GDN adaptation

`flywheel_tpu/heuristic_tool/ops/gdn.py` maps the GDN prefill module:

* `legal` <- `candidates(num_tokens, nseqs, n_kq, n_v, d_k, d_v,
  kernel_size)`, returned as `{"tile": int, "chunk": int}` dicts. Only
  compile-time constants go in: the production heuristic fixes the kernel's
  compiled shape, so it cannot see `lengths`, `max_len` or caller `bases`. Its
  lattice is capped by the batch mean, and the measured split must not widen
  it — a runtime pick could never choose such a config;
* `features` <- `gdn_varlen_offline.feature_terms_for_lengths(...)`. This is
  the exact per-sequence pricing of the realized ragged split and is used by
  the fit and measurement grid only;
* `predict_features` <- `gdn_block_heuristic.expected_feature_terms(...)`.
  Prices the static-shape deployment path over the fixed internal length
  prior at the batch mean; no `bases`/`lengths` are passed;
* `default_config` <- `(128, 64)`, `chip_dtype_key` <- `("TPU v6",
  "bfloat16")`, ten feature keys: `const, program, step, tile, dma, halo,
  chunk_math, state_math, conv_math, pad`;
* `price_source` <- the `TPU_V6_BF16` literal between the two markers in
  `flywheel_tpu/linear_attention/gdn_block_heuristic.py`.

The 2026-11-30 refactor split the module: production entry points
(`choose_gdn_block_config`, `resolve_gdn_block_sizes`, `fits_domain`,
`candidates`, `GdnBlockHeuristic.feature_terms/.cost`) take compile-time
constants only, and the exact per-length helpers moved to
`gdn_varlen_offline.py` (which imports `_linear_terms` and `_lattice` from the
production module). `tests/heuristic_tool/test_gdn_op.py` guards that the
adapter never passes `bases`, `lengths` or `max_len` to production, and that
`predict_features` prices the fixed internal prior.

## FWD equal-length

`fwd` is the equal-length dense forward. Variable-length FWD is the separate
operator `fwd_varlen`.

`flywheel_tpu/heuristic_tool/ops/fwd.py` prices four terms: `program`, `tiles`,
`q_dma`, `mma`. The lattice is `q_block × head_fold × q_cblock × kv_cblock`,
with `kv_block = q_block`. Configs use the reference harness field names, so an
existing screen imports without translation. The local timing script is
`ops/fwd_local_runner.py`. You run it on the machine that has the TPU; the tool
does not upload it.

```
python -m flywheel_tpu.heuristic_tool --op fwd import --source <screen.jsonl>
```
