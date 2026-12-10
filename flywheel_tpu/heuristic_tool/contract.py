"""The operator contract the block-size heuristic tool consumes.

An operator opts in by exposing one object (normally a module-level singleton
in ``flywheel_tpu/heuristic_tool/ops/``) with the fields and methods below. The
tool never guesses function names: everything it needs is on the contract.

Required:

  name              str, also the ``--op`` value and the experiment dir prefix;
  chip_dtype_key    ``(chip, dtype)``, e.g. ``("TPU v6", "bfloat16")``;
  default_config    the config used when there is no fitted table;
  legal(shape)      the configs the kernel may launch with on this shape;
  price_source()    where write-back goes: a PriceSource.

  Built-ins ship a measured ``legal()``. An external operator must supply its
  own: there is no generic default, because only the kernel author knows which
  tiles it can compile. ``validate`` says so explicitly when an external
  operator omits it. Built-ins are recognized by the ``builtin = True``
  attribute the registry sets (``ops.get``; see ``is_builtin``); an external
  module can set it too, but that only changes the wording of the error, never
  removes the requirement.

Cost function (one of two forms):

  features(shape, config) + feature_keys
                    the work terms of one candidate, keyed by feature_keys.
                    This is authoritative whenever it is present.
  (neither)         the generic workload-only basis below is used. The tool
                    supplies ``GENERIC_FEATURE_KEYS`` as ``feature_keys`` and
                    ``generic_features`` as ``features``, so a user operator
                    needs no kernel physics at all to run every command.

Optional, and only needed by the commands that use them:

  fixed_weights     dict[str, float] of prices pinned instead of fitted. The
                    keys must be in ``feature_keys``; ``fit`` subtracts those
                    columns from the target and solves only the free columns,
                    while ``model.json`` and write-back still carry every key.
  structural_factor(shape, config)
                    a multiplicative, non-additive effect (KDA's pipeline
                    cliff). It is a structural constant, not a fitted weight:
                    ``fit`` drops rows where it is not 1 and records it in
                    model.json instead of putting it in the linear system.
  predict_features(shape, config)
                    the work terms used when *choosing* a config: for a
                    distribution operator these are the expected features
                    under its length distribution, not the features of the
                    concrete shape. Fitting (``fit``'s linear solve) always
                    uses ``features``; selection/scoring (``predicted_pick``,
                    ``freeze``, ``score``) uses this method when present.
  structural_constants()
                    the constants recorded alongside the weights.
  render_prices(weights, structural)
                    the exact text written between the price markers.
  compile_probe(shape, config)
                    compile one candidate; raise on failure. Used by ``smoke``
                    and only ever called on a TPU.
  measure_probe(shape, config, warmup, iters, rounds)
                    median ms of one candidate. Used by ``measure`` on this
                    machine.
  local_runner_path()
                    a script you run on this machine to time one plan file.
                    The tool does not upload it.
  existing_tests()
                    the operator's own pytest paths; ``write`` runs them and
                    reverts on failure.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any, Protocol, runtime_checkable


class ToolError(Exception):
    """A failure with the exit code the design assigns to it."""

    exit_code = 1

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class ContractError(ToolError):
    """The operator does not satisfy the contract (CLI exit code 2)."""

    exit_code = 2


@dataclasses.dataclass(frozen=True)
class PriceSource:
    """The marker region write-back replaces.

    ``path`` may be absolute or relative to the repository root. Both markers
    are comment lines that do not execute. The whole region between them is
    replaced, including any comments inside it (comments belong outside).
    """

    path: pathlib.Path | str
    begin_marker: str
    end_marker: str


# ---------------------------------------------------------------------------
# Generic workload-only cost function
#
# This is the one and only definition of the default feature set. A user
# operator that supplies only ``legal()`` / ``default_config`` /
# ``price_source()`` gets these terms automatically; an operator with its own
# ``features()`` never sees them (``features()`` stays authoritative).
#
# The terms are pure work counts derivable from the shape and the config, with
# no kernel physics:
#
#   shape_scale  product of every numeric scalar in ``shape`` (nested dicts and
#                lists are walked; booleans and strings are ignored). Represents
#                how much input the call processes. 0.0 when the shape has no
#                numbers.
#   config_scale product of every numeric scalar in ``config`` (same walk).
#                Represents the loop/tile counts the config asks for. 0.0 when
#                the config has no numbers.
#   const        exactly 1.0, the per-call term.
#
# The order is fixed and is what ``fit``, ``model.json``, ``score`` and
# ``write`` all use, so they always agree.
GENERIC_FEATURE_KEYS: tuple[str, ...] = (
    "shape_scale", "config_scale", "const"
)


def _numeric_product(value: Any) -> float:
    """Product of all numeric scalars inside a JSON-like value, or 0.0.

    Dicts are walked in sorted key order so the value is deterministic across
    process runs (float multiplication is not associative). Booleans are
    Python ints but are not work counts, so they are skipped. An empty product
    (no numeric scalar anywhere) is reported as 0.0 rather than 1.0: a shape
    with no numbers has no derivable work.
    """
    total = 1.0
    found = False
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            found = True
            total *= float(item)
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                stack.append(item[key])
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return total if found else 0.0


def generic_features(shape: dict, config: Any) -> dict[str, float]:
    """The generic workload-only work terms, keyed by GENERIC_FEATURE_KEYS."""
    return {
        "shape_scale": _numeric_product(shape),
        "config_scale": _numeric_product(config),
        "const": 1.0,
    }


class _GenericFeatureOp:
    """Delegate to ``op`` but supply ``features()`` and ``feature_keys``.

    Used when an operator provides no ``features()``. ``__getattr__`` forwards
    every other member (``legal``, ``price_source``, ``default_config``,
    ``predict_features``, the optional hooks), so the wrapped object is a
    drop-in contract object for the rest of the tool.
    """

    feature_keys = GENERIC_FEATURE_KEYS

    def __init__(self, op: Any):
        self._op = op

    def __getattr__(self, name: str) -> Any:
        return getattr(self._op, name)

    def features(self, shape: dict, config: Any) -> dict[str, float]:
        return generic_features(shape, config)


#: Attribute the registry sets on built-in operators (see ``ops.get``).
BUILTIN_FLAG = "builtin"


def is_builtin(op: Any) -> bool:
    """True when ``op`` was registered by the in-tree operator registry."""
    return bool(getattr(op, BUILTIN_FLAG, False))


@runtime_checkable
class OpContract(Protocol):
    name: str
    chip_dtype_key: tuple[str, str]
    default_config: Any
    feature_keys: tuple[str, ...]

    def legal(self, shape: dict) -> list: ...

    def features(self, shape: dict, config: Any) -> dict[str, float]: ...

    def price_source(self) -> PriceSource: ...


REQUIRED_CALLABLES = ("legal", "price_source")


def validate(op: Any) -> OpContract:
    """Check the contract surface; return the object the tool should use.

    The return value may be a wrapper: when the operator has no ``features()``
    the generic workload-only basis is installed (``_GenericFeatureOp``), and
    every later command sees the same ``feature_keys``. Operators that define
    ``features()`` are returned unchanged.

    Only the surface is checked: calling ``legal`` needs a real shape, so that
    is the caller's job.
    """
    errors: list[str] = []
    name = getattr(op, "name", None)
    if not isinstance(name, str) or not name:
        errors.append("name: expected a non-empty str")
    key = getattr(op, "chip_dtype_key", None)
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not all(isinstance(part, str) and part for part in key)
    ):
        errors.append("chip_dtype_key: expected a (chip, dtype) pair of str")
    if not hasattr(op, "default_config"):
        errors.append("default_config: missing")
    features = getattr(op, "features", None)
    if features is not None and not callable(features):
        errors.append("features(): present but not callable")
    use_generic_features = features is None
    if not use_generic_features:
        keys = getattr(op, "feature_keys", None)
        if (
            not isinstance(keys, tuple)
            or not keys
            or not all(isinstance(k, str) and k for k in keys)
            or len(set(keys)) != len(keys)
        ):
            errors.append(
                "feature_keys: expected a non-empty tuple of unique str"
            )
    # fixed_weights is optional: an operator may pin some prices instead of
    # fitting them (e.g. a term whose price is known from another measurement).
    # The keys must name terms in feature_keys; the generic basis supplies its
    # own feature_keys, so an operator without features() is checked against
    # GENERIC_FEATURE_KEYS.
    fixed = getattr(op, "fixed_weights", None)
    if fixed is not None:
        if not isinstance(fixed, dict):
            errors.append("fixed_weights: expected a dict[str, float]")
        else:
            available_keys = (
                op.feature_keys if not use_generic_features
                else GENERIC_FEATURE_KEYS
            )
            unknown = [key for key in fixed if key not in available_keys]
            if unknown:
                errors.append(
                    "fixed_weights: keys not in feature_keys: "
                    f"{sorted(unknown)}"
                )
            bad_values = [
                key
                for key, value in fixed.items()
                if isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ]
            if bad_values:
                errors.append(
                    "fixed_weights: values must be finite numbers: "
                    f"{sorted(bad_values)}"
                )
    for method in REQUIRED_CALLABLES:
        if not callable(getattr(op, method, None)):
            if method == "legal" and not is_builtin(op):
                errors.append(
                    "legal(): an external operator must supply its own "
                    "legal(shape); the tool has no generic default because "
                    "only the kernel knows which tiles compile (built-ins "
                    "ship a measured one)"
                )
            elif method == "legal":
                errors.append(
                    "legal(): a built-in operator has no legal(); this is a "
                    "bug in the registry, not in your data"
                )
            else:
                errors.append(f"{method}(): missing or not callable")
    # predict_features is optional: operators that fit on the actual shape's
    # features (kda, fwd) keep working unchanged. When present it is a real
    # contract method, so the surface check is the same as for features().
    # Its key set is checked wherever it is called, just like features(): no
    # shape is available here, so validate() cannot invoke it.
    if hasattr(op, "predict_features") and not callable(
        getattr(op, "predict_features", None)
    ):
        errors.append("predict_features(): present but not callable")
    if not errors:
        try:
            source = op.price_source()
        except Exception as exc:  # noqa: BLE001 - surface it as a contract error
            errors.append(f"price_source(): raised {type(exc).__name__}: {exc}")
        else:
            if not isinstance(source, PriceSource):
                errors.append("price_source(): expected a PriceSource")
            elif not str(source.path) or not source.begin_marker or not (
                source.end_marker
            ):
                errors.append("price_source(): empty path or marker")
            elif source.begin_marker == source.end_marker:
                errors.append("price_source(): begin and end markers are equal")
    if errors:
        raise ContractError(
            f"operator contract for {name or '<unnamed>'} is incomplete:\n  "
            + "\n  ".join(errors)
        )
    if use_generic_features:
        # No features(): install the documented generic workload basis. The
        # wrapper keeps every other member (legal, price_source, predict_
        # features, optional hooks) reachable unchanged.
        op = _GenericFeatureOp(op)
    return op


def config_key(config: Any) -> str:
    """A stable JSON key for a config (list or dict, operator-defined)."""
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def config_as_list(config: Any) -> Any:
    """JSON round-trip so tuples and lists compare equal after loading."""
    return json.loads(json.dumps(config))


def structural_factor(op: Any, shape: dict, config: Any) -> float:
    """The non-additive multiplier, or 1.0 when the operator has none."""
    fn = getattr(op, "structural_factor", None)
    return float(fn(shape, config)) if callable(fn) else 1.0


def parallel_factor(op: Any, shape: dict, config: Any) -> float:
    """The operator's soft parallelism multiplier, or 1.0 when it has none."""
    fn = getattr(op, "parallel_factor", None)
    return float(fn(shape, config)) if callable(fn) else 1.0


def structural_constants(op: Any) -> dict[str, Any]:
    fn = getattr(op, "structural_constants", None)
    return dict(fn()) if callable(fn) else {}


def _terms(
    op: Any, shape: dict, config: Any, *, selection: bool
) -> dict[str, float]:
    """The work terms for one candidate, with the key-set contract enforced.

    The boundary is deliberate:

    * ``selection=True`` is deployment: pick the config the heuristic will
      launch (``freeze`` and the cost/rank report in ``score``). A
      distribution operator's length prior lives here, via
      ``predict_features``; without that method this falls back to
      ``features`` and behaviour is exactly as before.
    * ``selection=False`` is fitting/diagnostics: the linear solve and the
      in-sample / leave-one-shape-out regret printed by ``fit`` describe the
      measured shape itself, so they always use ``features``.

    Both paths validate the returned key set against ``feature_keys`` with
    the same rule.
    """
    if selection:
        source = getattr(op, "predict_features", None)
        if callable(source):
            label = "predict_features()"
        else:
            source, label = op.features, "features()"
    else:
        source, label = op.features, "features()"
    terms = source(shape, config)
    missing = [key for key in op.feature_keys if key not in terms]
    extra = [key for key in terms if key not in op.feature_keys]
    if missing or extra:
        raise ContractError(
            f"{label} keys do not match feature_keys: missing={missing} "
            f"extra={extra}"
        )
    return terms


def predicted_cost(
    op: Any,
    weights: dict[str, float],
    shape: dict,
    config: Any,
    *,
    selection: bool = True,
) -> float:
    """sum(price_i * work_i) * structural factor * parallelism factor.

    ``selection=True`` (the default) is the deployment cost: it uses
    ``predict_features`` when the operator has it. ``selection=False`` is for
    fit diagnostics and uses ``features`` -- see ``_terms`` for the rule.
    """
    terms = _terms(op, shape, config, selection=selection)
    total = sum(float(weights[key]) * float(terms[key]) for key in op.feature_keys)
    return (
        total
        * structural_factor(op, shape, config)
        * parallel_factor(op, shape, config)
    )


def predicted_pick(
    op: Any, weights: dict[str, float], shape: dict
) -> tuple[Any | None, list[tuple[Any, float]]]:
    """The cheapest legal config and the whole legal set ordered by cost.

    The tie-break is the JSON key, so a run is deterministic. This is a
    deployment decision, so the costs come from ``predicted_cost`` with
    ``selection=True`` (``predict_features`` when the operator provides it).
    """
    ranked = sorted(
        (
            (
                config,
                predicted_cost(op, weights, shape, config, selection=True),
            )
            for config in op.legal(shape)
        ),
        key=lambda item: (item[1], config_key(item[0])),
    )
    return (ranked[0][0] if ranked else None), ranked


def resolve_path(path: pathlib.Path | str, repo_root: pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    return path if path.is_absolute() else repo_root / path
