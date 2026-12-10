"""Operator registry: the in-tree operators plus user-supplied ones.

``--op`` accepts three forms:

* a built-in name (``kda``, ``gdn``, ``fwd``, ``fwd_varlen``, ``paged``,
  ``bwd``, ``kvcache``, ``kvcache_contiguous``, ``mla_decode``,
  ``mla_prefill``), imported lazily from this package so a bare ``--help``
  loads no JAX;
* a dotted module path (``my_package.my_operator``), imported with
  ``importlib.import_module``;
* a ``.py`` path (``/abs/path/op.py`` or ``path/from/repo/root/op.py``),
  loaded with ``importlib.util.spec_from_file_location``. Relative paths are
  resolved against the repository root, like the tool's other path options.

An external module must expose the same contract object the built-ins do: a
module-level ``OP``. ``contract.validate`` then checks it exactly as it checks
a built-in, and the module is recognized as external (so a missing ``legal()``
is reported as an external operator's omission).

Built-ins are marked ``builtin = True`` on the object returned by ``get`` so
``contract.is_builtin`` can tell them apart from user modules.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import pathlib
import sys

from ..contract import ToolError

_BUILTINS: tuple[str, ...] = (
    "kda",
    "gdn",
    "fwd",
    "fwd_varlen",
    "paged",
    "bwd",
    "kvcache",
    "kvcache_contiguous",
    "mla_decode",
    "mla_prefill",
)


def names() -> tuple[str, ...]:
    """The built-in operator names, in help/listing order."""
    return _BUILTINS


def is_builtin(spec: str) -> bool:
    """True when ``spec`` names an in-tree operator (not a module/path)."""
    return spec in _BUILTINS


def get(spec: str):
    """Resolve ``--op`` to a contract object; raise ToolError(exit 2) if not.

    The returned object is not validated here: ``cli`` runs
    ``contract.validate`` next, so built-ins and external modules go through
    exactly the same check.
    """
    if spec in _BUILTINS:
        module = importlib.import_module(f".{spec}", __name__)
        op = module.OP
        # Explicit marker: contract.is_builtin() reads this. The classes are
        # plain, so this is a normal attribute.
        op.builtin = True
        return op
    module = _load_module(spec)
    op = getattr(module, "OP", None)
    if op is None:
        raise ToolError(
            f"operator module {spec!r} does not define OP; an external "
            "operator module must expose a contract object named OP, the same "
            "way flywheel_tpu.heuristic_tool.ops does",
            2,
        )
    return op


def _load_module(spec: str):
    if _looks_like_path(spec):
        return _load_file(spec)
    try:
        return importlib.import_module(spec)
    except ModuleNotFoundError as exc:
        # ``exc.name`` is the module that failed to import. If it is the spec
        # itself, the operator module does not exist; if it is one of the
        # user's dependencies, the module exists but is broken.
        if "." not in spec and exc.name == spec:
            raise ToolError(
                f"unknown operator {spec!r}; built-in names: "
                f"{', '.join(names())}. For your own operator, pass a dotted "
                "module (e.g. my_pkg.my_op) or a .py path.",
                2,
            ) from exc
        raise ToolError(
            f"cannot import operator module {spec!r}: "
            f"{type(exc).__name__}: {exc}",
            2,
        ) from exc
    except Exception as exc:  # noqa: BLE001 - reported as a contract error
        raise ToolError(
            f"cannot import operator module {spec!r}: "
            f"{type(exc).__name__}: {exc}",
            2,
        ) from exc


def _looks_like_path(spec: str) -> bool:
    return spec.endswith(".py") or "/" in spec or "\\" in spec


def _load_file(spec: str):
    from .. import store

    path = pathlib.Path(spec).expanduser()
    if not path.is_absolute():
        path = store.repo_root() / path
    if not path.is_file():
        raise ToolError(f"operator file {path} does not exist", 2)
    digest = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]
    module_name = f"_flywheel_heuristic_op_{digest}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ToolError(f"cannot load operator file {path}", 2)
    module = importlib.util.module_from_spec(module_spec)
    # Register before exec so a module that imports itself sees one instance.
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - reported as a contract error
        sys.modules.pop(module_name, None)
        raise ToolError(
            f"operator file {path} failed to import: "
            f"{type(exc).__name__}: {exc}",
            2,
        ) from exc
    return module
