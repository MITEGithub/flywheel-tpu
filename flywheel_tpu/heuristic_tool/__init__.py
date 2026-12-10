"""Maintain the per-(chip, dtype) prices of a block-size heuristic.

The tool does four things: expand an operator's legal lattice and compile it
(``smoke``), solve the additive prices on measured times (``fit``), score a
frozen held-out batch (``score``), and write the prices into the operator's
own configuration literal (``write``). It never chooses a block at runtime and
never edits ``legal()``.

Entry point: ``python -m flywheel_tpu.heuristic_tool --op kda <command>``.
"""

__all__ = ["main"]


def main(argv=None):
    from .cli import main as _main

    return _main(argv)
