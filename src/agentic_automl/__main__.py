"""CLI entry point for foundational configuration and workspace checks (F1.4/F1.5)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from agentic_automl.config.bootstrap import bootstrap_application
from agentic_automl.config.errors import FoundationError
from agentic_automl.config.settings import _UNSET


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-automl",
        description="Agentic AutoML foundational runtime check.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration, workspace root, and logging bootstrap, then exit.",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to a local .env file (ignored in testing unless explicitly passed).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run foundational CLI bootstrap and report safe startup summary."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    env_file = args.env_file if args.env_file is not None else _UNSET

    try:
        ctx = bootstrap_application(env_file=env_file)
    except FoundationError as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    print(
        f"agentic-automl ready | environment={ctx.environment.value} | "
        f"workspace_root={ctx.workspace.root} | "
        f"log_level={ctx.config.app.log_level.value} | "
        f"log_format={ctx.config.app.log_format.value}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
