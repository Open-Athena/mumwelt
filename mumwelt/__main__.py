"""Allow `python -m mumwelt` — but prefer `mum` (installed via `uv tool install`)."""

import sys

try:
    from mumwelt.cli import main
except ImportError as exc:
    dep = exc.name or "a dependency"
    print(
        f"mumwelt: missing {dep}. "
        "Use the `mum` command (installed via `uv tool install mumwelt`) "
        "or run with `uv run python -m mumwelt.cli`.",
        file=sys.stderr,
    )
    sys.exit(1)

main()
