"""Command-line entry point: `python -m mathformula`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .client import DEFAULT_MODEL, NvidiaClient, NvidiaError
from .convert import OUTPUT_FORMATS, NoMathFound, convert


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from .env without adding a dependency.

    Real environment variables win, so an exported key is never shadowed.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mathformula",
        description="Convert an image of math, or a description of it, into LaTeX.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text describing the math, e.g. \"the integral of x squared from 0 to 1\".",
    )
    parser.add_argument("-i", "--image", help="Path to an image of the math (png/jpeg/gif/webp).")
    parser.add_argument(
        "-f",
        "--format",
        default="latex",
        choices=OUTPUT_FORMATS,
        dest="output_format",
        help="Output notation (default: latex).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=f"Model id (default: $NVIDIA_MODEL or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print the model's reply verbatim, skipping fence/delimiter cleanup.",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Per-request timeout in seconds (default: 60)."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    args = build_parser().parse_args(argv)

    if not args.text and not args.image:
        # Allow piping: cat problem.txt | mathformula
        if not sys.stdin.isatty():
            args.text = sys.stdin.read().strip()
    if not args.text and not args.image:
        print("error: provide text, --image, or piped stdin.", file=sys.stderr)
        return 2

    try:
        client = NvidiaClient(model=args.model, timeout=args.timeout)
        result = convert(
            text=args.text,
            image_path=args.image,
            output_format=args.output_format,
            client=client,
            model=args.model,
            raw=args.raw,
        )
    except NoMathFound as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (NvidiaError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
