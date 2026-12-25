"""Inspect screenshots for faint text and overlapping elements."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

EXIT_OK, EXIT_FINDINGS, EXIT_ERROR, EXIT_INCOMPLETE = 0, 1, 2, 3

EPILOG = """exit codes:
  0  every check ran and found nothing
  1  at least one defect found
  2  an image could not be inspected, or the command was wrong
  3  nothing found, but some checks could not run
"""


def format_report(name: str, report) -> str:
    lines = [name]
    for finding in report.findings:
        lines.append(f"  {finding.category}: {finding.element}")
        lines.append(f"      {finding.description}")
    if not report.findings:
        checked = [c for c in ("contrast", "overlap") if c not in report.not_checked]
        if checked:
            lines.append(f"  No {' or '.join(checked)} problems found")
    for check, reason in report.not_checked.items():
        lines.append(f"  NOT CHECKED, {check}: {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vlm-inspect", description=__doc__, epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("images", nargs="+", type=Path, metavar="IMAGE")
    parser.add_argument("--json", action="store_true", help="print full results as JSON")
    parser.add_argument(
        "--allow-download", action="store_true",
        help="download the model from Hugging Face if it is missing (about 3 GB)",
    )
    args = parser.parse_args(argv)
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # Imported late: they are slow, and the setting above must come first.
    from PIL import Image

    from vlm_inspect.inspector import inspect_image
    from vlm_inspect.runner import LocalVLMRunner

    runner = LocalVLMRunner()  # loads the model only when a screen needs it
    results = []
    failed = found = incomplete = False
    for path in args.images:
        # One bad file should not stop the rest.
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            failed = True
            message = "file not found" if isinstance(error, FileNotFoundError) else "not a readable image"
            print(f"{path}: {message}", file=sys.stderr)
            results.append({"image": str(path), "error": message})
            continue
        try:
            report, telemetry = inspect_image(runner, path)
        except Exception as error:
            failed = True
            message = f"inspection failed: {type(error).__name__}: {error}"
            if runner.model is None and not args.allow_download:
                message += "\n  If the model is not downloaded yet, add --allow-download."
            print(f"{path}: {message}", file=sys.stderr)
            results.append({"image": str(path), "error": message})
            continue
        found |= bool(report.findings)
        incomplete |= bool(report.not_checked)
        results.append({
            "image": str(path),
            "report": report.model_dump(),
            "telemetry": telemetry.__dict__ if telemetry else None,
        })
        if not args.json:
            print(format_report(str(path), report), flush=True)

    if args.json:
        print(json.dumps(results, indent=2))
    if failed:
        return EXIT_ERROR
    if found:
        return EXIT_FINDINGS
    return EXIT_INCOMPLETE if incomplete else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
