"""Score the inspector on screens with known layout defects. See ../SKILL.md."""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download a model by surprise
sys.path.insert(0, str(ROOT / "src"))


def matches(finding, expected: dict) -> bool:
    return finding.category == expected["category"] and expected["element"] in finding.element


def main() -> None:
    from vlm_inspect.inspector import inspect_image
    from vlm_inspect.runner import LocalVLMRunner

    folder = ROOT / "benchmarks/layout"
    cases = json.loads((folder / "cases.json").read_text())
    runner = LocalVLMRunner()
    caught, total = Counter(), Counter()
    extra = clean = clean_passed = incomplete = 0

    for name, expected in cases.items():
        start = time.perf_counter()
        report, _ = inspect_image(runner, folder / name)
        seconds = time.perf_counter() - start
        found = [e for e in expected if any(matches(f, e) for f in report.findings)]
        unexpected = [f for f in report.findings if not any(matches(f, e) for e in expected)]
        kind = name.split("_", 1)[1].removesuffix(".png")
        total[kind] += len(expected)
        caught[kind] += len(found)
        extra += len(unexpected)
        incomplete += bool(report.not_checked)
        if not expected:
            clean += 1
            clean_passed += not report.findings and not report.not_checked
        print(f"{name:28} {report.status:12} caught {len(found)}/{len(expected)} "
              f"extra {len(unexpected)}  {seconds:.1f}s", flush=True)
        for check, reason in report.not_checked.items():
            print(f"    {check} not checked: {reason}")
        for e in expected:
            if e not in found:
                print(f"    missed {e['category']}: {e['element']}")
        for f in unexpected:
            print(f"    extra {f.category}: {f.element} ({f.description})")

    print()
    for kind in total:
        if total[kind]:
            print(f"{kind}: {caught[kind]}/{total[kind]}")
    print(f"clean screens fully checked, no false alarms: {clean_passed}/{clean}")
    print(f"extra findings: {extra}, screens not fully checked: {incomplete}")


if __name__ == "__main__":
    main()
