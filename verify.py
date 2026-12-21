"""Check the tracked bytes and the published synthetic rerun using Python and Git."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "SHA256SUMS.txt"
EXPECTED = {
    "cpu_fp32_b1_ref": (1.0, "REFERENCE"),
    "cpu_fp32_b6": (1.0, "PASS"),
    "cpu_quant_b1": (0.9877, "FAIL"),
    "cpu_quant_b6": (0.9866, "FAIL"),
    "npu_fp32_b1": (1.0, "PASS"),
    "npu_fp32_b2": (0.3205, "FAIL"),
    "npu_fp32_b6": (0.3475, "FAIL"),
    "npu_quant_b1": (0.2385, "FAIL"),
    "npu_quant_b6": (0.2446, "FAIL"),
}


def manifest():
    # Use the Git index for membership. Never follow path names supplied by a manifest.
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    lines = []
    for name in sorted(names.rstrip("\0").split("\0")):
        if name == MANIFEST.name:
            continue
        path = ROOT / name
        if (not name or any(c in name for c in "\r\n\\") or path.is_symlink()
                or path.resolve() != path or not path.is_file()):
            raise ValueError(f"missing or unsupported tracked file {name!r}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    return "".join(lines).encode("utf-8")


def check_rerun(run):
    cells = run["cells"]
    if (run["gate"] != 0.99 or run["token_lengths"] != [46, 62, 55, 58, 54, 55]
            or len(cells) != len(EXPECTED) or {c["tag"] for c in cells} != set(EXPECTED)):
        raise ValueError("wrong gate, inputs or cells in synthetic rerun")
    for cell in cells:
        name = cell["tag"]
        scores = cell["cos_vs_ref"]
        if len(scores) != 6 or not all(type(s) in (float, int) and -1 <= s <= 1 for s in scores):
            raise ValueError(f"invalid scores in {name}")
        low = min(scores)
        verdict = "PASS" if low >= run["gate"] else "FAIL"
        if name == "cpu_fp32_b1_ref":
            verdict = "REFERENCE"
        # Stored scores and means were rounded separately in the original measurement.
        if (EXPECTED[name] != (low, verdict) or cell["cos_min"] != low
                or cell["verdict"] != verdict
                or not math.isclose(cell["cos_mean"], sum(scores)/6, abs_tol=0.0001)):
            raise ValueError(f"inconsistent values in {name}")
    return len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate after reviewing tracked changes")
    args = parser.parse_args()
    if MANIFEST.is_symlink():
        raise ValueError("checksum file must be a regular file")
    expected = manifest()
    if not args.write and MANIFEST.read_bytes() != expected:
        raise ValueError("checksum or file list mismatch. Review git status and git diff")
    receipt = ROOT / "results" / "rerun-2026-11-27.json"
    count = check_rerun(json.loads(receipt.read_text(encoding="utf-8"))["raw_probe_output"])
    if args.write:
        MANIFEST.write_bytes(expected)
    action = "Recorded" if args.write else "Verified"
    print(f"{action} {len(expected.splitlines())} file hashes. Checked {count} saved cells.")
    print("No inference performed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Verification failed. {error}")
