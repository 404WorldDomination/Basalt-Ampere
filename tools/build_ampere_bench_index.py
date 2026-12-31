#!/usr/bin/env python3
"""Validate an Ampere community benchmark directory and bundle runs into one JSON index (stdlib only).

    build_ampere_bench_index.py [--dir DIR] [--out FILE] [--dry-run] [--check]
    build_ampere_bench_index.py --reference-blackwell UPSTREAM_DIR --ampere-dir DIR --out FILE

Validates DIR with tools/check_benchmarks.py first; exits 1 on any schema, formatting, or duplicate-setup error.
Each entry in the output's "runs" list contains "id", "path", and all fields from its validated run file, sorted
deterministically by (model, id).

In --reference-blackwell mode, extracts a deduplicated set of recent single-GPU Blackwell (sm_120) reference runs
from UPSTREAM_DIR (docs/community) for models present in AMPERE_DIR, keeping the newest/fastest run per
(model, quant, gpu) for optional side-by-side generation comparison on the benchmark page.
"""
import argparse
import json
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import check_benchmarks  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_DIR = "docs/ampere-community"
DEFAULT_OUT = "docs/ampere-community/index.json"
MIN_BLACKWELL_VERSION = (0, 11, 0)
BLACKWELL_GPU_RE = re.compile(r"\b(?:RTX\s+50\d{2}|RTX\s+PRO\s+\d+\s+Blackwell|GB10)\b", re.IGNORECASE)


def _format_entry(rel, row):
    run_id = os.path.splitext(os.path.basename(rel))[0]
    ordered_row = check_benchmarks.ordered(row, check_benchmarks.ROW_ORDER)
    if isinstance(ordered_row.get("gpus"), list):
        ordered_row["gpus"] = [
            check_benchmarks.ordered(g, check_benchmarks.GPU_ORDER)
            for g in ordered_row["gpus"]
        ]
    entry = {"id": run_id, "path": rel}
    entry.update(ordered_row)
    return entry


def _version_tuple(version_str):
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)", str(version_str or "").strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)


def build_index(root):
    """Validate root and return (problems, index_dict)."""
    problems, rows = check_benchmarks.check_dir(root, fix=False)
    if problems:
        return problems, None

    preset_path = os.path.join(root, check_benchmarks.PRESET_FILE)
    preset_data = check_benchmarks.loads_strict(check_benchmarks.read_text(preset_path))

    entries = [_format_entry(rel, row) for rel, row in rows]
    entries.sort(key=lambda e: (e.get("model", ""), e["id"]))
    index = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset_data["preset"],
        "runs": entries,
    }
    return [], index


def build_blackwell_reference_index(upstream_root, ampere_root, min_version=MIN_BLACKWELL_VERSION):
    """Extract deduplicated single-GPU Blackwell reference runs for models present in ampere_root."""
    amp_problems, amp_rows = check_benchmarks.check_dir(ampere_root, fix=False)
    if amp_problems:
        return amp_problems, None
    ampere_models = {row.get("model", "") for _, row in amp_rows if row.get("model")}

    runs_dir = os.path.join(upstream_root, "runs")
    preset_path = os.path.join(upstream_root, check_benchmarks.PRESET_FILE)
    preset_str = "basalt-bench --community"
    if os.path.exists(preset_path):
        preset_data = check_benchmarks.loads_strict(check_benchmarks.read_text(preset_path))
        preset_str = preset_data.get("preset", preset_str)

    best = {}
    if os.path.isdir(runs_dir):
        for dirpath, _, filenames in sorted(os.walk(runs_dir)):
            for fn in sorted(filenames):
                if not fn.endswith(".json"):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, upstream_root).replace(os.sep, "/")
                try:
                    row = check_benchmarks.loads_strict(check_benchmarks.read_text(full))
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                model = row.get("model", "")
                if ampere_models and model not in ampere_models:
                    continue
                ver = _version_tuple(row.get("engine_version"))
                if ver < min_version:
                    continue
                gpus = row.get("gpus")
                if not isinstance(gpus, list) or len(gpus) != 1:
                    continue
                gpu_name = str(gpus[0].get("name", ""))
                if not BLACKWELL_GPU_RE.search(gpu_name):
                    continue
                key = (model, row.get("quant", ""), gpu_name)
                score = (
                    ver,
                    float(row.get("decode_conv_tps") or row.get("decode_tps") or 0.0),
                    float(row.get("prefill_16k_tps") or 0.0),
                    str(row.get("date") or ""),
                    rel,
                )
                prev = best.get(key)
                if prev is None or score > prev[0]:
                    best[key] = (score, _format_entry(rel, row))

    entries = [item[1] for item in best.values()]
    entries.sort(key=lambda e: (e.get("model", ""), e["id"]))
    index = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset_str,
        "runs": entries,
    }
    return [], index


def render_index(index):
    return json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate community runs and bundle them into one JSON index."
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help=f"community directory (default: {DEFAULT_DIR})")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON file (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--reference-blackwell",
        metavar="UPSTREAM_DIR",
        help="build a deduplicated Blackwell reference index from UPSTREAM_DIR matching models in --ampere-dir",
    )
    parser.add_argument(
        "--ampere-dir",
        default=DEFAULT_DIR,
        help=f"Ampere directory whose models filter --reference-blackwell (default: {DEFAULT_DIR})",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate and build in memory without writing")
    parser.add_argument("--check", action="store_true", help="exit 1 if --out does not match the freshly built index")
    args = parser.parse_args(argv)

    if args.dry_run and args.check:
        print("error: --dry-run and --check cannot be combined", file=sys.stderr)
        return 2

    if args.reference_blackwell:
        problems, index = build_blackwell_reference_index(args.reference_blackwell, args.ampere_dir)
        label = args.reference_blackwell
    else:
        problems, index = build_index(args.dir)
        label = args.dir

    if problems:
        for p in problems:
            print(f"{label}/{p}")
        return 1

    text = render_index(index)
    if args.dry_run:
        print(f"{label}: index ok ({len(index['runs'])} runs)")
        return 0

    if args.check:
        try:
            existing = check_benchmarks.read_text(args.out)
        except OSError as e:
            print(f"{args.out}: {e}")
            return 1
        if existing != text:
            print(
                f"{args.out}: out of date; run: python3 tools/build_ampere_bench_index.py --dir {args.dir} --out {args.out}"
            )
            return 1
        print(f"{args.out}: up to date ({len(index['runs'])} runs)")
        return 0

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    check_benchmarks.write_text(args.out, text)
    print(f"wrote {args.out} ({len(index['runs'])} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
