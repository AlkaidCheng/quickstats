#!/usr/bin/env python3
"""Compare two JSON files for the fit regression, numerically.

Replaces an exact text ``diff`` of the reference and produced JSON. Numbers are
compared within a relative/absolute tolerance so insignificant floating-point
differences -- across ROOT and numpy versions, build toolchains and CPU
architectures -- do not fail the pipeline, while genuine regressions (which move
results far more than numerical noise) still do. Non-numeric values and the JSON
structure (keys, list lengths) must match exactly.

Usage:
    compare_json.py REFERENCE OUTPUT [--rtol R] [--atol A] [--ignore KEY ...]

Exit status is 0 when the files match within tolerance, 1 otherwise (with every
mismatch printed), 2 on a usage/IO error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys


def _is_number(value):
    # bool is a subclass of int; compare booleans exactly, not numerically.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare(ref, out, rtol, atol, ignore, path="$"):
    """Return a list of human-readable mismatch messages (empty if they match)."""
    errors = []

    if isinstance(ref, dict) and isinstance(out, dict):
        ref_keys = {k for k in ref if k not in ignore}
        out_keys = {k for k in out if k not in ignore}
        for missing in sorted(ref_keys - out_keys):
            errors.append(f"{path}.{missing}: missing from output")
        for extra in sorted(out_keys - ref_keys):
            errors.append(f"{path}.{extra}: unexpected key in output")
        for key in sorted(ref_keys & out_keys):
            errors += compare(ref[key], out[key], rtol, atol, ignore, f"{path}.{key}")
        return errors

    if isinstance(ref, list) and isinstance(out, list):
        if len(ref) != len(out):
            return [f"{path}: list length {len(ref)} != {len(out)}"]
        for i, (r, o) in enumerate(zip(ref, out)):
            errors += compare(r, o, rtol, atol, ignore, f"{path}[{i}]")
        return errors

    if _is_number(ref) and _is_number(out):
        # Treat NaN == NaN as equal so a reference NaN does not spuriously fail.
        if math.isnan(ref) and math.isnan(out):
            return []
        if not math.isclose(ref, out, rel_tol=rtol, abs_tol=atol):
            errors.append(f"{path}: {ref!r} != {out!r} (rtol={rtol}, atol={atol})")
        return errors

    # Non-numeric (strings, bools, null) and type mismatches: require equality.
    if ref != out or type(ref) is not type(out):
        errors.append(f"{path}: {ref!r} != {out!r}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("output")
    parser.add_argument("--rtol", type=float, default=1e-6, help="relative tolerance (default 1e-6)")
    parser.add_argument("--atol", type=float, default=1e-8, help="absolute tolerance (default 1e-8)")
    parser.add_argument("--ignore", nargs="*", default=[],
                        help="keys to ignore anywhere in the tree (e.g. total_time)")
    args = parser.parse_args(argv)

    try:
        with open(args.reference) as f:
            ref = json.load(f)
        with open(args.output) as f:
            out = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error reading inputs: {exc}", file=sys.stderr)
        return 2

    errors = compare(ref, out, args.rtol, args.atol, set(args.ignore))
    if errors:
        print(f"MISMATCH: {args.reference} vs {args.output} ({len(errors)} difference(s))")
        for msg in errors:
            print(f"  {msg}")
        return 1
    print(f"OK: {args.output} matches {args.reference} within rtol={args.rtol}, atol={args.atol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
