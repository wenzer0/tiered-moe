#!/usr/bin/env python3
"""Verify that a graded rules file covers all expected layers and experts."""

from __future__ import annotations

import argparse
import re
import sys


TENSOR_RE = re.compile(r"^blk\.(\d+)\.(?:ffn_gate|ffn_down|ffn_up)\.(\d+)=(.+)$")


def parse(path):
    covered = {}
    missing = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            m = TENSOR_RE.match(line)
            if not m:
                continue
            layer, eid, qtype = int(m.group(1)), int(m.group(2)), m.group(3)
            key = (layer, eid)
            covered.setdefault(layer, {}).setdefault(eid, []).append(qtype)
    return covered


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check coverage of a graded rules file.")
    parser.add_argument("rules", help="graded_rules.txt produced by auto_grade.py")
    parser.add_argument("--layers", type=int, default=41)
    parser.add_argument("--experts", type=int, default=256)
    args = parser.parse_args(argv)

    covered = parse(args.rules)
    ok = True
    for layer in range(args.layers):
        exps = covered.get(layer)
        if exps is None:
            print("MISSING layer blk.%d" % layer, file=sys.stderr)
            ok = False
            continue
        for eid in range(args.experts):
            if eid not in exps:
                print("MISSING blk.%d.exp%d" % (layer, eid), file=sys.stderr)
                ok = False
    if ok:
        print("OK: all %d x %d expected entries present" % (args.layers, args.experts))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
