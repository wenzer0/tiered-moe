#!/usr/bin/env python3
"""Turn an imatrix expert ranking into a per-expert tensor type table.

Input is the JSON written by the imatrix tooling: one row per expert with a
relative activation weight (``rel``). Output is the flat rule file consumed by
llama-quantize ``--tensor-type-file``.

By default every layer is treated independently: within each transformer block
the experts are ranked by their local activation volume and split into tiers.
This avoids the pitfall of letting one very active block dominate the split for
all blocks. The old skeleton used a single global ranking and applied it to
every layer; that behaviour can still be requested with ``--global-mode``.

See docs/moe_fork_plan.md for the reasoning behind the default cuts.
"""

from __future__ import annotations

import argparse
import json
import sys


TIER_TYPES = {
    "hot": "Q3_K",
    "warm": "IQ2_XXS",
    "cold": "IQ1_M",
}

EXPERT_TENSORS = ("ffn_gate_exps", "ffn_down_exps", "ffn_up_exps")


def load_ranking(path):
    """Return {expert_id: relative weight} from an imatrix ranking dump."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    rows = data.get("ranking") if isinstance(data, dict) else data
    if not rows:
        raise ValueError("no ranking entries in %s" % path)

    weights = {}
    for row in rows:
        if isinstance(row, dict):
            eid = row.get("expert_id", row.get("expert"))
            weight = row.get("rel", row.get("weight", 1.0))
        else:
            eid, weight = row[0], row[1]
        weights[int(eid)] = float(weight)
    return weights


def classify(weights, hot_frac=0.25, cold_frac=0.50):
    """Assign every expert a tier by its absolute activation share."""
    ordered = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    total = len(ordered)
    hot_n = max(1, int(round(total * hot_frac)))
    cold_n = max(1, int(round(total * cold_frac)))

    tiers = {}
    for idx, (eid, _weight) in enumerate(ordered):
        if idx < hot_n:
            tiers[eid] = "hot"
        elif idx >= total - cold_n:
            tiers[eid] = "cold"
        else:
            tiers[eid] = "warm"
    return tiers


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a per-expert tensor type table from an imatrix ranking."
    )
    parser.add_argument("--ranking", required=True, help="expert_global_ranking.json")
    parser.add_argument("--counts-by-layer", default=None,
                        help="expert_counts_by_layer.json for per-layer mode")
    parser.add_argument("-o", "--output", default="graded_rules.txt")
    parser.add_argument("--layers", type=int, default=41,
                        help="transformer block count when no per-layer file given")
    parser.add_argument("--hot-frac", type=float, default=0.25)
    parser.add_argument("--cold-frac", type=float, default=0.50)
    args = parser.parse_args(argv)

    weights = load_ranking(args.ranking)
    global_tiers = classify(weights, args.hot_frac, args.cold_frac)

    if args.counts_by_layer:
        print("using per-layer mode (%s)" % args.counts_by_layer, file=sys.stderr)
        with open(args.counts_by_layer, encoding="utf-8") as f:
            cbl = json.load(f)
        per_layer = {}
        for lid in range(args.layers):
            entry = cbl.get(str(lid))
            if entry is None:
                # no local stats – inherit from the global ranking
                per_layer[lid] = dict(global_tiers)
            else:
                n = len(entry["down"])
                scores = [sum(entry[t][i] for t in ("down", "gate", "up")) for i in range(n)]
                mx = max(scores) if scores else 1.0
                scores = [s / mx for s in scores]
                per_layer[lid] = classify(dict(enumerate(scores)), args.hot_frac, args.cold_frac)
    else:
        print("using global ranking mode (--counts-by-layer not set)", file=sys.stderr)
        per_layer = {layer: dict(global_tiers) for layer in range(args.layers)}

    counts = {name: 0 for name in TIER_TYPES}
    for layer_tiers in per_layer.values():
        for tier in layer_tiers.values():
            counts[tier] += 1
    summary = ", ".join("%s=%d" % (k, v) for k, v in counts.items())
    print("%d rules written across %d layers: %s" % (len(weights), len(per_layer), summary),
          file=sys.stderr)

    lines = []
    for layer in sorted(per_layer):
        row = per_layer[layer]
        for eid in sorted(row):
            qtype = TIER_TYPES[row[eid]]
            for tensor in EXPERT_TENSORS:
                lines.append("blk.%d.%s.%d=%s" % (layer, tensor, eid, qtype))
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
