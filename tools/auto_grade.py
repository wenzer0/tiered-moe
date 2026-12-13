#!/usr/bin/env python3
"""Turn an imatrix expert ranking into a per-expert tensor type table.

Input is the JSON written by the imatrix tooling: one row per expert with a
relative activation weight. Output is the flat rule file consumed by
llama-quantize --tensor-type-file.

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

EXPERT_TENSORS = (
    "ffn_gate_exps",
    "ffn_down_exps",
    "ffn_up_exps",
)


def load_ranking(path):
    """Return {expert_id: relative weight} from a ranking dump."""
    with open(path, "r", encoding="utf-8") as f:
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


def classify(weights, hot_frac, cold_frac):
    """Assign every expert a tier. Higher weight means busier expert."""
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


def per_layer_tiers(tiers, layers):
    """Spread the global tier map over layers.

    The ranking is global; tensor names are not. The real implementation needs
    the per-layer expert counts from the imatrix run and, for each layer, the
    local experts that land in each tier. Until that is wired up the global map
    is applied to every layer as is.
    """
    return {layer: dict(tiers) for layer in range(layers)}


def emit_rules(per_layer, tensors=EXPERT_TENSORS):
    """Render the rule file.

    The exact matcher syntax llama-quantize expects still needs confirming; this
    assumes one line per tensor with a literal name on the left of '='.
    """
    lines = []
    for layer in sorted(per_layer):
        row = per_layer[layer]
        for eid in sorted(row):
            qtype = TIER_TYPES[row[eid]]
            for tensor in tensors:
                lines.append("blk.%d.%s.%d=%s" % (layer, tensor, eid, qtype))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a per-expert tensor type table from an imatrix ranking."
    )
    parser.add_argument("--ranking", required=True, help="expert_global_ranking.json")
    parser.add_argument("-o", "--output", default="graded_rules.txt")
    parser.add_argument("--layers", type=int, default=41, help="transformer block count")
    parser.add_argument("--hot-frac", type=float, default=0.25)
    parser.add_argument("--cold-frac", type=float, default=0.50)
    args = parser.parse_args(argv)

    weights = load_ranking(args.ranking)
    tiers = classify(weights, args.hot_frac, args.cold_frac)

    counts = {name: 0 for name in TIER_TYPES}
    for tier in tiers.values():
        counts[tier] += 1
    summary = ", ".join("%s=%d" % (k, v) for k, v in counts.items())
    print("%d experts: %s" % (len(weights), summary), file=sys.stderr)

    lines = emit_rules(per_layer_tiers(tiers, args.layers))
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %d rules to %s" % (len(lines), args.output), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
