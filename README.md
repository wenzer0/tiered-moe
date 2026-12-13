# Tiered-MoE

Automatic expert-tier quantization for MoE GGUF models.

Most MoE quantizers treat every expert in a layer the same way. In practice the
usage is heavily skewed: a handful of experts carry most of the traffic while the
long tail barely fires. This project takes an imatrix dump, ranks experts by
activation volume, splits them into hot / warm / cold tiers, and writes a tensor
type table that `llama-quantize --tensor-type-file` reads directly.

## How it works

1. `tools/auto_grade.py` reads `expert_global_ranking.json` written by an
   imatrix run.
2. Each expert gets a relative activation weight. The busiest slice becomes hot,
   the middle warm, the remainder cold.
3. The script expands the tiers into per-layer, per-expert tensor rules and
   writes `graded_rules.txt`.
4. `llama-quantize` applies the table. Hot experts keep a K-quant, cold experts
   drop to a 1-bit quant.

Default split:

| tier | share of experts | quant |
| --- | --- | --- |
| hot | top 25% | Q3_K |
| warm | next 25% | IQ2_XXS |
| cold | bottom 50% | IQ1_M |

These are starting values, not a recommendation. The right cut depends on how
peaked the activation histogram is for your checkpoint.

### How skewed it actually is

Measured on Qwen4-35B-A3B-MoE with a real imatrix dump, 40 layers x 256 experts:

| metric | min | median | max |
| --- | --- | --- | --- |
| experts with nonzero activation (of 256) | 233 | 245 | 255 |
| activation carried by top 25% | 52.8% | 67.2% | 81.2% |
| activation carried by top 50% | 79.5% | 89.4% | 95.2% |
| normalized entropy | 0.804 | 0.887 | 0.944 |

Almost every expert fires, so tiering here is not about pruning dead weights — it
is about deciding how much precision the long tail deserves. The bottom half of
the experts absorbs 4.8% to 20.5% of the traffic, median 10.6%. That is the number
that makes a 1-bit cold tier defensible, and also the number to re-measure before
trusting the defaults on a different checkpoint.

## Status

The core logic works end-to-end on a real imatrix dump: 40 layers are graded from
per-layer activation counts and layer 40 inherits from the global ranking, giving
full coverage of all blocks. What remains is validation against actual quantized
models — volume, PPL, and token quality — before this can be called production-ready.

## Requirements

- Python 3.10+
- A llama.cpp build with `--tensor-type-file` support
- An imatrix dump for the target model

## Usage

```bash
python tools/auto_grade.py --ranking results/raw/expert_global_ranking.json \
    --counts-by-layer results/raw/expert_counts_by_layer.json -o tools/graded_rules.txt
llama-quantize --imatrix model.imatrix.gguf \
    --tensor-type-file tools/graded_rules.txt \
    --allow-requantize model.gguf out.gguf
```

Run without `--counts-by-layer` to use global ranking only. Use `--hot-frac` /
`--cold-frac` to tune tier boundaries.

A convenience wrapper (`tools/quant_graded.bat`) exists for Windows users who want
a single-file entry point. A coverage checker (`tools/check_graded.py`) verifies
that all expected layers and experts appear in the rules file before you start
the expensive quantization step.

## Related work

- `localai-org/apex-quant` grades by tensor role and layer, leaves llama.cpp
  untouched.
- `E-stick/Qwen3.6-35B-A3B-MoEGraded` does true per-expert grading, but ships as
  a model card patch pinned to a single llama.cpp commit.
- `Tylogi/MFQ` allocates per expert and per projection in its own format with
  custom kernels.
- `ik_llama.cpp` exposes tensor level quantization on the command line.

The gap this repo tries to fill is the tooling layer: ranking in, rules out, no
fork needed for the common case.

## License

MIT
