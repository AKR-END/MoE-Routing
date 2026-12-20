# Learning to Route in Mixture-of-Experts Summarization

When a token reaches a sparse layer, which expert should process it? This project compares a learned top-k router with a deterministic hash router and tracks how evenly experts share the work.

## Reported summarization scores

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | ---: | ---: | ---: |
| BART baseline | 0.4495 | 0.2155 | 0.3645 |
| Hash with load balancing | 0.4721 | 0.2247 | 0.3812 |
| Top-k with load balancing | 0.4847 | 0.2349 | 0.3995 |

Higher lexical overlap is only one signal of summary quality. Compare [human examples](docs/human_eval.pdf) with the [routing plots](docs/moe_viz.pdf) and [full metrics](report.md).

## Run the sparse model

```bash
uv sync
uv run python -m scripts.moe.train --help
uv run python -m scripts.moe.infer --help
```

Use [the router implementation](scripts/moe/moe.py) to inspect capacity limits and balancing losses. When changing `--router_type`, keep the training split, tokenizer and model dimensions fixed. Use different output directories for each run.

The [course brief](docs/Assignment_3.pdf) covers additional baselines. This checkout contains the MoE scripts. The fine-tuning commands in the historical report reference files outside this checkout.
