(recirculation)=

# Recirculation

Training-free **Recirculation** (Mozer, Siddiqui, Sawyer, Sanyal, Liu;
[arXiv:2608.17981](https://arxiv.org/abs/2608.17981), 18 Aug 2026) is an
inference-time residual-stream mix for off-the-shelf decoder stacks
(Llama / Gemma / Qwen-style, including hybrid GDN+attention models that still
expose `decoder.layers`).

Feedback is strictly across time: token `t`'s source-layer **output** is mixed
into token `t+1`'s destination-layer **input**, then layer `d` runs on the mixed
residual:

```text
dest = alpha * (source * ||dest|| / ||source||) + (1 - alpha) * dest
```

`beta` may be set independently (default `1 - alpha`). This is **not** a
same-token deep-to-shallow patch inside one forward, **not** looped-transformer
depth recurrence, and **not** a second full decode forward. The first token of
each sequence is warmup (empty buffer, no mix). New or aborted requests clear
the per-sequence buffer.

The feature is **off by default**. Enabling it must not change numerics when it
is left off.

```{note}
This is a quality feature (perplexity / reasoning). Spark / GB10 vs H200 is
irrelevant here.
```

## Turning it on

`trtllm-serve` extra options (`--extra_llm_api_options` / `--config`):

```yaml
enable_recirculation: true
recirculation:
  source_layer: 11          # required when enabled unless you set both layers
  destination_layer: 4
  alpha: 0.15               # paper eval default
  beta: null                # null => 1 - alpha; paper uses beta=1 for some Gemma3 4B/12B runs
  rescale_source: true      # paper f(): rescale source to destination L2
```

The same names are `LLM(...)` / `TorchLlmArgs` fields:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import RecirculationConfig

llm = LLM(
    model="google/gemma-3-1b-it",
    enable_recirculation=True,
    recirculation=RecirculationConfig(
        source_layer=11,
        destination_layer=4,
        alpha=0.15,
    ),
)
```

Optional env override: `TRTLLM_ENABLE_RECIRCULATION=1` sets the enable flag.
`source_layer` and `destination_layer` are still required.

## Serial prefill cost

Recirculation creates a token-to-token dependence, so **prefill cannot stay
fully parallel**. When the feature is enabled, each sequence's context tokens
are processed one-by-one (chunk size 1). Decode is already sequential; the extra
per-token cost is a tiny mix plus a per-request residual store.

Expect higher time-to-first-token. KV prefix reuse is disabled because a reused
prefix would skip tokens whose source residuals are required.

## Layer indices

Indices are 0-based and match `decoder.layers[i]`. Validation requires
`0 <= destination_layer < source_layer < num_layers`.

Enabling without `source_layer` / `destination_layer` errors. The Gemma3 paper
pairs are **examples only** and are not applied silently to Qwen or other
models:

| Model     | `source_layer` | `destination_layer` | eval `alpha` |
|-----------|----------------|---------------------|--------------|
| Gemma3 1B | 11             | 4                   | 0.15         |
| Gemma3 4B | 18             | 9                   | 0.15         |
| Gemma3 12B| 35             | 16                  | 0.15         |

Other models need a layer sweep. The paper's Adaptive Recirculation MLP is
**not** implemented (training-free only).

## Current limitations

- Pipeline and context parallelism are rejected at enable time.
- Speculative decoding and `torch.compile` are rejected at enable time.
- Models with no residual decoder `layers` list fail clearly when the feature
  is enabled.
