"""SINQ int3 vs shipping MLX int4 quality validity harness.

Built to make the overnight cross-framework signal (huawei-csl/Qwen3-32B-3bit-SINQ
measuring LOWER perplexity than mlx-community/Qwen3-32B-4bit on a single 512-token
sample) trustworthy rather than merely suggestive -- per the external reviewer's cheapest-credible-
check protocol (2026-07-19 ruling: "a promising QUANTIZER signal, not evidence int3
beats int4").

Three stages, see each module's own docstring for the methodology it implements:

- ``corpus.py`` -- pins a 20-50K-token MIXED-DOMAIN (code/prose/technical/Q&A)
  corpus, tokenized once via the Qwen3 family's shared tokenizer.json, so both
  frameworks score byte-identical token ids (never re-tokenizing per framework).
- ``mlx_forward.py`` / ``torch_forward.py`` -- per-framework teacher-forced
  forward-pass runners (solo NLL dump, or paired quantized-vs-own-fp16 NLL/KL).
- ``run_fp16_control.py`` -- THE VALIDITY GATE: do MLX-fp16 and PyTorch-fp16 agree
  on identical token ids? If not, any cross-framework int3-vs-int4 comparison is
  measurement artifact, not a quantizer finding.
- ``bootstrap_raw.py`` / ``run_heavy_sweep.py`` -- the held, GPU-gated paired
  document-bootstrap ΔNLL sweep (ΔNLL = quantized - own-framework-fp16, for both
  arms), run only once the concurrent #3026 GPU-timing benchmark is confirmed
  clear (see run_heavy_sweep.py's poll gate).

Known landmine for anyone extending this: SINQ's own ``Quantizer.dequantize``
(sinq/quantizer.py) silently defaults ``compute_dtype`` to ``torch.float16`` when
a checkpoint's meta dict does not carry one, independent of the dtype the caller
actually loaded the model with. Loading via ``AutoSINQHFModel.from_quantized_safetensors``
with ``compute_dtype=torch.float16`` on this Mac hits a dtype mismatch against
bfloat16-stored scale/zero tensors; ``compute_dtype=torch.bfloat16`` (CPU or MPS)
is the working configuration and is what every script in this package uses.
"""

from __future__ import annotations
