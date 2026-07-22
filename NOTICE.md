# Notices

trailbrake depends on Apple's open-source MLX framework and uses the
standard MLX safetensor checkpoint conventions.

Architecture behavior and compatibility decisions were checked against the
MIT-licensed `ml-explore/mlx` and `ml-explore/mlx-lm` projects. trailbrake
Engine does not import `mlx-lm` at runtime. See the upstream repositories for
their copyright notices and licenses:

- https://github.com/ml-explore/mlx
- https://github.com/ml-explore/mlx-lm

`src/mlx_engine/attention_backends.py`'s `int8_composition` backend
(`QuantizedKVCache`, `quantized_scaled_dot_product_attention`) adapts the
int8-KV attention pattern from `mlx-lm`'s `mlx_lm/models/cache.py` (class
`QuantizedKVCache`) and `mlx_lm/models/base.py` (function
`quantized_scaled_dot_product_attention`), Copyright (c) Apple Inc.,
MIT-licensed, re-implemented against trailbrake's own model/cache rather than
imported as a dependency.


The full MIT license text for the adapted MLX / MLX-LM portions is in `THIRD_PARTY_LICENSES`.
