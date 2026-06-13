from kvscope.config_parsing.model_config_schema import NormalizedModelConfig
from kvscope.memory_estimation.precision_bytes import bytes_for_precision

BYTES_PER_GIB = 1024**3


def standard_kv_cache_bytes(
    config: NormalizedModelConfig,
    batch_size: int,
    context_length: int,
    kv_precision: str,
) -> float:
    """
    Calculate KV-cache memory for MHA, MQA, and GQA architectures.

    Formula:
      2 * B * S * L * H_kv * D_head * bytes
    """

    if config.architecture not in {"MHA", "MQA", "GQA"}:
        raise ValueError(
            f"standard_kv_cache_bytes only supports MHA/MQA/GQA, got {config.architecture}"
        )

    if config.head_dim is None:
        raise ValueError("head_dim is required for standard KV-cache calculation")

    # Enforce clear extraction hierarchy
    kv_heads = config.num_key_value_heads
    if kv_heads is None:
        if config.architecture == "MQA":
            kv_heads = 1
        else:
            kv_heads = config.num_attention_heads

    precision_bytes = bytes_for_precision(kv_precision)

    # NOTE: For sub-8-bit precisions (int4), actual vLLM / Triton memory allocation 
    # may include metadata/scale-factor overheads not accounted for in pure token math.
    return (
        2
        * batch_size
        * context_length
        * config.num_hidden_layers
        * kv_heads
        * config.head_dim
        * precision_bytes
    )


def standard_kv_cache_gib(
    config: NormalizedModelConfig,
    batch_size: int,
    context_length: int,
    kv_precision: str,
) -> float:
    return standard_kv_cache_bytes(
        config=config,
        batch_size=batch_size,
        context_length=context_length,
        kv_precision=kv_precision,
    ) / BYTES_PER_GIB
