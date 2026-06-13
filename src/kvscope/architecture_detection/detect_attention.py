from typing import Any

from kvscope.config_parsing.model_config_schema import Architecture


def detect_architecture(config: dict[str, Any]) -> Architecture:
    """
    Detect supported attention architecture from a Hugging Face-style config.
    """

    model_type = str(config.get("model_type", "")).lower()

    has_mla_fields = all(
        key in config
        for key in ["kv_lora_rank", "qk_rope_head_dim"]
    )

    if "deepseek" in model_type or has_mla_fields:
        return "MLA"

    num_attention_heads = config.get("num_attention_heads")
    num_key_value_heads = config.get("num_key_value_heads")

    if num_attention_heads is None:
        return "UNKNOWN"

    if num_key_value_heads is None:
        return "MHA"

    if num_key_value_heads == num_attention_heads:
        return "MHA"

    if num_key_value_heads == 1:
        return "MQA"

    if 1 < num_key_value_heads < num_attention_heads:
        return "GQA"

    return "UNKNOWN"
