from typing import Any

from kvscope.architecture_detection.detect_attention import (
    detect_attention,
)
from kvscope.config_parsing.model_config_schema import NormalizedModelConfig


def normalize_config(
    raw_config: dict[str, Any],
    model_id: str | None = None,
) -> NormalizedModelConfig:
    architecture = detect_architecture(raw_config)

    num_hidden_layers = _required_int(raw_config, "num_hidden_layers")
    num_attention_heads = _required_int(raw_config, "num_attention_heads")

    hidden_size = _optional_int(raw_config, "hidden_size")
    head_dim = _optional_int(raw_config, "head_dim")

    if head_dim is None and hidden_size is not None:
        head_dim = hidden_size // num_attention_heads

    return NormalizedModelConfig(
        model_id=model_id,
        model_type=raw_config.get("model_type"),
        architecture=architecture,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        hidden_size=hidden_size,
        num_key_value_heads=_optional_int(raw_config, "num_key_value_heads"),
        head_dim=head_dim,
        kv_lora_rank=_optional_int(raw_config, "kv_lora_rank"),
        qk_rope_head_dim=_optional_int(raw_config, "qk_rope_head_dim"),
        v_head_dim=_optional_int(raw_config, "v_head_dim"),
        max_position_embeddings=_optional_int(raw_config, "max_position_embeddings"),
    )


def _required_int(config: dict[str, Any], key: str) -> int:
    value = config.get(key)

    if value is None:
        raise ValueError(f"Missing required config field: {key}")

    if not isinstance(value, int):
        raise ValueError(f"Config field must be int: {key}")

    return value


def _optional_int(config: dict[str, Any], key: str) -> int | None:
    value = config.get(key)

    if value is None:
        return None

    if not isinstance(value, int):
        raise ValueError(f"Config field must be int if present: {key}")

    return value
