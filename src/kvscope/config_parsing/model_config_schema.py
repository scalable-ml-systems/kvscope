from dataclasses import asdict, dataclass
from typing import Literal

Architecture = Literal["MHA", "MQA", "GQA", "MLA", "UNKNOWN"]


@dataclass
class NormalizedModelConfig:
    model_id: str | None
    model_type: str | None
    architecture: Architecture

    num_hidden_layers: int
    num_attention_heads: int

    hidden_size: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None

    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None

    max_position_embeddings: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)
