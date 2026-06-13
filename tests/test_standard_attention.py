from kvscope.config_parsing.model_config_schema import NormalizedModelConfig
from kvscope.memory_estimation.estimate_kv_cache import standard_kv_cache_bytes


def test_standard_kv_cache_bytes_hand_calculated():
    config = NormalizedModelConfig(
        model_id="tiny-test",
        model_type="test",
        architecture="GQA",
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        hidden_size=64,
        head_dim=8,
    )

    # Formula:
    # 2 * B * S * L * H_kv * D_head * bytes
    #
    # 2 * 1 * 10 * 2 * 4 * 8 * 2 = 2560 bytes

    result = standard_kv_cache_bytes(
        config=config,
        batch_size=1,
        context_length=10,
        kv_precision="bf16",
    )

    assert result == 2560
