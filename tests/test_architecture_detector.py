from kvscope.architecture_detection.detect_attention import detect_architecture


def test_detect_mha_when_kv_heads_missing():
    config = {
        "num_attention_heads": 32,
    }

    assert detect_architecture(config) == "MHA"


def test_detect_mha_when_kv_heads_equal_attention_heads():
    config = {
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
    }

    assert detect_architecture(config) == "MHA"


def test_detect_mqa():
    config = {
        "num_attention_heads": 32,
        "num_key_value_heads": 1,
    }

    assert detect_architecture(config) == "MQA"


def test_detect_gqa():
    config = {
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    }

    assert detect_architecture(config) == "GQA"


def test_detect_mla_from_deepseek_model_type():
    config = {
        "model_type": "deepseek_v3",
        "num_attention_heads": 128,
    }

    assert detect_architecture(config) == "MLA"


def test_detect_mla_from_fields():
    config = {
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    }

    assert detect_architecture(config) == "MLA"


def test_detect_unknown_without_attention_heads():
    config = {}

    assert detect_architecture(config) == "UNKNOWN"
