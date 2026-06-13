import pytest

from kvscope.memory_estimation.precision_bytes import bytes_for_precision


def test_bf16_is_two_bytes():
    assert bytes_for_precision("bf16") == 2.0


def test_fp8_is_one_byte():
    assert bytes_for_precision("fp8") == 1.0


def test_int4_is_half_byte():
    assert bytes_for_precision("int4") == 0.5


def test_unsupported_precision_raises():
    with pytest.raises(ValueError):
        bytes_for_precision("fp6")
