PRECISION_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "nvfp4": 0.5,
}


def bytes_for_precision(precision: str) -> float:
    try:
        return PRECISION_BYTES[precision]
    except KeyError as exc:
        supported = ", ".join(sorted(PRECISION_BYTES.keys()))
        raise ValueError(
            f"Unsupported precision: {precision}. Supported: {supported}"
        ) from exc
