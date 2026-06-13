import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from kvscope.config_parsing.load_model_config import load_model_config
from kvscope.config_parsing.normalize_model_config import normalize_model_config
from kvscope.memory_estimation.estimate_kv_cache import (
    estimate_standard_attention_kv_cache_gib,
)

app = typer.Typer(
    name="kvscope",
    help="Static KV-cache and VRAM sizing for LLM inference deployments.",
)

console = Console()


@app.command()
def inspect(
    config: Path = typer.Option(..., "--config", help="Path to local Hugging Face config.json"),
):
    """
    Inspect and normalize a model config.
    """
    raw_config = load_config(config)
    normalized = normalize_config(raw_config, model_id=str(config))

    console.print_json(json.dumps(normalized.to_dict(), indent=2))


@app.command()
def profile(
    config: Path = typer.Option(..., "--config", help="Path to local config.json"),
    batch: int = typer.Option(..., "--batch", help="Batch size / active sequences"),
    context: int = typer.Option(..., "--context", help="Context length in tokens"),
    kv_precision: str = typer.Option("bf16", "--kv-precision", help="KV-cache precision"),
):
    """
    Profile a single workload point.
    """
    raw_config = load_config(config)
    normalized = normalize_config(raw_config, model_id=str(config))

    if normalized.architecture not in {"MHA", "MQA", "GQA"}:
        raise typer.BadParameter(
            f"profile currently supports MHA/MQA/GQA only. Got: {normalized.architecture}"
        )

    from kvscope.memory.standard_attention import standard_kv_cache_gib

    kv_gib = standard_kv_cache_gib(
        config=normalized,
        batch_size=batch,
        context_length=context,
        kv_precision=kv_precision,
    )

    result = {
        "model": normalized.to_dict(),
        "workload": {
            "batch_size": batch,
            "context_length": context,
            "kv_precision": kv_precision,
        },
        "allocations_gb": {
            "kv_cache": round(kv_gib, 4),
        },
    }

    console.print_json(json.dumps(result, indent=2))

@app.command()
def matrix():
    """
    Generate memory matrix across batch/context/precision combinations.
    """
    console.print("matrix command not implemented yet")


@app.command()
def gate():
    """
    CI/CD memory fit gate.
    """
    console.print("gate command not implemented yet")
