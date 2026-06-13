KVScope — Developer CLI Tool Scope & Technical Specification
1. Project Definition

Project name: KVScope
Repo name: kvscope or kvscope-cli
Project type: Open-source developer CLI
Primary domain: LLM inference memory sizing
Primary user: AI infrastructure engineers, ML platform engineers, inference engineers, GPU SREs
Core function: Estimate LLM serving memory requirements before launching a GPU runtime.

2. One-Sentence Product Scope

KVScope is a deterministic CLI tool that estimates static model weight memory, KV-cache memory, speculative decoding overhead, and VRAM fit/fail status from a model config, workload envelope, and precision assumptions.

3. MVP Goal

The MVP must answer:

“Given this model architecture, batch size, context length, KV precision, weight precision, and target GPU memory budget, will this inference workload fit?”

The MVP does not predict latency, throughput, QPS, TTFT, TPOT, GPU utilization, or runtime scheduler behavior.

4. In-Scope Features
4.1 CLI Interface

KVScope must expose four commands:

kvscope inspect
kvscope profile
kvscope matrix
kvscope gate
Command 1: inspect

Purpose: Load a model config and show normalized architecture fields.

kvscope inspect --config ./config.json
kvscope inspect --model meta-llama/Llama-3.1-8B-Instruct

Output:

{
  "model_id": "meta-llama/Llama-3.1-8B-Instruct",
  "model_type": "llama",
  "architecture_detected": "GQA",
  "num_hidden_layers": 32,
  "hidden_size": 4096,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128
}
Command 2: profile

Purpose: Calculate memory for one workload point.

kvscope profile \
  --config ./config.json \
  --batch 8 \
  --context 32768 \
  --kv-precision bf16 \
  --weight-precision bf16 \
  --active-params-b 8 \
  --target-vram-gb 24

Output:

{
  "model": {
    "architecture_detected": "GQA",
    "model_type": "llama"
  },
  "workload": {
    "batch_size": 8,
    "context_length": 32768,
    "kv_precision": "bf16",
    "weight_precision": "bf16"
  },
  "allocations_gb": {
    "static_weights": 14.9,
    "kv_cache": 16.0,
    "speculative_overhead": 0.0,
    "runtime_reserve": 4.0,
    "total_estimated": 34.9
  },
  "fit": {
    "target_vram_gb": 24,
    "status": "unsafe",
    "recommended_min_vram_gb": 48
  },
  "warnings": []
}
Command 3: matrix

Purpose: Generate a memory table across batch size, context length, and precision.

kvscope matrix --manifest workloads/llama-8b.json --format table
kvscope matrix --manifest workloads/llama-8b.json --format json
kvscope matrix --manifest workloads/llama-8b.json --format csv

Input manifest:

{
  "model": {
    "config_path": "./configs/llama-8b-config.json",
    "active_params_b": 8
  },
  "workload_matrix": {
    "batch_sizes": [1, 4, 8, 16],
    "context_lengths": [4096, 8192, 16384, 32768],
    "kv_precisions": ["bf16", "fp8"],
    "weight_precision": "bf16"
  },
  "runtime": {
    "runtime_reserve_gb": 4,
    "target_vram_gb": 80
  }
}
Command 4: gate

Purpose: CI/CD fit/fail guardrail.

kvscope gate --manifest workloads/prod-inference.json --target-vram-gb 80

Exit code contract:

0 = safe
1 = unsafe
2 = invalid input
3 = unsupported architecture

Failure output:

KVScope Gate Failed

Estimated VRAM: 91.4 GB
Target VRAM: 80 GB
Status: unsafe

Reason:
Estimated serving memory exceeds the configured device budget.

Suggested actions:
- reduce context length
- reduce batch size
- use FP8 KV cache if runtime supports it
- move to a larger GPU memory class
5. Explicitly Out of Scope

KVScope MVP must not include:

CUDA execution
PyTorch dependency
Transformers dependency
vLLM dependency
Triton kernels
Runtime benchmarking
Latency prediction
Throughput prediction
TTFT / TPOT modeling
GPU utilization modeling
Tensor parallel communication modeling
Pipeline parallelism modeling
NCCL / RCCL modeling
Allocator fragmentation simulation
CUDA graph memory modeling
Prefix cache hit-rate modeling
vLLM block manager emulation
Kubernetes scheduler simulation
SaaS dashboard
Web UI

MVP boundary:

Static memory sizing only.

6. Supported Architectures

KVScope MVP supports four attention families.

6.1 MHA — Multi-Head Attention

Detection:

num_key_value_heads is missing
OR num_key_value_heads == num_attention_heads
6.2 MQA — Multi-Query Attention

Detection:

num_key_value_heads == 1
6.3 GQA — Grouped-Query Attention

Detection:

1 < num_key_value_heads < num_attention_heads
6.4 MLA — Multi-Head Latent Attention

Detection:

model_type contains "deepseek"
OR config contains:
  kv_lora_rank
  qk_rope_head_dim
  v_head_dim

Unsupported architecture behavior:

{
  "error": "unsupported_architecture",
  "message": "Could not detect MHA, MQA, GQA, or MLA from config fields."
}
7. Core Memory Model

KVScope segments memory into four categories:

Total Estimated VRAM =
  Static Weights
+ KV Cache
+ Speculative Overhead
+ Runtime Reserve
7.1 Static Weight Memory

Preferred input:

--active-params-b 8

Formula:

static_weights_gb =
  active_params_b * 1e9 * weight_precision_bytes / 1024^3

Alternative override:

--weight-size-gb 14.9

If neither is provided:

{
  "static_weights_gb": null,
  "warning": "Static weight memory could not be calculated. Provide --active-params-b or --weight-size-gb."
}

MVP rule:

KVScope must not guess total model weight memory from config unless explicitly labeled as experimental.

7.2 Standard KV-Cache Memory: MHA / MQA / GQA

Formula:

kv_cache_bytes =
  2
  * batch_size
  * context_length
  * num_hidden_layers
  * num_key_value_heads
  * head_dim
  * kv_precision_bytes

Where:

head_dim =
  config.head_dim
  OR hidden_size / num_attention_heads

The factor 2 represents Key and Value tensors.

Output:

kv_cache_gb = kv_cache_bytes / 1024^3
7.3 MLA KV-Cache Memory

Formula:

mla_kv_cache_bytes =
  batch_size
  * context_length
  * num_hidden_layers
  * (
      kv_lora_rank
      + num_attention_heads * qk_rope_head_dim
    )
  * kv_precision_bytes

Output:

mla_kv_cache_gb = mla_kv_cache_bytes / 1024^3

Required fields:

num_hidden_layers
num_attention_heads
kv_lora_rank
qk_rope_head_dim

If missing:

{
  "error": "missing_mla_fields",
  "required": [
    "num_hidden_layers",
    "num_attention_heads",
    "kv_lora_rank",
    "qk_rope_head_dim"
  ]
}
7.4 Speculative Decoding Overhead

Optional flag:

--gamma 5

Formula:

speculative_bytes =
  batch_size
  * gamma
  * num_hidden_layers
  * num_attention_heads
  * head_dim
  * kv_precision_bytes

Default:

gamma = 0

MVP warning:

Speculative overhead is an approximation. Runtime implementations may allocate verification buffers differently.

7.5 Runtime Reserve

Default:

runtime_reserve_gb = 4.0

User override:

--runtime-reserve-gb 8

Purpose:

Reserve memory for:

runtime overhead
kernel workspaces
allocator behavior
CUDA graph capture
framework buffers
safety margin

MVP rule:

Runtime reserve is a coarse safety buffer, not a precise runtime allocator model.

8. Precision Model

KVScope supports:

PRECISION_BYTES = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "nvfp4": 0.5
}

Supported CLI values:

fp32
bf16
fp16
fp8
int8
int4
nvfp4

MVP warning for quantized weights:

Quantized weight memory is theoretical. Real checkpoint memory may include scale tensors, metadata, padding, and runtime packing overhead.
9. Fit Classification

KVScope classifies memory safety against a target VRAM budget.

9.1 Fit States
safe
risky
unsafe
unknown
9.2 Rules
if total_estimated_gb is null:
    status = unknown

else if total_estimated_gb <= target_vram_gb * 0.85:
    status = safe

else if total_estimated_gb <= target_vram_gb:
    status = risky

else:
    status = unsafe
9.3 Hardware Classes

KVScope maps total memory to common VRAM classes:

VRAM_CLASSES_GB = [24, 48, 80, 96, 141, 192]

Recommendation rule:

recommended_min_vram_gb =
  smallest class where total_estimated_gb <= class * 0.85

If no class fits:

recommended_min_vram_gb = "custom_or_multi_device_required"
10. Input Contracts
10.1 Local Config
kvscope inspect --config ./config.json

Required fields for standard attention:

num_hidden_layers
num_attention_heads
hidden_size OR head_dim

Optional:

num_key_value_heads
model_type
max_position_embeddings

Required fields for MLA:

num_hidden_layers
num_attention_heads
kv_lora_rank
qk_rope_head_dim
10.2 Remote Hugging Face Config
kvscope inspect --model deepseek-ai/DeepSeek-V3

Remote fetch behavior:

URL:
https://huggingface.co/{model_id}/raw/main/config.json

Failure behavior:

{
  "error": "config_fetch_failed",
  "message": "Could not fetch remote config.json. Use --config with a local file."
}

MVP implementation note:

Remote fetching should use standard library HTTP or lightweight dependency only. Do not require transformers.

10.3 Manifest Input

Manifest schema:

{
  "model": {
    "model_id": "deepseek-ai/DeepSeek-V3",
    "config_path": null,
    "active_params_b": 37,
    "weight_size_gb": null
  },
  "workload": {
    "batch_size": 16,
    "context_length": 32768,
    "generation_length": 2048,
    "kv_precision": "bf16",
    "weight_precision": "fp8",
    "speculative_gamma": 5
  },
  "runtime": {
    "runtime_reserve_gb": 6,
    "target_vram_gb": 80
  }
}

Matrix manifest schema:

{
  "model": {
    "model_id": "deepseek-ai/DeepSeek-V3",
    "active_params_b": 37
  },
  "workload_matrix": {
    "batch_sizes": [1, 4, 8, 16],
    "context_lengths": [4096, 8192, 16384, 32768],
    "kv_precisions": ["bf16", "fp8"],
    "weight_precision": "fp8",
    "speculative_gamma": [0, 5]
  },
  "runtime": {
    "runtime_reserve_gb": 6,
    "target_vram_gb": 80
  }
}
11. Output Contracts
11.1 JSON Output

All commands must support:

--format json

Required top-level fields:

{
  "engine_metadata": {},
  "model": {},
  "workload": {},
  "allocations_gb": {},
  "fit": {},
  "assumptions": {},
  "warnings": []
}

Example:

{
  "engine_metadata": {
    "tool": "kvscope",
    "version": "0.1.0",
    "schema_version": "v1"
  },
  "model": {
    "model_id": "deepseek-ai/DeepSeek-V3",
    "architecture_detected": "MLA",
    "num_hidden_layers": 61,
    "num_attention_heads": 128
  },
  "workload": {
    "batch_size": 16,
    "context_length": 32768,
    "kv_precision": "bf16",
    "weight_precision": "fp8",
    "speculative_gamma": 5
  },
  "allocations_gb": {
    "static_weights": 34.46,
    "kv_cache": 12.31,
    "speculative_overhead": 0.08,
    "runtime_reserve": 6.0,
    "total_estimated": 52.85
  },
  "fit": {
    "target_vram_gb": 80,
    "status": "safe",
    "recommended_min_vram_gb": 80
  },
  "assumptions": {
    "static_weight_source": "active_params_b",
    "runtime_allocator_modeled": false,
    "tensor_parallelism_modeled": false,
    "latency_modeled": false
  },
  "warnings": [
    "Runtime reserve is a coarse safety buffer.",
    "Speculative overhead is an approximation."
  ]
}
11.2 Table Output

Example:

Model: deepseek-ai/DeepSeek-V3
Architecture: MLA
Target VRAM: 80 GB

Batch  Context  KV Precision  Static GB  KV GB  Spec GB  Reserve GB  Total GB  Status
-----  -------  ------------  ---------  -----  -------  ----------  --------  ------
16     32768    bf16          34.46      12.31  0.08     6.00        52.85     safe
11.3 CSV Output

Required columns:

model_id,
architecture,
batch_size,
context_length,
kv_precision,
weight_precision,
static_weights_gb,
kv_cache_gb,
speculative_overhead_gb,
runtime_reserve_gb,
total_estimated_gb,
target_vram_gb,
fit_status,
recommended_min_vram_gb
12. Internal Technical Architecture
12.1 Package Layout
kvscope/
  pyproject.toml
  README.md

  src/
    kvscope/
      __init__.py
      cli.py

      config/
        loader.py
        normalizer.py
        schema.py

      architecture/
        detector.py

      memory/
        precision.py
        static_weights.py
        standard_attention.py
        mla.py
        speculative.py
        total.py

      fit/
        classifier.py
        hardware.py

      output/
        json_output.py
        table_output.py
        csv_output.py

      manifest/
        parser.py
        matrix.py

      errors.py

  tests/
    fixtures/
      llama_gqa_config.json
      mistral_gqa_config.json
      qwen_gqa_config.json
      deepseek_mla_config.json
      mqa_config.json

    test_config_loader.py
    test_architecture_detector.py
    test_standard_attention_memory.py
    test_mla_memory.py
    test_static_weights.py
    test_speculative.py
    test_fit_classifier.py
    test_manifest_matrix.py
    test_cli_profile.py

  examples/
    llama_8b_profile.json
    deepseek_v3_profile.json
    matrix_manifest.json

  docs/
    formulas.md
    assumptions.md
    validation.md
13. Core Data Structures
13.1 Normalized Config
from dataclasses import dataclass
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
13.2 Workload Profile
from dataclasses import dataclass
from typing import Literal

Precision = Literal["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nvfp4"]

@dataclass
class WorkloadProfile:
    batch_size: int
    context_length: int
    kv_precision: Precision
    weight_precision: Precision
    generation_length: int | None = None
    speculative_gamma: int = 0
    runtime_reserve_gb: float = 4.0
    target_vram_gb: float | None = None
13.3 Memory Report
from dataclasses import dataclass

@dataclass
class MemoryReport:
    static_weights_gb: float | None
    kv_cache_gb: float
    speculative_overhead_gb: float
    runtime_reserve_gb: float
    total_estimated_gb: float | None
    warnings: list[str]
14. Error Handling

KVScope must fail clearly.

14.1 Invalid Config
{
  "error": "invalid_config",
  "message": "Missing required field: num_hidden_layers"
}
14.2 Unsupported Precision
{
  "error": "unsupported_precision",
  "message": "Unsupported precision: fp6",
  "supported": ["fp32", "bf16", "fp16", "fp8", "int8", "int4", "nvfp4"]
}
14.3 Unsupported Architecture
{
  "error": "unsupported_architecture",
  "message": "Could not detect supported attention architecture."
}
14.4 Missing Static Weight Input

This is a warning, not fatal.

{
  "warning": "Static weight memory not calculated. Provide --active-params-b or --weight-size-gb for total estimate."
}
15. Test Requirements

MVP is not complete without tests.

15.1 Unit Tests

Required:

architecture detection
precision byte mapping
standard KV formula
MLA KV formula
static weight formula
speculative formula
fit classification
manifest matrix generation
15.2 Golden Formula Tests

Use hand-calculated small examples.

Example:

B = 1
S = 10
L = 2
H_kv = 4
D = 8
bytes = 2

KV bytes =
2 * 1 * 10 * 2 * 4 * 8 * 2
= 2560 bytes

Test:

assert kv_cache_bytes == 2560
15.3 Fixture Tests

Required fixtures:

Llama-style GQA
Mistral-style GQA
Qwen-style GQA
DeepSeek-style MLA
Synthetic MQA
Malformed config
16. Acceptance Criteria

KVScope MVP is complete when:

kvscope inspect --config config.json returns normalized architecture fields.
kvscope profile calculates static weights when given --active-params-b.
kvscope profile calculates standard MHA/MQA/GQA KV-cache memory.
kvscope profile calculates MLA KV-cache memory.
kvscope profile supports --gamma.
kvscope matrix generates all batch/context/precision combinations.
kvscope gate returns correct exit codes.
JSON output schema is stable.
Table output is readable.
CSV output is machine-parseable.
Unsupported configs fail with clear errors.
Missing static weight input produces a warning, not a fake estimate.
No GPU, CUDA, PyTorch, vLLM, or Transformers dependency is required.
Tests pass for all memory formulas.
README includes at least three examples:
GQA profile
MLA profile
CI gate failure
17. MVP Build Order

Build in this order:

1. Project skeleton
2. CLI shell
3. Local config loader
4. Config normalizer
5. Architecture detector
6. Precision byte map
7. Standard KV memory formula
8. MLA memory formula
9. Static weight formula
10. Speculative overhead formula
11. Total memory aggregator
12. Fit classifier
13. JSON output
14. Table output
15. Manifest parser
16. Matrix generator
17. CSV output
18. Gate command and exit codes
19. Remote Hugging Face config fetch
20. README and docs

Remote Hugging Face support should come late so the math engine remains deterministic and testable first.

18. Product Boundary

KVScope is:

A static memory sizing CLI for LLM inference planning.

KVScope is not:

A GPU profiler.
A vLLM profiler.
A benchmarking harness.
A latency predictor.
A distributed cluster simulator.
A SaaS dashboard.

The product promise is:

KVScope helps engineers preflight LLM serving memory requirements before provisioning GPU infrastructure.

The MVP promise is:

Given a valid model config and workload profile, KVScope deterministically estimates KV-cache memory, static weight memory, speculative overhead, total VRAM footprint, and fit/fail status against a target GPU memory budget.
