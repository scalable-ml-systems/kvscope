# KVScope

Static KV-cache and VRAM sizing for LLM inference.

KVScope estimates inference memory requirements before launching a GPU runtime. It parses Hugging Face model configs, detects attention architecture, models KV-cache growth across batch/context/precision settings, and emits CI-friendly fit/fail reports.

Use KVScope to answer:

- Will this model fit on an 80GB GPU?
- How much KV-cache memory does this context length require?
- What happens if batch size doubles?
- How much memory does MLA save compared with standard GQA?
- Should this deployment config be blocked before it reaches production?
