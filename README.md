# llm-calc

A single-file web tool that calculates whether a given LLM (and quantization variant) will fit on your hardware, with a context-window slider that shows live memory usage.

Open `index.html` in any browser — no build step, no server, no API keys.

## Features

- **Live HuggingFace search.** Type a model name, see real repos (including GGUF, AWQ, GPTQ, MLX, NVFP4, MXFP4 quants). Selecting a model fetches its `config.json` and file tree directly from the Hub.
- **Accurate weight size.** Pre-quantized repos use actual on-disk byte counts from the safetensors / GGUF files in the repo, not estimates. For multi-quant GGUF repos (e.g. `bartowski/...-GGUF`), each file is a selectable variant.
- **Correct KV-cache math** for GQA / MQA — uses `num_key_value_heads` and explicit `head_dim` where present. Handles nested `text_config` (multimodal models like Qwen3.5).
- **MoE-aware.** Detects mixture-of-experts (Mixtral, DeepSeek, Qwen3 MoE, etc.) and reports both total and active parameters per token.
- **Context slider** scales to the model's native `max_position_embeddings`, with a number input for testing RoPE/YaRN-scaled contexts beyond it.
- **Quant recommendations by GPU architecture.** Blackwell → NVFP4 ★ / FP8; Hopper → FP8; Ada → AWQ INT4; Ampere → AWQ/GPTQ; Apple Silicon → GGUF; AMD CDNA3 → FP8.
- **Hardware persists in localStorage** — set your GPU config once, it's there next visit.
- **Partial CPU offload guidance.** When the model exceeds VRAM but fits in VRAM+RAM, shows the exact number of layers to keep on GPU (llama.cpp `-ngl` value).

## Hardware database

27+ presets across NVIDIA Blackwell (B200, RTX 50-series including 5060 Ti), Hopper (H100/H200), Ada (RTX 40-series, L40S), Ampere (A100, RTX 30-series, A6000), Turing/Volta, Apple Silicon (M3/M4 Max, M3 Ultra), and AMD (MI300X, RX 7900 XTX).

## Quant database

Bits-per-weight values for FP32, FP16/BF16, FP8, INT8, NVFP4, MXFP4, MXFP8, AWQ INT4, GPTQ INT4, and every common GGUF format (Q8_0 through IQ1_S).

## API

All data comes from the free, no-auth HuggingFace Hub API:
- `GET /api/models?search=...` — model search
- `GET /api/models/{id}` — safetensors metadata
- `GET /api/models/{id}/tree/main?recursive=true` — file list with sizes
- `GET /{id}/raw/main/config.json` — architecture details

CORS is permissive, so the calculator runs entirely client-side.

## Limitations

- Activation memory is approximated (peak roughly `batch × ctx × hidden × 4` plus ~800 MB framework overhead). Real usage varies by inference engine (vLLM, llama.cpp, exllama, MLX) by ±10–20%.
- GGUF-only repos that lack `config.json` can't be loaded directly — use the source/unquantized repo to get architecture info.
- Parameter count for quantized repos is estimated from architecture; if your model name contains "27B" / "70B" etc. that's used as a fallback.

## License

MIT
