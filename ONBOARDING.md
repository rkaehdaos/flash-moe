# Flash-MoE Onboarding Guide

Step-by-step instructions to get the Qwen3.5-397B-A17B inference engine running on your Mac.

## Prerequisites

- **macOS** on Apple Silicon (M-series chip)
- **48GB+ unified memory** recommended (the model streams 209GB from SSD)
- **~420GB free disk space** (~209GB for the HuggingFace model + ~209GB for packed experts + ~6GB for extracted weights)
- **Python 3.10+** (for weight extraction scripts)
- **Xcode Command Line Tools** (`xcode-select --install`)
- **Homebrew** (optional, for installing Python if needed)

## 1. Clone the Repository

```bash
git clone https://github.com/danveloper/flash-moe.git
cd flash-moe/metal_infer
```

## 2. Install the HuggingFace CLI

```bash
curl -LsSf https://hf.co/cli/install.sh | bash
```

Follow the instructions to add `~/.local/bin` to your PATH, then verify:

```bash
hf --version
```

## 3. Download the Model (~209GB)

```bash
hf download mlx-community/Qwen3.5-397B-A17B-4bit
```

This downloads to `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/`.

Note the snapshot path printed at the end (e.g. `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/<hash>`). You'll need it if the default path in the code doesn't match.

## 4. Set Up Python Environment

The extraction scripts need `numpy`, `safetensors`, and `torch`:

```bash
cd metal_infer
python3 -m venv .venv
source .venv/bin/activate
pip install numpy safetensors torch
```

## 5. Verify Model Snapshot Path

All source files resolve the model path relative to `$HOME` automatically. The default assumes the standard HuggingFace cache location:

```
~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/<hash>
```

Verify your snapshot hash matches the one in the code:

```bash
ls ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/
```

If the snapshot hash differs, update the suffix in these files:
- `metal_infer/infer.m` — `MODEL_PATH_SUFFIX` define (~line 127)
- `metal_infer/main.m` — `MODEL_PATH_SUFFIX` define (~line 81)

The Python scripts and shell scripts use `~` / `$HOME` and the same snapshot hash.

## 6. Extract Non-Expert Weights

This creates `model_weights.bin` (~5.5GB) and `model_weights.json` from the model's safetensors files:

```bash
source .venv/bin/activate
python extract_weights.py
```

Expected output: `model_weights.bin` (5.52 GB) and `model_weights.json` in `metal_infer/`.

## 7. Generate Expert Index

The expert repacking script needs an index file that maps where each expert's weights live inside the safetensors files:

```bash
source .venv/bin/activate
python generate_expert_index.py
```

Expected output: `expert_index.json` (~100KB) in `metal_infer/`.

## 8. Repack Expert Weights (~209GB)

This creates contiguous per-layer binary files in `packed_experts/` inside the model directory. Each of the 60 layers produces a ~3.6GB file:

```bash
source .venv/bin/activate
python ../repack_experts.py --index expert_index.json
```

This takes several minutes. Each layer is verified after writing. Expected output: 60 `layer_XX.bin` files in `<model_path>/packed_experts/`.

## 9. Export Vocabulary and Tokenizer

Two binary files are needed for inference:

```bash
source .venv/bin/activate

# Export vocab.bin (token ID -> decoded string mapping)
python export_vocab.py

# Export tokenizer.bin (BPE tokenizer for encoding input text)
python export_tokenizer.py
```

Expected output: `vocab.bin` (~2.2MB) and `tokenizer.bin` (~7.8MB) in `metal_infer/`.

## 10. Build

```bash
make
```

This compiles two binaries:
- `infer` — the main inference engine
- `metal_infer` — MoE-only benchmark

Warnings about unused variables/functions are expected and harmless.

## 11. Run

```bash
# Basic inference
./infer --prompt "Explain quantum computing" --tokens 100

# Interactive chat with tool calling
./chat

# With timing breakdown
./infer --prompt "Hello" --tokens 20 --timing

# 2-bit mode (faster but lower quality, breaks JSON/tool calling)
./infer --prompt "Explain quantum computing" --tokens 100 --2bit
```

Expected performance on M3 Max (48GB): ~3.3-4.4 tok/s at 4-bit.

## Troubleshooting

### `Cannot open model_weights.bin`
Run step 6 (extract_weights.py).

### `Cannot open vocab vocab.bin`
Run step 9 (export_vocab.py).

### `FileNotFoundError: expert_index.json`
Run step 7 (generate_expert_index.py), then step 8 (repack_experts.py).

### `No such file or directory` pointing to another user's home directory
Update the hardcoded paths in step 5.

### `externally-managed-environment` from pip
Use a virtual environment as shown in step 4.

### Output shows garbled characters like `Ġ` and `Ċ`
Regenerate `vocab.bin` with the updated `export_vocab.py` (step 9). The script decodes GPT-2 byte-level BPE tokens to actual bytes.

## File Checklist

After completing all steps, `metal_infer/` should contain these generated files:

| File | Size | Created By |
|------|------|------------|
| `model_weights.bin` | ~5.5 GB | `extract_weights.py` |
| `model_weights.json` | ~1 MB | `extract_weights.py` |
| `expert_index.json` | ~100 KB | `generate_expert_index.py` |
| `vocab.bin` | ~2.2 MB | `export_vocab.py` |
| `tokenizer.bin` | ~7.8 MB | `export_tokenizer.py` |

And the model directory should contain:

| Directory | Size | Created By |
|-----------|------|------------|
| `packed_experts/` (60 layer files) | ~209 GB | `repack_experts.py` |
