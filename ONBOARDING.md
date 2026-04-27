# Flash-MoE Onboarding Guide

Step-by-step instructions to get the Qwen3.5-397B-A17B inference engine running on your Mac.

## Prerequisites

- **macOS** on Apple Silicon (M-series chip)
- **48GB+ unified memory** recommended (the model streams 209GB from SSD)
- **Disk space** (~420GB peak, ~215GB after cleanup):
  - **During onboarding**: ~209GB HF cache + ~209GB packed experts + ~6GB extracted weights
  - **After step 12 cleanup** (HF cache deleted): ~209GB packed experts + ~6GB extracted weights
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

The Python scripts in steps 6-9 read the original safetensors from the HF cache. The default assumes:

```
~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/<hash>
```

Verify your snapshot hash matches the one the scripts use:

```bash
ls ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/snapshots/
```

If the snapshot hash differs, pass `--model <PATH>` to each Python script in steps 6-9, or update the hardcoded default in:
- `metal_infer/extract_weights.py`
- `metal_infer/generate_expert_index.py`
- `metal_infer/export_vocab.py`
- `metal_infer/export_tokenizer.py`
- `metal_infer/repack_experts_2bit.py` (only if using 2-bit)

> **Note**: `MODEL_PATH_SUFFIX` in `infer.m`/`main.m` is only used as a *legacy fallback* for locating `packed_experts/`. After step 12 (HF cache deletion) it points at a path that no longer exists — that's fine, because the runtime resolves experts via `--experts-dir` / `FLASH_MOE_EXPERTS_DIR` / cwd before consulting it.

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

This creates contiguous per-layer binary files in `packed_experts/`. Each of the 60 layers produces a ~3.6GB file. **The default output is `./packed_experts/` (the current working directory)** so the HF cache stays independent and can be deleted later.

```bash
source .venv/bin/activate
# Defaults: --index ./expert_index.json, --output-dir ./packed_experts
python ../repack_experts.py
```

This takes several minutes. Each layer is verified after writing. Expected output: 60 `layer_XX.bin` files in `metal_infer/packed_experts/`.

If you prefer a different location (e.g. an external SSD), pass `--output-dir`:

```bash
python ../repack_experts.py --output-dir /Volumes/ExtSSD/flash-moe/packed_experts
```

The runtime resolves the experts directory in this order: `--experts-dir` flag → `FLASH_MOE_EXPERTS_DIR` env → `./packed_experts/` in the cwd → `<model_path>/packed_experts/` (legacy). So whichever location you pick, point `infer`/`metal_infer` to its **parent** with `--experts-dir` or set `FLASH_MOE_EXPERTS_DIR=<that parent>`.

> **Legacy layout** (in-cache): pass `--output-dir "<MODEL>"` to write under the HF snapshot directory. You'll then have to keep the HF cache around forever — not recommended.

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

## 12. (Optional) Delete the HuggingFace Cache to Reclaim ~209GB

Once `packed_experts/` is generated outside the HF cache (step 8) and the binaries in step 6/9 are written into `metal_infer/`, the original safetensors are **no longer needed at runtime**. You can delete the HF cache and free ~209GB.

### 12a. Verify everything you need is outside the HF cache

```bash
# Required runtime files in metal_infer/
ls -lh metal_infer/{model_weights.bin,model_weights.json,vocab.bin,tokenizer.bin}

# Packed experts at your chosen location (default: metal_infer/packed_experts/)
ls metal_infer/packed_experts/ | wc -l   # should be 61 (60 layer_XX.bin + layout.json)
du -sh metal_infer/packed_experts/        # ~209 GB
```

### 12b. Smoke-test inference end-to-end *before* deleting

```bash
cd metal_infer
./infer --prompt "Hello" --tokens 5 --timing
```

Confirm tokens are produced and no `Cannot open <model_path>/...` errors appear.

### 12c. Delete the HF snapshot

```bash
rm -rf ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit
```

You can also delete `metal_infer/expert_index.json` (~100KB, only needed by `repack_experts.py`).

### 12d. Re-run inference to confirm

```bash
./infer --prompt "Hello" --tokens 5
```

Since the HF cache is gone, the `MODEL_PATH_SUFFIX` path no longer exists — but the runtime never reads from it once `experts_dir` resolves through CLI/env/cwd. You should still see normal output.

> **If you want experts on an external SSD**: instead of step 12c, leave the HF cache deleted and set the env var so future shells find experts on the SSD:
> ```bash
> echo 'export FLASH_MOE_EXPERTS_DIR=/Volumes/ExtSSD/flash-moe' >> ~/.zshrc
> ```
> (Pointing at the *parent* of `packed_experts/`.)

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

| File | Size | Created By | Required at runtime? |
|------|------|------------|---------------------|
| `model_weights.bin` | ~5.5 GB | `extract_weights.py` | yes |
| `model_weights.json` | ~1 MB | `extract_weights.py` | yes |
| `vocab.bin` | ~2.2 MB | `export_vocab.py` | yes |
| `tokenizer.bin` | ~7.8 MB | `export_tokenizer.py` | yes |
| `expert_index.json` | ~100 KB | `generate_expert_index.py` | no (only used during step 8) |
| `packed_experts/` (60 layer files + layout.json) | ~209 GB | `repack_experts.py` | yes (location overridable via `--experts-dir` / `FLASH_MOE_EXPERTS_DIR`) |

After step 12, the HF cache directory (`~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/`) **does not need to exist**. The hardcoded `MODEL_PATH_SUFFIX` in `infer.m`/`main.m` is only used as a legacy fallback for `experts_dir` resolution, and only matters if you skipped step 8's default and wrote `packed_experts/` *into* the HF cache.
