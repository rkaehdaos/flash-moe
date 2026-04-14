#!/usr/bin/env python3
"""Export vocab.bin from the HuggingFace tokenizer.json.

Format: [uint32 num_entries][uint32 max_id] then per entry [uint16 byte_len][bytes...]
Entries are indexed by token ID (0..max_id-1).
"""

import json
import struct
import sys
import os

MODEL_PATH = os.path.expanduser(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit/"
    "snapshots/39159bd8aa74f5c8446d2b2dc584f62bb51cb0d3"
)


def build_bpe_byte_decoder():
    """Build the GPT-2 byte-level BPE unicode-to-byte mapping.

    GPT-2/Qwen tokenizers map bytes to unicode codepoints to avoid control chars.
    Printable ASCII and Latin-1 ranges map to themselves; other bytes map to
    U+0100..U+0143. This function returns the reverse: codepoint -> byte.
    """
    char_to_byte = {}
    n = 0
    for b in range(256):
        if (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF):
            char_to_byte[chr(b)] = b
        else:
            char_to_byte[chr(256 + n)] = b
            n += 1
    return char_to_byte


def decode_bpe_token(token_str, char_to_byte):
    """Convert a BPE token string (with GPT-2 byte-level unicode) to raw bytes."""
    return bytes(char_to_byte[c] for c in token_str)


def main():
    tok_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(MODEL_PATH, "tokenizer.json")

    with open(tok_path) as f:
        tok = json.load(f)

    char_to_byte = build_bpe_byte_decoder()

    # Build token_id -> bytes mapping
    vocab = {}

    # Main vocabulary from model
    if "model" in tok and "vocab" in tok["model"]:
        for token_str, token_id in tok["model"]["vocab"].items():
            vocab[token_id] = decode_bpe_token(token_str, char_to_byte)

    # Added tokens override (these are literal strings, not BPE-encoded)
    if "added_tokens" in tok:
        for entry in tok["added_tokens"]:
            tid = entry["id"]
            vocab[tid] = entry["content"].encode("utf-8")

    max_id = max(vocab.keys()) + 1
    num_entries = max_id

    with open("vocab.bin", "wb") as f:
        f.write(struct.pack("<II", num_entries, max_id))
        for i in range(num_entries):
            if i in vocab:
                data = vocab[i]
                f.write(struct.pack("<H", len(data)))
                f.write(data)
            else:
                f.write(struct.pack("<H", 0))

    size_mb = os.path.getsize("vocab.bin") / 1024 / 1024
    print(f"Exported vocab.bin: {len(vocab)} tokens, max_id={max_id}, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
