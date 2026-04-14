#!/usr/bin/env python3
"""Generate expert_index.json for repack_experts.py.

Scans safetensors files in the model directory to find expert (switch_mlp) tensors,
computes absolute byte offsets and per-expert strides, and writes expert_index.json.

Usage:
    python generate_expert_index.py [--model PATH] [--output expert_index.json]
"""

import argparse
import json
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path


NUM_LAYERS = 60
NUM_EXPERTS = 512

# The 9 expert components we need, matching repack_experts.py
COMPONENT_NAMES = [
    "gate_proj.weight", "gate_proj.scales", "gate_proj.biases",
    "up_proj.weight",   "up_proj.scales",   "up_proj.biases",
    "down_proj.weight",  "down_proj.scales",  "down_proj.biases",
]


def parse_safetensors_header(filepath):
    """Parse a safetensors file header. Returns (header_dict, data_start_offset)."""
    with open(filepath, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
    return header, data_start


def main():
    parser = argparse.ArgumentParser(description='Generate expert_index.json for repack_experts.py')
    parser.add_argument('--model', type=str,
                        default=os.path.expanduser(
                            '~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-397B-A17B-4bit'
                            '/snapshots/39159bd8aa74f5c8446d2b2dc584f62bb51cb0d3'),
                        help='Path to model directory containing safetensors files')
    parser.add_argument('--output', type=str, default='expert_index.json',
                        help='Output path for expert_index.json (default: expert_index.json)')
    args = parser.parse_args()

    model_path = Path(args.model)

    # Load the weight index to find which files contain expert tensors
    index_path = model_path / 'model.safetensors.index.json'
    if not index_path.exists():
        print(f"ERROR: {index_path} not found", file=sys.stderr)
        sys.exit(1)

    with open(index_path) as f:
        idx = json.load(f)

    weight_map = idx['weight_map']

    # Find all switch_mlp tensor names and group by safetensors file
    # Tensor naming: language_model.model.layers.{L}.mlp.switch_mlp.{comp}
    expert_tensors_by_file = defaultdict(list)
    for tensor_name, filename in weight_map.items():
        if '.switch_mlp.' in tensor_name:
            expert_tensors_by_file[filename].append(tensor_name)

    if not expert_tensors_by_file:
        print("ERROR: No switch_mlp tensors found in weight map", file=sys.stderr)
        sys.exit(1)

    print(f"Model: {model_path}")
    print(f"Found expert tensors in {len(expert_tensors_by_file)} safetensors files")

    # Parse headers for files that contain expert tensors
    print("Parsing safetensors headers...")
    header_cache = {}  # filename -> (header, data_start)
    for filename in sorted(expert_tensors_by_file.keys()):
        filepath = model_path / filename
        header_cache[filename] = parse_safetensors_header(str(filepath))

    # Build expert_reads: layer_idx (str) -> comp_name -> {file, abs_offset, expert_stride, expert_size}
    expert_reads = {}

    for layer_idx in range(NUM_LAYERS):
        layer_info = {}
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp."

        for comp_name in COMPONENT_NAMES:
            tensor_name = prefix + comp_name
            if tensor_name not in weight_map:
                print(f"WARNING: {tensor_name} not found in weight map, skipping layer {layer_idx}")
                break

            filename = weight_map[tensor_name]
            header, data_start = header_cache[filename]

            if tensor_name not in header:
                print(f"WARNING: {tensor_name} not in header of {filename}")
                break

            meta = header[tensor_name]
            data_offsets = meta['data_offsets']
            total_size = data_offsets[1] - data_offsets[0]
            shape = meta['shape']

            # First dimension should be NUM_EXPERTS (512)
            if shape[0] != NUM_EXPERTS:
                print(f"WARNING: {tensor_name} has shape {shape}, expected first dim = {NUM_EXPERTS}")
                break

            abs_offset = data_start + data_offsets[0]
            expert_stride = total_size // NUM_EXPERTS
            expert_size = expert_stride

            layer_info[comp_name] = {
                "file": filename,
                "abs_offset": abs_offset,
                "expert_stride": expert_stride,
                "expert_size": expert_size,
            }
        else:
            # All components found for this layer
            expert_reads[str(layer_idx)] = layer_info
            continue

        # If we broke out of the inner loop, skip this layer
        print(f"  Skipping layer {layer_idx} due to missing/invalid tensors")

    print(f"Indexed {len(expert_reads)} layers with {len(COMPONENT_NAMES)} components each")

    if len(expert_reads) != NUM_LAYERS:
        print(f"WARNING: Expected {NUM_LAYERS} layers but only found {len(expert_reads)}")

    # Verify expected per-expert sizes
    expected_sizes = {
        "gate_proj.weight": 2097152,
        "gate_proj.scales": 131072,
        "gate_proj.biases": 131072,
        "up_proj.weight": 2097152,
        "up_proj.scales": 131072,
        "up_proj.biases": 131072,
        "down_proj.weight": 2097152,
        "down_proj.scales": 131072,
        "down_proj.biases": 131072,
    }

    mismatches = 0
    for layer_key, comps in expert_reads.items():
        for comp_name, info in comps.items():
            if info['expert_size'] != expected_sizes.get(comp_name, -1):
                print(f"SIZE MISMATCH: layer {layer_key}, {comp_name}: "
                      f"got {info['expert_size']}, expected {expected_sizes[comp_name]}")
                mismatches += 1

    if mismatches:
        print(f"ERROR: {mismatches} size mismatches found", file=sys.stderr)
        sys.exit(1)

    print("All per-expert sizes verified OK")

    # Write output
    output = {
        "model_path": str(model_path),
        "expert_reads": expert_reads,
    }

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes)")

    # Summary
    total_expert_bytes = sum(
        info['expert_size'] * NUM_EXPERTS
        for comps in expert_reads.values()
        for info in comps.values()
    )
    print(f"Total expert data: {total_expert_bytes / (1024**3):.1f} GB across {len(expert_reads)} layers")


if __name__ == '__main__':
    main()
