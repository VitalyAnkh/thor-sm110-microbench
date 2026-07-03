#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def parse_device_query(text):
    data = {"raw": text}

    name = re.search(r'Device\s+\d+:\s+"([^"]+)"', text)
    if name:
        data["device_name"] = name.group(1)

    cc = re.search(r"CUDA Capability Major/Minor version number:\s+(\d+)\.(\d+)", text)
    if cc:
        data["compute_capability"] = f"{cc.group(1)}.{cc.group(2)}"
        data["major"] = int(cc.group(1))
        data["minor"] = int(cc.group(2))

    patterns = {
        "multi_processor_count": r"\((\d+)\) Multiprocessors",
        "warp_size": r"Warp size:\s+(\d+)",
        "l2_cache_size": r"L2 Cache Size:\s+(\d+) bytes",
        "total_global_mem_bytes": r"Total amount of global memory:\s+.*\((\d+) bytes\)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            data[key] = int(match.group(1))

    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()

    parsed = parse_device_query(Path(args.input).read_text(errors="replace"))
    text = json.dumps(parsed, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
