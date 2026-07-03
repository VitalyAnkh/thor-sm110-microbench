#!/usr/bin/env python3
import argparse
import json
import re
from collections import Counter
from pathlib import Path


FUNCTION_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
INSTRUCTION_RE = re.compile(r"/\*[0-9a-fA-Fx]+\*/\s*(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)")


def normalize_opcode(opcode):
    return opcode.split(".")[0]


def extract_kernel_entries(sass_text):
    entries = []
    current = None

    for line in sass_text.splitlines():
        function_match = FUNCTION_RE.search(line)
        if function_match:
            current = {
                "kernel": function_match.group(1),
                "instructions": [],
                "opcode_counts": Counter(),
                "spill_or_local_access": False,
            }
            entries.append(current)
            continue

        if current is None:
            continue

        instruction_match = INSTRUCTION_RE.search(line)
        if not instruction_match:
            continue

        raw_opcode = instruction_match.group(1)
        opcode = normalize_opcode(raw_opcode)
        current["instructions"].append({"opcode": opcode, "raw_opcode": raw_opcode, "line": line.strip()})
        current["opcode_counts"][opcode] += 1
        if opcode in {"LDL", "STL"} or "LOCAL" in line.upper():
            current["spill_or_local_access"] = True

    for entry in entries:
        entry["opcode_counts"] = dict(entry["opcode_counts"])
        entry["instruction_count"] = len(entry["instructions"])

    return entries


def validate_payload(entry, expected_opcode, expected_count=None, forbidden_opcodes=None):
    forbidden_opcodes = set(forbidden_opcodes or [])
    counts = entry.get("opcode_counts", {})
    actual = counts.get(expected_opcode, 0)
    opcode_present = actual > 0
    strict_count_match = None
    errors = []
    if not opcode_present:
        errors.append(f"expected opcode {expected_opcode} not present")
    if expected_count is not None and actual != expected_count:
        strict_count_match = False
        errors.append(f"expected {expected_count} {expected_opcode}, found {actual}")
    elif expected_count is not None:
        strict_count_match = True
    for opcode in sorted(forbidden_opcodes):
        if counts.get(opcode, 0):
            errors.append(f"forbidden opcode {opcode} appears {counts[opcode]} times")
    if entry.get("spill_or_local_access"):
        errors.append("local memory or spill-like access detected")
    return {
        "valid_sass": not errors,
        "errors": errors,
        "expected_opcode": expected_opcode,
        "expected_opcode_count": expected_count,
        "dynamic_expected_opcode_count": expected_count,
        "actual_opcode_count": actual,
        "static_opcode_count": actual,
        "opcode_present": opcode_present,
        "strict_count_match": strict_count_match,
        "static_matches_dynamic_payload": strict_count_match,
        "validation_level": "strict_count" if expected_count is not None else "opcode_present",
        "forbidden_opcodes": sorted(forbidden_opcodes),
        "spill_or_local_access": bool(entry.get("spill_or_local_access")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()

    entries = extract_kernel_entries(Path(args.input).read_text(errors="replace"))
    text = json.dumps(entries, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
