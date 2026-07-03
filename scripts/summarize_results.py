#!/usr/bin/env python3
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def outlier_count(values):
    if len(values) < 4:
        return 0
    q1 = percentile(values, 0.25)
    q3 = percentile(values, 0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return sum(1 for value in values if value < low or value > high)


def summarize_records(records):
    grouped = defaultdict(list)
    metadata = {}
    for record in records:
        case = record.get("case", "unknown")
        if "cycles" in record:
            grouped[case].append(float(record["cycles"]))
        metadata.setdefault(case, {}).update(
            {
                key: value
                for key, value in record.items()
                if key not in {"cycles", "raw_cycles"}
            }
        )

    summary = {}
    for case, values in grouped.items():
        values_sorted = sorted(values)
        median = statistics.median(values_sorted)
        row = {
            "case": case,
            "samples": len(values_sorted),
            "cycles_min": min(values_sorted),
            "cycles_median": median,
            "cycles_p05": percentile(values_sorted, 0.05),
            "cycles_p95": percentile(values_sorted, 0.95),
            "cycles_stdev": statistics.stdev(values_sorted) if len(values_sorted) > 1 else 0.0,
            "outlier_count": outlier_count(values_sorted),
        }
        row.update(metadata.get(case, {}))
        if row.get("payload_instructions"):
            row["cycles_per_instruction_min"] = row["cycles_min"] / row["payload_instructions"]
            row["cycles_per_instruction_median"] = row["cycles_median"] / row["payload_instructions"]
        summary[case] = row
    return summary


def load_jsonl(path):
    records = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()

    records = []
    for input_path in args.inputs:
        records.extend(load_jsonl(input_path))

    text = json.dumps(summarize_records(records), indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
