#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


FLOAT = r"[-+]?[0-9]*\.?[0-9]+"


def _match_float(pattern, text, flags=0):
    match = re.search(pattern, text, flags)
    return float(match.group(1)) if match else None


def parse_line(line):
    record = {"raw": line.rstrip("\n")}

    gr3d = re.search(rf"GR3D_FREQ\s+({FLOAT})%(?:@({FLOAT}))?", line)
    if gr3d:
        record["gr3d_util_pct"] = float(gr3d.group(1))
        if gr3d.group(2) is not None:
            record["gr3d_freq_mhz"] = float(gr3d.group(2))

    emc = re.search(rf"EMC_FREQ\s+({FLOAT})%(?:@({FLOAT}))?", line)
    if emc:
        record["emc_util_pct"] = float(emc.group(1))
        if emc.group(2) is not None:
            record["emc_freq_mhz"] = float(emc.group(2))

    gpu_temp = _match_float(rf"GPU@({FLOAT})C", line, re.IGNORECASE)
    if gpu_temp is not None:
        record["gpu_temp_c"] = gpu_temp

    cpu_temp = _match_float(rf"CPU@({FLOAT})C", line, re.IGNORECASE)
    if cpu_temp is not None:
        record["cpu_temp_c"] = cpu_temp

    soc_temp = _match_float(rf"SOC[0-9]*@({FLOAT})C", line, re.IGNORECASE)
    if soc_temp is not None:
        record["soc_temp_c"] = soc_temp

    vdd_gpu = _match_float(rf"VDD_GPU\s+({FLOAT})mW", line)
    if vdd_gpu is not None:
        record["vdd_gpu_mw"] = vdd_gpu

    return record


def parse_file(path):
    records = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line and not line.startswith("#"):
            records.append(parse_line(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()

    records = parse_file(args.input)
    text = json.dumps(records, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
