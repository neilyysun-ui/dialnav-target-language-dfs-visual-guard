#!/usr/bin/env python3
"""Convert normalized CLIP-B/16 TSV panoramas to an audited random-access HDF5."""

import argparse
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.audit.exists():
        raise FileExistsError("refusing to overwrite CLIP feature artifact")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    rows = 0
    dimensions = set()
    with args.output.open("xb"):
        pass
    try:
        with h5py.File(args.output, "w") as output, args.input.open() as source:
            for fields in csv.reader(source, delimiter="\t"):
                key = f"{fields[0]}_{fields[1]}"
                if key in output:
                    raise ValueError(f"duplicate panorama key: {key}")
                values = np.frombuffer(
                    base64.b64decode(fields[5]), dtype=np.float32
                ).reshape(36, -1).copy()
                values /= np.maximum(
                    np.linalg.norm(values, axis=1, keepdims=True), 1e-12
                )
                values = values.astype(np.float16)
                output.create_dataset(key, data=values, compression="lzf")
                dimensions.add(values.shape[1])
                rows += 1
        audit = {
            "schema_version": 1,
            "method": "normalized_clip_b16_random_access_features",
            "input": str(args.input),
            "input_sha256": sha256(args.input),
            "output": str(args.output),
            "output_sha256": sha256(args.output),
            "panoramas": rows,
            "views_per_panorama": 36,
            "dimensions": sorted(dimensions),
            "dtype": "float16",
            "passed": rows > 0 and dimensions == {512},
        }
        args.audit.write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
        if not audit["passed"]:
            raise SystemExit(2)
    except Exception:
        args.output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
