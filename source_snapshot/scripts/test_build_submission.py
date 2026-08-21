#!/usr/bin/env python3
"""Unit checks for DialNav submission validation helpers."""

import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_submission import normalize_target, validate_split  # noqa: E402


def write_graph(directory):
    records = [
        {
            "image_id": "a",
            "included": True,
            "unobstructed": [False, True],
        },
        {
            "image_id": "b",
            "included": True,
            "unobstructed": [True, False],
        },
    ]
    (directory / "scan_connectivity.json").write_text(json.dumps(records))


def record(path=None):
    return {
        "instr_id": 1,
        "scan": "scan",
        "target": "target : chair",
        "path": path or ["a", "b"],
        "dialog": [
            {
                "nav_idx": 0,
                "question": "Where am I?",
                "answer": "Continue.",
                "localized_viewpoint": "a",
                "viewpoint": "a",
            }
        ],
    }


def main():
    assert normalize_target(" target :  Chair ") == "chair"
    assert normalize_target("TARGET: chair") == "chair"
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        write_graph(directory)
        prediction = record()
        ground_truth = [{**record(), "target": "chair", "start_pano": "a"}]
        ordered = validate_split(
            "test", [prediction], ground_truth, directory, {}
        )
        assert ordered == [prediction]

        invalid = record(["b"])
        try:
            validate_split("test", [invalid], ground_truth, directory, {})
        except ValueError as error:
            assert "path starts at" in str(error)
        else:
            raise AssertionError("wrong path start was accepted")

        invalid = record(["a", "missing"])
        try:
            validate_split("test", [invalid], ground_truth, directory, {})
        except ValueError as error:
            assert "unknown viewpoint" in str(error)
        else:
            raise AssertionError("unknown viewpoint was accepted")

        invalid = record()
        del invalid["dialog"][0]["answer"]
        try:
            validate_split("test", [invalid], ground_truth, directory, {})
        except ValueError as error:
            assert "dialog turn missing fields" in str(error)
        else:
            raise AssertionError("incomplete dialog was accepted")
    print("submission validation checks passed")


if __name__ == "__main__":
    main()
