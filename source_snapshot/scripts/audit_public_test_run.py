#!/usr/bin/env python3
"""Audit a released DialNav Test run without reference dialog/trajectory fields."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from audit_route_verify_run import flatten, load_graph, shortest_distance


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--connectivity-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.out_dir / "route_verify_audit.json", args.out_dir / "route_verify_per_episode.csv"):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")

    trajectories = json.loads(args.trajectories.read_text())
    annotations = json.loads(args.annotations.read_text())
    by_id = {str(row["instr_id"]): row for row in annotations}
    if len(by_id) != len(annotations):
        raise ValueError("duplicate public-Test annotation IDs")
    trajectory_ids = [str(row["instr_id"]) for row in trajectories]
    if len(trajectory_ids) != len(set(trajectory_ids)) or set(trajectory_ids) != set(by_id):
        raise ValueError("public-Test trajectory ID coverage mismatch")

    graphs = {}
    rows = []
    for trajectory in trajectories:
        annotation = by_id[str(trajectory["instr_id"])]
        scan = annotation["scan"]
        graph = graphs.setdefault(scan, load_graph(args.connectivity_dir, scan))
        path = flatten(trajectory["path"])
        if not path or path[0] != annotation["start_pano"]:
            raise ValueError(f"{trajectory['instr_id']}: invalid start/path")
        for source, target in zip(path, path[1:]):
            if source != target and target not in {node for node, _ in graph[source]}:
                raise ValueError(f"{trajectory['instr_id']}: non-adjacent edge {source}->{target}")
        goals = set(annotation["end_panos"])
        nav_error = min(shortest_distance(graph, path[-1], goal) for goal in goals)
        details = trajectory.get("navigation_detail", [])
        rows.append(
            {
                "instr_id": trajectory["instr_id"],
                "scan": scan,
                "success": int(path[-1] in goals),
                "nav_error": nav_error,
                "steps": max(0, len(path) - 1),
                "dialogs": sum(bool(row.get("ask")) for row in details),
                "signature_stops": sum(bool(row.get("target_description_stop")) for row in details),
                "false_signature_stops": sum(
                    bool(row.get("target_description_stop")) and row.get("gt_viewpoint") not in goals
                    for row in details
                ),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "route_verify_per_episode.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "split": "released_test_20260811",
        "episodes": len(rows),
        "scans": len({row["scan"] for row in rows}),
        "successes": sum(row["success"] for row in rows),
        "sr_percent": 100 * sum(row["success"] for row in rows) / len(rows),
        "mean_nav_error": sum(row["nav_error"] for row in rows) / len(rows),
        "mean_steps": sum(row["steps"] for row in rows) / len(rows),
        "mean_dialogs": sum(row["dialogs"] for row in rows) / len(rows),
        "signature_stops": sum(row["signature_stops"] for row in rows),
        "false_signature_stops": sum(row["false_signature_stops"] for row in rows),
        "trajectories": str(args.trajectories),
        "trajectories_sha256": sha256(args.trajectories),
        "annotations": str(args.annotations),
        "annotations_sha256": sha256(args.annotations),
        "reference_dialog_or_trajectory_available": False,
    }
    audit = {"episodes": rows, "summary": summary}
    (args.out_dir / "route_verify_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
