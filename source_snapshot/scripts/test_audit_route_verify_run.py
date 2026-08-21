#!/usr/bin/env python3
"""Focused checks for Route-and-Verify score and confirmation auditing."""

import json
import tempfile
from pathlib import Path

from audit_route_verify_run import GOAL_CONFIRMATION, audit


def main():
    with tempfile.TemporaryDirectory() as directory:
        connectivity_dir = Path(directory)
        records = []
        for index, viewpoint in enumerate(["a", "b"]):
            pose = [0.0] * 12
            pose[3] = float(index)
            records.append(
                {
                    "image_id": viewpoint,
                    "included": True,
                    "pose": pose,
                    "unobstructed": [other != index for other in range(2)],
                }
            )
        (connectivity_dir / "scan_connectivity.json").write_text(
            json.dumps(records)
        )
        annotations = [
            {
                "instr_id": 1,
                "scan": "scan",
                "end_panos": ["b"],
                "dialog": [{"question": "q", "answer": "a"}],
                "nav_trajectory": ["a", "b", "a", "b"],
            }
        ]
        trajectories = [
            {
                "instr_id": 1,
                "path": [["a"], ["b"]],
                "navigation_detail": [
                    {
                        "nav_idx": 0,
                        "ask": True,
                        "gt_viewpoint": "a",
                        "localized_viewpoint": "b",
                        "answer": GOAL_CONFIRMATION,
                        "proposed_stop_before_dialog": True,
                        "ordinary_wta_ask": False,
                        "route_end_verification_due": True,
                        "route_end_verification_ask": True,
                        "route_end_schedule_source": "answer_text",
                        "stop_prob_before_dialog": 0.2,
                        "max_prob_before_dialog": 0.4,
                        "text_route_predicted_edges": 3,
                        "localization_temporal_stop_goal_override": True,
                        "stop_rejected": False,
                        "ended": True,
                    }
                ],
            }
        ]
        summary, rows = audit(trajectories, annotations, connectivity_dir)
        assert summary["score"] == 1.0
        assert summary["sr_percent"] == 100.0
        assert summary["false_confirmations"] == 1
        assert summary["true_confirmations"] == 0
        assert summary["route_end_due"] == 1
        assert summary["route_end_asks"] == 1
        assert summary["route_end_only_asks"] == 0
        assert summary["route_end_confirmations"] == 1
        assert summary["route_end_true_confirmations"] == 0
        assert summary["route_end_false_confirmations"] == 1
        assert summary["route_end_evidence_records"] == 1
        assert summary["min_route_end_stop_probability"] == 0.2
        assert summary["min_route_end_stop_to_max_ratio"] == 0.5
        assert summary["route_end_answer_text_asks"] == 1
        assert summary["route_end_guide_path_asks"] == 0
        assert summary["text_route_schedules"] == 1
        assert summary["mean_text_route_predicted_edges"] == 3.0
        assert summary["temporal_stop_goal_overrides"] == 1
        assert summary["exact_localization_percent"] == 0.0
        assert summary["max_length_reached"] == 0
        assert rows[0]["mean_localization_distance"] == 1.0
        print("route verify audit checks passed")


if __name__ == "__main__":
    main()
