#!/usr/bin/env python3
"""Audit V32 live evidence, ambiguity protection, and STOP outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_v21c_smoke_gate import parse_run_args


def flatten(values):
    for value in values:
        if isinstance(value, list):
            yield from flatten(value)
        else:
            yield value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--args", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite: {args.out}")

    trajectories = json.loads(args.trajectories.read_text())
    runtime = parse_run_args(args.args)
    dialog_counts = []
    source_counts = Counter()
    mode_counts = Counter()
    strict_stops = recovery_stops = policy_fallbacks = 0
    false_strict_stops = false_recovery_stops = unproven_recovery_stops = 0
    strict_stops_without_acceptance = 0
    visual_proposals = visual_accepts = visual_rejections = qfp_events = 0
    guard_required = guard_rejections = false_guard_rejections = 0
    true_guard_rejections = missing_guard_metadata = 0
    successes = 0
    for trajectory in trajectories:
        goals = set(trajectory.get("end_panos", []))
        path = list(flatten(trajectory.get("path", [])))
        successes += bool(path and path[-1] in goals)
        dialogs = 0
        for detail in trajectory.get("navigation_detail", []):
            if detail.get("ask"):
                dialogs += 1
                source_counts[detail.get("target_description_source")] += 1
            if detail.get("localization_source", "").startswith("qfp"):
                qfp_events += 1
            if detail.get("visual_signature_proposed"):
                visual_proposals += 1
                at_goal = detail.get("gt_viewpoint") in goals
                accepted = detail.get("visual_signature_accepted") is True
                base_accepted = (
                    detail.get("visual_signature_base_accepted") is True
                )
                visual_accepts += accepted
                visual_rejections += not accepted
                required = detail.get(
                    "visual_signature_ambiguity_guard_required"
                ) is True
                guard_required += required
                rejected = base_accepted and not accepted
                guard_rejections += rejected
                false_guard_rejections += rejected and not at_goal
                true_guard_rejections += rejected and at_goal
                required_fields = (
                    "visual_signature_base_accepted",
                    "visual_signature_target_mentioned",
                    "visual_signature_ambiguity_guard_required",
                    "visual_signature_ambiguity_guard_passed",
                    "visual_signature_max_normalized_evidence",
                    "visual_signature_ambiguity_margin",
                )
                missing_guard_metadata += any(
                    field not in detail for field in required_fields
                )
            mode = detail.get("language_dfs_mode")
            if mode:
                mode_counts[mode] += 1
            if mode == "ordinary_policy_fallback":
                policy_fallbacks += 1
            if detail.get("target_description_stop"):
                at_goal = detail.get("gt_viewpoint") in goals
                if mode == "strict_visual_stop":
                    strict_stops += 1
                    false_strict_stops += not at_goal
                    strict_stops_without_acceptance += (
                        detail.get("visual_signature_accepted") is not True
                    )
                elif mode == "exhaustive_evidence_stop":
                    recovery_stops += 1
                    false_recovery_stops += not at_goal
                    unproven_recovery_stops += not (
                        detail.get("language_dfs_candidate_count", 0) > 0
                        and detail.get("language_dfs_recovery_viewpoint")
                        == detail.get("gt_viewpoint")
                        and detail.get("language_dfs_recovery_description")
                        and detail.get("language_dfs_recovery_target_similarity")
                        is not None
                        and detail.get(
                            "language_dfs_recovery_description_similarity"
                        )
                        is not None
                        and detail.get("language_dfs_recovery_feature_source")
                        == "current_navigator_panorama_clip_b16"
                    )
                else:
                    unproven_recovery_stops += 1
        dialog_counts.append(dialogs)

    checks = {
        "episodes_present": bool(trajectories),
        "batch_size_one": runtime.get("batch_size") == "1",
        "max_action_len_450": runtime.get("max_action_len") == "450",
        "qfp_disabled": runtime.get("loc_question_fingerprints") == "False",
        "goal_only_descriptions_enabled": runtime.get(
            "guide_goal_only_target_descriptions"
        )
        == "True",
        "language_dfs_enabled": runtime.get("navigator_language_dfs") == "True",
        "visual_gate_enabled": runtime.get("navigator_visual_signature_gate")
        == "True",
        "ambiguity_margin_1_12": abs(
            float(runtime.get("navigator_visual_signature_ambiguity_margin", 0))
            - 1.12
        )
        < 1e-9,
        "all_visual_proposals_have_guard_metadata": missing_guard_metadata == 0,
        "ambiguity_guard_exercised": guard_required > 0,
        "all_description_shares_goal_only": (
            source_counts["goal_only_online_qg"] == sum(source_counts.values())
            and sum(source_counts.values()) >= len(trajectories)
        ),
        "strict_or_recovery_stops_present": strict_stops + recovery_stops > 0,
        "every_strict_stop_visually_accepted": (
            strict_stops_without_acceptance == 0
        ),
        "zero_false_strict_stops": false_strict_stops == 0,
        "zero_false_recovery_stops": false_recovery_stops == 0,
        "zero_unproven_recovery_stops": unproven_recovery_stops == 0,
        "zero_qfp_events": qfp_events == 0,
    }
    result = {
        "schema_version": 1,
        "method": "v32_target_omission_ambiguity_guard",
        "episodes": len(trajectories),
        "successes": successes,
        "dialog_counts": dict(sorted(Counter(dialog_counts).items())),
        "target_description_source_counts": dict(sorted(source_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "strict_stops": strict_stops,
        "recovery_stops": recovery_stops,
        "ordinary_policy_fallbacks": policy_fallbacks,
        "false_strict_stops": false_strict_stops,
        "strict_stops_without_acceptance": strict_stops_without_acceptance,
        "false_recovery_stops": false_recovery_stops,
        "unproven_recovery_stops": unproven_recovery_stops,
        "visual_proposals": visual_proposals,
        "visual_accepts": visual_accepts,
        "visual_rejections": visual_rejections,
        "ambiguity_guard_required": guard_required,
        "ambiguity_guard_rejections": guard_rejections,
        "false_candidate_guard_rejections": false_guard_rejections,
        "true_candidate_guard_rejections": true_guard_rejections,
        "missing_guard_metadata": missing_guard_metadata,
        "qfp_events": qfp_events,
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
