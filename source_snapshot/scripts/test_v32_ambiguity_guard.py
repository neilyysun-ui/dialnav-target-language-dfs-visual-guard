#!/usr/bin/env python3
"""Unit checks for V32 ambiguity protection and evidence-bounded recovery."""

from argparse import Namespace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/RAINbow_v32/holistic"))
sys.path.insert(
    0, str(ROOT / "external/RAINbow_v32/modules/nav/DST/map_nav_src")
)

from ModularNavigator import ModularNavigator  # noqa: E402
from holistic_utils.dialog_control import append_target_descriptions  # noqa: E402
from holistic_models.VisualSignatureVerifier import ambiguity_guard_result  # noqa: E402
from dst.agent import saturate_graph_step_ids  # noqa: E402


class NavigationModel:
    def initialize_nav(self, observations):
        self.observations = observations

    def get_obs(self):
        return self.observations

    def update_instruction(self, *args, **kwargs):
        return None


class QuestionModel:
    def __init__(self, descriptions):
        self.descriptions = descriptions

    def ask(self, scans, viewpoints):
        return (
            [self.descriptions[viewpoint] for viewpoint in viewpoints],
            [None] * len(scans),
        )


class VisualVerifier:
    def __init__(self, accepted_viewpoints, mentioned_viewpoints=()):
        self.accepted_viewpoints = set(accepted_viewpoints)
        self.mentioned_viewpoints = set(mentioned_viewpoints)

    def reset(self, observations):
        return None

    def verify(self, indices, observations, generated):
        accepted = [
            index
            for index in indices
            if observations[index]["viewpoint"] in self.accepted_viewpoints
        ]
        metadata = {
            index: {
                "accepted": index in accepted,
                "base_accepted": index in accepted,
                "target_mentioned": (
                    observations[index]["viewpoint"] in self.mentioned_viewpoints
                ),
                "ambiguity_guard_required": (
                    observations[index]["viewpoint"] not in self.mentioned_viewpoints
                ),
                "ambiguity_guard_passed": index in accepted,
                "max_normalized_evidence": 1.2,
                "ambiguity_margin": 1.12,
                "target_similarity": 0.30,
                "description_similarity": 0.31,
                "target_threshold": 0.25,
                "description_threshold": 0.26,
                "feature_source": "unit_current_panorama",
            }
            for index in indices
        }
        return accepted, metadata


def observation(viewpoint, candidates):
    return {
        "scan": "scan",
        "viewpoint": viewpoint,
        "instruction": "target : chair",
        "candidate": [{"viewpointId": candidate} for candidate in candidates],
    }


def navigator(descriptions, accepted_viewpoints, mentioned_viewpoints=()):
    instance = ModularNavigator(
        Namespace(
            navigator_language_dfs=True,
            navigator_visual_signature_gate=False,
        ),
        NavigationModel(),
        None,
        QuestionModel(descriptions),
    )
    instance.visual_signature_verifier = VisualVerifier(
        accepted_viewpoints, mentioned_viewpoints
    )
    return instance


def activate(instance, obs):
    instance.initialize_nav(obs)
    instance.update_instruction(
        [0],
        ["Where am I?"],
        [append_target_descriptions("Continue.", ["Target room."])],
    )


def test_strict_visual_stop():
    instance = navigator({"a": "Entry.", "b": "Target room."}, {"b"})
    obs = [observation("a", ["b"])]
    activate(instance, obs)
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [] and moves == {0: "b"}
    assert metadata[0]["mode"] == "dfs_explore"

    obs = [observation("b", ["a"])]
    stops, moves, _, visual, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [0] and moves == {}
    assert visual[0]["accepted"] is True
    assert metadata[0]["mode"] == "strict_visual_stop"


def test_rejected_exact_match_recovers_after_exhaustion():
    instance = navigator(
        {"a": "Entry.", "b": "Target room.", "c": "Other room."},
        set(),
    )
    obs = [observation("a", ["b"])]
    activate(instance, obs)
    assert instance.language_dfs_step(obs, [False])[1] == {0: "b"}

    obs = [observation("b", ["a", "c"])]
    stops, moves, _, visual, _ = instance.language_dfs_step(obs, [False])
    assert stops == [] and moves == {0: "c"}
    assert visual[0]["accepted"] is False

    obs = [observation("c", ["b"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "b"}
    obs = [observation("b", ["a", "c"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "a"}
    obs = [observation("a", ["b"])]
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [] and moves == {0: "b"}
    assert metadata[0]["mode"] == "exhaustive_evidence_recovery"
    assert metadata[0]["candidate_count"] == 1

    obs = [observation("b", ["a", "c"])]
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [0] and moves == {}
    assert metadata[0]["mode"] == "exhaustive_evidence_stop"
    assert metadata[0]["viewpoint"] == "b"
    assert metadata[0]["unique_description"] is True


def test_no_exact_match_returns_to_ordinary_policy():
    instance = navigator({"a": "Entry.", "b": "Other."}, set())
    obs = [observation("a", ["b"])]
    activate(instance, obs)
    assert instance.language_dfs_step(obs, [False])[1] == {0: "b"}
    obs = [observation("b", ["a"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "a"}
    obs = [observation("a", ["b"])]
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [] and moves == {}
    assert metadata[0] == {
        "mode": "ordinary_policy_fallback",
        "candidate_count": 0,
    }
    assert instance.language_dfs.states[0] is None
    assert instance.language_dfs.disabled[0] is True
    instance.update_instruction(
        [0],
        ["Where am I now?"],
        [append_target_descriptions("Continue.", ["Target room."])],
    )
    assert instance.language_dfs.states[0] is None


def test_mirror_collision_requires_extra_margin():
    result = ambiguity_guard_result(
        "mirror",
        "I'm in a small, white bathroom with a toilet and a sink.",
        0.2757824957370758,
        0.27678748965263367,
        0.24639930725097656,
        0.25656741857528687,
        1.12,
    )
    assert result["base_accepted"] is True
    assert result["target_mentioned"] is False
    assert result["accepted"] is False
    assert result["max_normalized_evidence"] < 1.12

    mentioned = ambiguity_guard_result(
        "mirror", "There is a mirror above the sink.", 0.25, 0.26, 0.24, 0.25, 1.12
    )
    assert mentioned["target_mentioned"] is True
    assert mentioned["accepted"] is True

    strong = ambiguity_guard_result(
        "mirror", "A white bathroom.", 0.28, 0.26, 0.24, 0.25, 1.12
    )
    assert strong["target_mentioned"] is False
    assert strong["max_normalized_evidence"] >= 1.12
    assert strong["accepted"] is True


def test_recovery_prefers_target_mention_over_caption_collision():
    instance = navigator(
        {
            "a": "Entry.",
            "b": "Target room.",
            "c": "Target room.",
        },
        set(),
        {"c"},
    )
    obs = [observation("a", ["b", "c"])]
    activate(instance, obs)
    assert instance.language_dfs_step(obs, [False])[1] == {0: "b"}
    obs = [observation("b", ["a"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "a"}
    obs = [observation("a", ["b", "c"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "c"}
    obs = [observation("c", ["a"])]
    assert instance.language_dfs_step(obs, [False])[1] == {0: "a"}
    obs = [observation("a", ["b", "c"])]
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [] and moves == {0: "c"}
    assert metadata[0]["mode"] == "exhaustive_evidence_recovery"
    assert metadata[0]["target_mentioned"] is True
    obs = [observation("c", ["a"])]
    stops, moves, _, _, metadata = instance.language_dfs_step(obs, [False])
    assert stops == [0] and moves == {}
    assert metadata[0]["mode"] == "exhaustive_evidence_stop"
    assert metadata[0]["viewpoint"] == "c"


def main():
    assert saturate_graph_step_ids([0, 99, 100, 450], 100) == [0, 99, 99, 99]
    test_strict_visual_stop()
    test_rejected_exact_match_recovers_after_exhaustion()
    test_no_exact_match_returns_to_ordinary_policy()
    test_mirror_collision_requires_extra_margin()
    test_recovery_prefers_target_mention_over_caption_collision()
    print("V32 ambiguity-guard tests passed")


if __name__ == "__main__":
    main()
