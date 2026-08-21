"""Navigator-side CLIP verification for language-signature STOP proposals."""

import string

import clip
import h5py
import numpy as np
import torch


TARGET_PROMPTS = (
    "a photo of a {}",
    "a photo of the {}",
    "an indoor scene containing a {}",
)


def compact_text(value):
    return "".join(character for character in str(value).lower() if character.isalnum())


def ambiguity_guard_result(
    target,
    description,
    target_similarity,
    description_similarity,
    target_threshold,
    description_threshold,
    ambiguity_margin,
):
    """Require extra visual margin when exact scene text omits the target noun."""
    target_compact = compact_text(target)
    description_compact = compact_text(description)
    target_mentioned = bool(target_compact) and target_compact in description_compact
    target_normalized = target_similarity / max(target_threshold, 1e-12)
    description_normalized = description_similarity / max(
        description_threshold, 1e-12
    )
    max_normalized_evidence = max(target_normalized, description_normalized)
    base_accepted = (
        target_similarity >= target_threshold
        and description_similarity >= description_threshold
    )
    ambiguity_guard_passed = (
        target_mentioned or max_normalized_evidence >= ambiguity_margin
    )
    return {
        "accepted": base_accepted and ambiguity_guard_passed,
        "base_accepted": base_accepted,
        "target_mentioned": target_mentioned,
        "ambiguity_guard_required": not target_mentioned,
        "ambiguity_guard_passed": ambiguity_guard_passed,
        "max_normalized_evidence": max_normalized_evidence,
        "ambiguity_margin": ambiguity_margin,
    }


def normalize_target(value):
    value = str(value).strip().lower()
    if value.startswith("target :"):
        value = value.split(":", 1)[1]
    return value.strip().strip(string.punctuation + " ")


class VisualSignatureVerifier:
    """Verify a proposed STOP from current vision and already-shared text."""

    def __init__(
        self,
        features_path,
        clip_checkpoint,
        target_threshold,
        description_threshold,
        ambiguity_margin,
        device="cuda",
    ):
        self.features_path = features_path
        self.features = h5py.File(features_path, "r")
        self.device = device
        self.model, _ = clip.load(clip_checkpoint, device=device, jit=False)
        self.model.eval()
        self.target_threshold = float(target_threshold)
        self.description_threshold = float(description_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        if self.ambiguity_margin < 1.0:
            raise ValueError("ambiguity margin must be at least 1.0")
        self.targets = []
        self.target_vectors = {}
        self.description_vectors = {}

    @staticmethod
    def _normalized(vector):
        return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def _encode_targets(self, values):
        missing = sorted(set(values) - set(self.target_vectors))
        if not missing:
            return
        expanded = [
            prompt.format(value) for value in missing for prompt in TARGET_PROMPTS
        ]
        with torch.no_grad():
            tokens = clip.tokenize(expanded, truncate=True).to(self.device)
            encoded = self._normalized(self.model.encode_text(tokens).float())
            encoded = encoded.reshape(len(missing), len(TARGET_PROMPTS), -1).mean(1)
            encoded = self._normalized(encoded).cpu().numpy()
        self.target_vectors.update(dict(zip(missing, encoded)))

    def _encode_descriptions(self, values):
        missing = sorted(set(values) - set(self.description_vectors))
        if not missing:
            return
        with torch.no_grad():
            tokens = clip.tokenize(missing, truncate=True).to(self.device)
            encoded = self._normalized(self.model.encode_text(tokens).float())
            encoded = encoded.cpu().numpy()
        self.description_vectors.update(dict(zip(missing, encoded)))

    def reset(self, observations):
        self.targets = [normalize_target(item["instruction"]) for item in observations]
        if any(not value for value in self.targets):
            raise ValueError("visual signature verification requires public targets")
        self._encode_targets(self.targets)

    def _similarity(self, scan, viewpoint, text_vector):
        key = f"{scan}_{viewpoint}"
        if key not in self.features:
            raise KeyError(f"CLIP-B/16 feature missing for current panorama: {key}")
        views = np.asarray(self.features[key], dtype=np.float32)
        return float(np.max(views @ text_vector.astype(np.float32)))

    def verify(self, indices, observations, generated_descriptions):
        descriptions = [generated_descriptions[index] for index in indices]
        self._encode_descriptions(descriptions)
        accepted = []
        metadata = {}
        for index in indices:
            observation = observations[index]
            description = generated_descriptions[index]
            target_similarity = self._similarity(
                observation["scan"],
                observation["viewpoint"],
                self.target_vectors[self.targets[index]],
            )
            description_similarity = self._similarity(
                observation["scan"],
                observation["viewpoint"],
                self.description_vectors[description],
            )
            guard = ambiguity_guard_result(
                self.targets[index],
                description,
                target_similarity,
                description_similarity,
                self.target_threshold,
                self.description_threshold,
                self.ambiguity_margin,
            )
            decision = guard["accepted"]
            if decision:
                accepted.append(index)
            metadata[index] = {
                **guard,
                "target_similarity": target_similarity,
                "description_similarity": description_similarity,
                "target_threshold": self.target_threshold,
                "description_threshold": self.description_threshold,
                "feature_source": "current_navigator_panorama_clip_b16",
            }
        return accepted, metadata
