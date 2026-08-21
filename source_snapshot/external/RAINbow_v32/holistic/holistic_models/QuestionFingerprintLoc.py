import json
import os
from pathlib import Path

from holistic_utils.dialog_control import select_safe_target_descriptions


def normalize_question(text):
    return " ".join(text.strip().lower().split())


class QuestionFingerprintLocalization:
    """Invert a deterministic question generator to localize from language alone."""

    def __init__(
        self,
        base_model,
        question_model,
        scans,
        cache_path=None,
        require_base_top_k=0,
        accept_budget=0,
    ):
        self.base_model = base_model
        self.question_model = question_model
        self.args = base_model.args
        self.cache_path = Path(cache_path) if cache_path else None
        if require_base_top_k < 0:
            raise ValueError("require_base_top_k must be non-negative")
        if accept_budget < 0:
            raise ValueError("accept_budget must be non-negative")
        self.require_base_top_k = require_base_top_k
        self.accept_budget = accept_budget
        self.accept_counts = None
        self.cache = self._load_cache()
        self.last_metadata = []
        self._ensure_scans(scans)

    def reset_episode(self, batch_size):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.accept_counts = [0] * batch_size

    def _load_cache(self):
        if self.cache_path is None or not self.cache_path.exists():
            return {"version": 1, "scans": {}}
        with self.cache_path.open() as handle:
            cache = json.load(handle)
        if cache.get("version") != 1 or not isinstance(cache.get("scans"), dict):
            raise ValueError(f"Unsupported question fingerprint cache: {self.cache_path}")
        return cache

    def _save_cache(self):
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + f".{os.getpid()}.tmp")
        with temporary.open("w") as handle:
            json.dump(self.cache, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, self.cache_path)

    def _ensure_scans(self, scans):
        for scan in sorted(set(scans)):
            nodes = sorted(self.question_model.language_env.graphs[scan].nodes())
            cached = self.cache["scans"].get(scan)
            if cached is not None and cached.get("nodes") == nodes:
                continue

            print(f"Building question fingerprints for {scan} ({len(nodes)} nodes)")
            questions = {}
            batch_size = self.question_model.args.batch_size
            for start in range(0, len(nodes), batch_size):
                batch_nodes = nodes[start:start + batch_size]
                generated, _ = self.question_model.ask(
                    [scan] * len(batch_nodes), batch_nodes
                )
                for node, question in zip(batch_nodes, generated):
                    key = normalize_question(question)
                    questions.setdefault(key, []).append(node)
            self.cache["scans"][scan] = {
                "nodes": nodes,
                "questions": questions,
            }
            self._save_cache()

    def localize(self, scan_ids, questions):
        if self.require_base_top_k:
            return self._localize_with_base_support(scan_ids, questions)

        predictions = [None] * len(questions)
        candidates = []
        unresolved = []
        metadata = []
        for index, (scan, question) in enumerate(zip(scan_ids, questions)):
            matches = self.cache["scans"][scan]["questions"].get(
                normalize_question(question), []
            )
            candidates.append(matches)
            if len(matches) == 1:
                predictions[index] = matches[0]
                metadata.append({"source": "fingerprint", "candidate_count": 1})
            else:
                unresolved.append(index)
                metadata.append({
                    "source": "fallback",
                    "candidate_count": len(matches),
                })

        if unresolved:
            fallback = self.base_model.localize(
                [scan_ids[index] for index in unresolved],
                [questions[index] for index in unresolved],
            )
            distances = self.question_model.language_env.shortest_distances
            for index, base_prediction in zip(unresolved, fallback):
                matches = candidates[index]
                if matches:
                    predictions[index] = min(
                        matches,
                        key=lambda node: distances[scan_ids[index]][base_prediction][node],
                    )
                    metadata[index]["source"] = "fingerprint_collision"
                else:
                    predictions[index] = base_prediction

        self.last_metadata = metadata
        return predictions

    def _localize_with_base_support(self, scan_ids, questions):
        """Accept a unique fingerprint only when frozen base top-k supports it."""
        if self.accept_budget and (
            self.accept_counts is None
            or len(self.accept_counts) != len(questions)
        ):
            raise RuntimeError(
                "budgeted QFP localization requires reset_episode for this batch"
            )
        predictions = list(self.base_model.localize(scan_ids, questions))
        base_metadata = getattr(self.base_model, "last_metadata", [])
        if len(base_metadata) != len(questions):
            raise ValueError(
                "base top-k support requires per-item localization metadata"
            )

        metadata = []
        for index, (scan, question) in enumerate(zip(scan_ids, questions)):
            base_prediction = predictions[index]
            item = dict(base_metadata[index])
            top_viewpoints = item.get("top_viewpoints")
            if not isinstance(top_viewpoints, list):
                raise ValueError("base top-k support requires top_viewpoints")

            matches = self.cache["scans"][scan]["questions"].get(
                normalize_question(question), []
            )
            proposal = matches[0] if len(matches) == 1 else None
            supported = proposal in top_viewpoints[: self.require_base_top_k]
            budget_exhausted = (
                supported
                and self.accept_budget > 0
                and self.accept_counts[index] >= self.accept_budget
            )
            accepted = supported and not budget_exhausted
            count_before = (
                self.accept_counts[index]
                if self.accept_counts is not None
                else 0
            )
            if accepted and self.accept_budget:
                self.accept_counts[index] += 1
            count_after = (
                self.accept_counts[index]
                if self.accept_counts is not None
                else count_before
            )
            item.update({
                "source": (
                    "qfp_gtl_supported"
                    if accepted
                    else (
                        "gtl_qfp_budget_exhausted"
                        if budget_exhausted
                        else (
                            "gtl_qfp_collision"
                            if len(matches) > 1
                            else "gtl_qfp_unmatched"
                            if proposal is None
                            else "gtl_qfp_unsupported"
                        )
                    )
                ),
                "candidate_count": len(matches),
                "qfp_proposal": proposal,
                "qfp_supported": supported,
                "qfp_support_top_k": self.require_base_top_k,
                "qfp_accept_budget": self.accept_budget,
                "qfp_budget_exhausted": budget_exhausted,
                "qfp_accept_count_before": count_before,
                "qfp_accept_count_after": count_after,
                "gtl_prediction": base_prediction,
                "lock_temporal_rerank": accepted,
            })
            if accepted:
                predictions[index] = proposal
                proposal_rank = top_viewpoints.index(proposal)
                top_probabilities = item.get("top_probabilities", [])
                item["qfp_gtl_rank"] = proposal_rank + 1
                item["qfp_gtl_probability"] = (
                    top_probabilities[proposal_rank]
                    if proposal_rank < len(top_probabilities)
                    else None
                )
            metadata.append(item)

        self.last_metadata = metadata
        return predictions

    def safe_goal_descriptions(self, scan, ordered_goals, all_goals, limit):
        """Return descriptions whose complete collision sets contain only goals."""
        if self.require_base_top_k:
            return []
        return select_safe_target_descriptions(
            self.cache["scans"][scan]["questions"],
            ordered_goals,
            all_goals,
            limit,
        )

    def map_caption_matches(self, scan, description):
        """Return all scan nodes that share the normalized generated caption."""
        return list(
            self.cache["scans"][scan]["questions"].get(
                normalize_question(description), []
            )
        )
