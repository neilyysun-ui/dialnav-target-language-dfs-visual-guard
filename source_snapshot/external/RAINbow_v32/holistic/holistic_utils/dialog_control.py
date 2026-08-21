TARGET_DESCRIPTION_PREFIX = "The target scene may match one of these descriptions: "
TARGET_DESCRIPTION_SEPARATOR = " Another valid target view can be described as: "
TARGET_DESCRIPTION_BLOCK_PREFIX = f" {TARGET_DESCRIPTION_PREFIX}"


def normalize_dialog_text(text):
    return " ".join(text.strip().lower().split())


def append_target_descriptions(answer, descriptions):
    """Append plain-language target landmarks to a Guide answer."""
    cleaned = [description.strip() for description in descriptions if description.strip()]
    if not cleaned:
        return answer
    rendered = TARGET_DESCRIPTION_SEPARATOR.join(cleaned)
    return f"{answer}{TARGET_DESCRIPTION_BLOCK_PREFIX}{rendered}"


def extract_target_descriptions(answer):
    """Extract target landmarks previously stated in plain language."""
    if TARGET_DESCRIPTION_BLOCK_PREFIX in answer:
        rendered = answer.rsplit(TARGET_DESCRIPTION_BLOCK_PREFIX, 1)[1].strip()
    elif TARGET_DESCRIPTION_PREFIX in answer:
        rendered = answer.rsplit(TARGET_DESCRIPTION_PREFIX, 1)[1].strip()
    else:
        return []
    return [
        normalize_dialog_text(description)
        for description in rendered.split(TARGET_DESCRIPTION_SEPARATOR)
        if description.strip()
    ]


def strip_target_descriptions(answer):
    """Remove controller-only target landmarks from the route-model input."""
    if TARGET_DESCRIPTION_BLOCK_PREFIX in answer:
        return answer.rsplit(TARGET_DESCRIPTION_BLOCK_PREFIX, 1)[0]
    if TARGET_DESCRIPTION_PREFIX in answer:
        return answer.rsplit(TARGET_DESCRIPTION_PREFIX, 1)[0].rstrip()
    return answer


def select_safe_target_descriptions(
    question_groups, ordered_goals, all_goals, limit
):
    """Select target descriptions whose entire collision sets are goals."""
    goal_set = set(all_goals)
    node_to_description = {
        node: description
        for description, nodes in question_groups.items()
        for node in nodes
    }
    safe = []
    for goal in ordered_goals:
        description = node_to_description.get(goal)
        if description is None or description in safe:
            continue
        if set(question_groups[description]).issubset(goal_set):
            safe.append(description)
            if len(safe) == limit:
                break
    return safe


def select_dialog_indices(ask, ended_before_step, ended_this_step, proposed_stop):
    """Select active episodes, allowing a newly proposed STOP to be verified."""
    return [
        index
        for index, should_ask in enumerate(ask)
        if should_ask
        and not ended_before_step[index]
        and (not ended_this_step[index] or proposed_stop[index])
    ]


def select_gt_progress_asks(
    scan_ids,
    viewpoints,
    next_viewpoints,
    goals,
    shortest_distances,
    tolerance=1e-6,
):
    """Oracle asks when the unassisted action makes no progress to a goal."""
    decisions = []
    for scan, current, next_viewpoint, episode_goals in zip(
        scan_ids, viewpoints, next_viewpoints, goals
    ):
        if current in episode_goals or next_viewpoint is None:
            decisions.append(True)
            continue
        current_distance = min(
            shortest_distances[scan][current][goal] for goal in episode_goals
        )
        next_distance = min(
            shortest_distances[scan][next_viewpoint][goal]
            for goal in episode_goals
        )
        decisions.append(next_distance >= current_distance - tolerance)
    return decisions


def select_stop_rejection_indices(
    dialog_indices,
    proposed_stop,
    answers,
    goal_confirmation,
):
    """Reject a proposed STOP when the Guide's language says to continue."""
    return [
        index
        for index in dialog_indices
        if proposed_stop[index]
        and answers[index] != goal_confirmation
    ]


def select_goal_confirmation_indices(
    dialog_indices,
    proposed_stop,
    localized_viewpoints,
    goals,
    require_proposed_stop=False,
    stop_probabilities=None,
    min_stop_probability=0.0,
    localization_confidences=None,
    min_localization_confidence=0.0,
    min_ordinary_localization_confidence=0.0,
    localization_margins=None,
    min_localization_margin=0.0,
):
    """Confirm a goal only when the requested independent evidence agrees."""
    return [
        index
        for index in dialog_indices
        if localized_viewpoints[index] in goals[index]
        and (not require_proposed_stop or proposed_stop[index])
        and (
            stop_probabilities is None
            or stop_probabilities[index] >= min_stop_probability
        )
        and (
            localization_confidences is None
            or localization_confidences[index] >= min_localization_confidence
        )
        and (
            proposed_stop[index]
            or localization_confidences is None
            or localization_confidences[index]
            >= min_ordinary_localization_confidence
        )
        and (
            localization_margins is None
            or localization_margins[index] >= min_localization_margin
        )
    ]


def select_temporal_goal_contradiction_veto_indices(
    dialog_indices,
    proposed_stop,
    raw_localized_viewpoints,
    temporal_localized_viewpoints,
    goals,
    raw_confidences,
    min_raw_confidence,
):
    """Prevent a temporal prior alone from creating a contradicted STOP."""
    return [
        index
        for index in dialog_indices
        if not proposed_stop[index]
        and temporal_localized_viewpoints[index] in goals[index]
        and raw_localized_viewpoints[index] not in goals[index]
        and raw_confidences[index] >= min_raw_confidence
    ]


def select_temporal_stop_goal_override_indices(
    dialog_indices,
    proposed_stop,
    raw_localized_viewpoints,
    temporal_localized_viewpoints,
    goals,
    raw_confidences,
    min_raw_confidence,
):
    """Prefer strong current goal evidence during an existing STOP check."""
    return [
        index
        for index in dialog_indices
        if proposed_stop[index]
        and raw_localized_viewpoints[index] in goals[index]
        and temporal_localized_viewpoints[index] not in goals[index]
        and raw_confidences[index] >= min_raw_confidence
    ]


class RouteEndScheduler:
    """Schedule a verification dialog when the latest guided route should end."""

    def __init__(self, batch_size):
        self.deadlines = [None] * batch_size

    def due(self, step):
        return [deadline == step for deadline in self.deadlines]

    def active(self, step):
        return [
            deadline is not None and step < deadline
            for deadline in self.deadlines
        ]

    def update(self, step, indices, seen_paths):
        for index in indices:
            edge_count = max(1, len(seen_paths[index]) - 1)
            self.deadlines[index] = step + edge_count

    def update_edge_counts(self, step, indices, edge_counts):
        if len(indices) != len(edge_counts):
            raise ValueError("route-end indices and edge counts must align")
        for index, edge_count in zip(indices, edge_counts):
            self.deadlines[index] = step + max(1, int(edge_count))

    def clear(self, indices):
        for index in indices:
            self.deadlines[index] = None


def select_route_end_verifications(
    due,
    stop_probabilities,
    min_stop_probability,
    max_action_probabilities=None,
    min_stop_to_max_ratio=0.0,
):
    """Gate route-end dialogs with absolute and relative STOP evidence."""
    if max_action_probabilities is None:
        max_action_probabilities = [1.0] * len(stop_probabilities)
    if not (
        len(due)
        == len(stop_probabilities)
        == len(max_action_probabilities)
    ):
        raise ValueError("route-end evidence arrays must align")
    return [
        bool(
            is_due
            and stop_probability >= min_stop_probability
            and stop_probability
            >= min_stop_to_max_ratio * max(max_action_probability, 1e-12)
        )
        for is_due, stop_probability, max_action_probability in zip(
            due, stop_probabilities, max_action_probabilities
        )
    ]


class OrdinaryAskCooldown:
    """Apply a per-episode cooldown without counting independent STOP checks."""

    def __init__(self, batch_size, cooldown_steps):
        self.cooldown_steps = cooldown_steps
        self.last_ask_steps = [None] * batch_size

    def filter(self, step, decisions, proposed_stops):
        filtered = []
        for index, decision in enumerate(decisions):
            if proposed_stops[index]:
                filtered.append(False)
                continue
            last_ask = self.last_ask_steps[index]
            in_cooldown = (
                last_ask is not None
                and step - last_ask <= self.cooldown_steps
            )
            accepted = bool(decision) and not in_cooldown
            filtered.append(accepted)
            if accepted:
                self.last_ask_steps[index] = step
        return filtered


class StopRecoveryBudget:
    """Bound rejected STOP recovery attempts independently per episode."""

    def __init__(self, batch_size, max_rejections=None):
        self.max_rejections = max_rejections
        self.rejection_counts = [0] * batch_size

    def partition(self, proposed_stop):
        verifiable = proposed_stop.copy()
        skipped = []
        if self.max_rejections is None:
            return verifiable, skipped
        for index, proposed in enumerate(proposed_stop):
            if proposed and self.rejection_counts[index] >= self.max_rejections:
                verifiable[index] = False
                skipped.append(index)
        return verifiable, skipped

    def record_rejections(self, indices):
        for index in indices:
            self.rejection_counts[index] += 1


class LanguageDFSController:
    """Explore observed graph edges until current scene language matches a target."""

    def __init__(self, batch_size):
        self.states = [None] * batch_size
        self.disabled = [False] * batch_size

    def activate(self, index, viewpoint, descriptions):
        if self.disabled[index]:
            return
        normalized = {
            normalize_dialog_text(description)
            for description in descriptions
            if description.strip()
        }
        if not normalized:
            raise ValueError("language DFS requires at least one target description")
        self.states[index] = {
            "stack": [viewpoint],
            "visited": {viewpoint},
            "parents": {viewpoint: None},
            "descriptions": normalized,
            "rejected_candidates": {},
            "recovery_target": None,
            "recovery_route": [],
            "recovery_metadata": None,
        }

    def active_indices(self, ended):
        return [
            index
            for index, state in enumerate(self.states)
            if state is not None and not ended[index]
        ]

    def matches(self, index, current_description):
        state = self.states[index]
        if state is None:
            raise ValueError(f"language DFS episode {index} is not active")
        return normalize_dialog_text(current_description) in state["descriptions"]

    def record_rejected_candidate(
        self,
        index,
        viewpoint,
        current_description,
        visual_metadata,
    ):
        """Remember only exact language matches rejected by the hard CLIP gate."""
        state = self.states[index]
        if state is None or not self.matches(index, current_description):
            raise ValueError("recovery candidates require an active exact match")
        candidate = {
            "viewpoint": viewpoint,
            "description": normalize_dialog_text(current_description),
            "target_similarity": float(visual_metadata["target_similarity"]),
            "description_similarity": float(
                visual_metadata["description_similarity"]
            ),
            "target_threshold": float(visual_metadata["target_threshold"]),
            "description_threshold": float(
                visual_metadata["description_threshold"]
            ),
            "feature_source": visual_metadata["feature_source"],
            "base_accepted": bool(visual_metadata.get("base_accepted", False)),
            "target_mentioned": bool(
                visual_metadata.get("target_mentioned", False)
            ),
            "ambiguity_guard_required": bool(
                visual_metadata.get("ambiguity_guard_required", False)
            ),
            "max_normalized_evidence": float(
                visual_metadata.get("max_normalized_evidence", 0.0)
            ),
            "ambiguity_margin": float(
                visual_metadata.get("ambiguity_margin", 1.0)
            ),
        }
        previous = state["rejected_candidates"].get(viewpoint)
        if previous is None or self._candidate_key(candidate, {candidate["description"]: 1}) > self._candidate_key(
            previous, {previous["description"]: 1}
        ):
            state["rejected_candidates"][viewpoint] = candidate

    @staticmethod
    def _candidate_key(candidate, description_counts):
        target_threshold = max(candidate["target_threshold"], 1e-12)
        description_threshold = max(candidate["description_threshold"], 1e-12)
        target_normalized = candidate["target_similarity"] / target_threshold
        description_normalized = (
            candidate["description_similarity"] / description_threshold
        )
        return (
            candidate.get("target_mentioned", False),
            description_counts[candidate["description"]] == 1,
            min(target_normalized, description_normalized),
            target_normalized + description_normalized,
            candidate["target_similarity"],
            candidate["description_similarity"],
            candidate["viewpoint"],
        )

    def _start_recovery(self, index, viewpoint, neighbor_set):
        state = self.states[index]
        candidates = list(state["rejected_candidates"].values())
        if not candidates:
            self.states[index] = None
            self.disabled[index] = True
            return None, False, {
                "mode": "ordinary_policy_fallback",
                "candidate_count": 0,
            }

        description_counts = {}
        for candidate in candidates:
            description = candidate["description"]
            description_counts[description] = description_counts.get(description, 0) + 1
        selected = max(
            candidates,
            key=lambda candidate: self._candidate_key(
                candidate, description_counts
            ),
        )
        route = []
        cursor = selected["viewpoint"]
        while cursor is not None:
            route.append(cursor)
            cursor = state["parents"][cursor]
        route.reverse()
        if not route or route[0] != viewpoint:
            raise ValueError("exhaustive recovery must begin at the DFS root")

        selected = dict(selected)
        selected.update(
            {
                "mode": "exhaustive_evidence_recovery",
                "candidate_count": len(candidates),
                "unique_description": (
                    description_counts[selected["description"]] == 1
                ),
            }
        )
        state["recovery_target"] = selected["viewpoint"]
        state["recovery_route"] = route[1:]
        state["recovery_metadata"] = selected
        return self._recovery_step(index, viewpoint, neighbor_set)

    def _recovery_step(self, index, viewpoint, neighbor_set):
        state = self.states[index]
        target = state["recovery_target"]
        metadata = dict(state["recovery_metadata"])
        if viewpoint == target:
            metadata["mode"] = "exhaustive_evidence_stop"
            self.states[index] = None
            return None, True, metadata
        if not state["recovery_route"]:
            raise ValueError("recovery route ended before its selected candidate")
        action = state["recovery_route"].pop(0)
        if action not in neighbor_set:
            raise ValueError(
                f"recovery cannot follow an unobserved edge: {viewpoint} -> {action}"
            )
        metadata["mode"] = "exhaustive_evidence_recovery"
        return action, False, metadata

    def step(
        self,
        index,
        viewpoint,
        neighbors,
        current_description,
        allow_stop=True,
    ):
        state = self.states[index]
        if state is None:
            raise ValueError(f"language DFS episode {index} is not active")
        neighbor_set = set(neighbors)
        if state["recovery_target"] is not None:
            return self._recovery_step(index, viewpoint, neighbor_set)
        if state["stack"][-1] != viewpoint:
            raise ValueError(
                f"language DFS state mismatch for episode {index}: "
                f"expected {state['stack'][-1]}, observed {viewpoint}"
            )

        if self.matches(index, current_description) and allow_stop:
            self.states[index] = None
            return None, True, {"mode": "strict_visual_stop"}

        for neighbor in sorted(neighbor_set - state["visited"]):
            state["visited"].add(neighbor)
            state["parents"][neighbor] = viewpoint
            state["stack"].append(neighbor)
            return neighbor, False, {"mode": "dfs_explore"}

        state["stack"].pop()
        if not state["stack"]:
            return self._start_recovery(index, viewpoint, neighbor_set)
        parent = state["stack"][-1]
        if parent not in neighbor_set:
            raise ValueError(
                f"language DFS cannot backtrack along an observed edge: "
                f"{viewpoint} -> {parent}"
            )
        return parent, False, {"mode": "dfs_backtrack"}
