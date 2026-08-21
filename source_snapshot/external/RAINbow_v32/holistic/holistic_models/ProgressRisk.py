import json
from collections import Counter

import torch

from interface.WTA import WTA


class ProgressRiskWtaModule(WTA):
    """Ask when an online linear head predicts a non-progress action."""

    def __init__(self, model_path):
        with open(model_path) as handle:
            model = json.load(handle)
        if model.get("model_type") != "standardized_ridge_progress_risk":
            raise ValueError(f"unsupported progress-risk model: {model.get('model_type')}")
        self.model_path = model_path
        self.feature_names = model["feature_names"]
        self.feature_mean = model["feature_mean"]
        self.feature_scale = model["feature_scale"]
        self.intercept = model["intercept"]
        self.weights = model["weights"]
        self.decision_threshold = model["decision_threshold"]
        self.confidence_fallback_threshold = model.get(
            "confidence_fallback_threshold"
        )
        self.cooldown_steps = model["cooldown_steps"]
        self.low_confidence_threshold = model["low_confidence_threshold"]
        self.max_steps = model["max_steps"]
        self.last_ask_steps = None
        self.ask_counts = None
        self.viewpoint_counts = None
        self.low_confidence_streaks = None
        self.last_risks = None
        self.last_features = None
        lengths = {
            len(self.feature_names),
            len(self.feature_mean),
            len(self.feature_scale),
            len(self.weights),
        }
        if len(lengths) != 1:
            raise ValueError("progress-risk model feature arrays have inconsistent lengths")

    def _reset(self, batch_size):
        self.last_ask_steps = [None] * batch_size
        self.ask_counts = [0] * batch_size
        self.viewpoint_counts = [Counter() for _ in range(batch_size)]
        self.low_confidence_streaks = [0] * batch_size

    def _predict(self, features):
        result = self.intercept
        for index, name in enumerate(self.feature_names):
            result += self.weights[index] * (
                (features[name] - self.feature_mean[index]) / self.feature_scale[index]
            )
        return result

    def wta(self, t, prob, nav_outs):
        batch_size = len(prob)
        if t == 0 or self.last_ask_steps is None or len(self.last_ask_steps) != batch_size:
            self._reset(batch_size)
        viewpoints = nav_outs.get("wta_viewpoints")
        next_viewpoints = nav_outs.get("wta_next_viewpoints")
        if viewpoints is None or next_viewpoints is None:
            raise ValueError("progress-risk WTA requires current and next viewpoints")
        probabilities = prob.detach()
        entropy = torch.distributions.Categorical(probabilities).entropy().cpu().tolist()
        maximum = probabilities.max(dim=1).values.cpu().tolist()
        stop = probabilities[:, 0].cpu().tolist()
        proposed_stops = probabilities.argmax(dim=1).eq(0).cpu().tolist()
        question_logits = nav_outs.get("question_logits")
        question = (
            torch.softmax(question_logits.detach(), dim=1)[:, 1].cpu().tolist()
            if question_logits is not None
            else [0.0] * batch_size
        )
        decisions = []
        risks = []
        rows = []
        for index in range(batch_size):
            current = viewpoints[index]
            next_viewpoint = next_viewpoints[index]
            self.viewpoint_counts[index][current] += 1
            if maximum[index] < self.low_confidence_threshold:
                self.low_confidence_streaks[index] += 1
            else:
                self.low_confidence_streaks[index] = 0
            last_ask = self.last_ask_steps[index]
            elapsed = t - last_ask if last_ask is not None else t + 1
            features = {
                "entropy": entropy[index],
                "max_probability": maximum[index],
                "stop_probability": stop[index],
                "question_probability": question[index],
                "step_fraction": t / self.max_steps,
                "ordinary_ask_count": self.ask_counts[index],
                "steps_since_ordinary_ask": elapsed,
                "viewpoint_visit_count": self.viewpoint_counts[index][current],
                "next_viewpoint_visit_count": self.viewpoint_counts[index][next_viewpoint],
                "low_confidence_streak": self.low_confidence_streaks[index],
            }
            risk = self._predict(features)
            in_cooldown = last_ask is not None and elapsed <= self.cooldown_steps
            confidence_fallback = (
                self.confidence_fallback_threshold is not None
                and maximum[index] < self.confidence_fallback_threshold
            )
            ask = (
                not proposed_stops[index]
                and not in_cooldown
                and (risk >= self.decision_threshold or confidence_fallback)
            )
            decisions.append(ask)
            risks.append(risk)
            rows.append(features)
            if ask:
                self.last_ask_steps[index] = t
                self.ask_counts[index] += 1
        self.last_risks = risks
        self.last_features = rows
        return decisions
