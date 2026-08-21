import json
from collections import Counter

import torch

from interface.WTA import WTA


class ExpectedScoreGainWtaModule(WTA):
    """Linear online WTA policy trained from matched train-only rollouts."""

    def __init__(self, model_path):
        with open(model_path) as handle:
            model = json.load(handle)
        if model.get("model_type") != "standardized_ridge_expected_score_gain":
            raise ValueError(f"unsupported ESG model: {model.get('model_type')}")
        self.model_path = model_path
        self.feature_names = model["feature_names"]
        self.feature_mean = model["feature_mean"]
        self.feature_scale = model["feature_scale"]
        self.intercept = model["intercept"]
        self.weights = model["weights"]
        self.decision_margin = model["decision_margin"]
        self.cooldown_steps = model["cooldown_steps"]
        self.low_confidence_threshold = model["low_confidence_threshold"]
        self.max_steps = model["max_steps"]
        lengths = {
            len(self.feature_names),
            len(self.feature_mean),
            len(self.feature_scale),
            len(self.weights),
        }
        if len(lengths) != 1:
            raise ValueError("ESG model feature arrays have inconsistent lengths")
        self.last_ask_steps = None
        self.ask_counts = None
        self.viewpoint_counts = None
        self.low_confidence_streaks = None
        self.last_gains = None
        self.last_features = None

    def _reset(self, batch_size):
        self.last_ask_steps = [None] * batch_size
        self.ask_counts = [0] * batch_size
        self.viewpoint_counts = [Counter() for _ in range(batch_size)]
        self.low_confidence_streaks = [0] * batch_size

    def _predict(self, features):
        gain = self.intercept
        for index, name in enumerate(self.feature_names):
            value = features[name]
            standardized = (value - self.feature_mean[index]) / self.feature_scale[index]
            gain += self.weights[index] * standardized
        return gain

    def wta(self, t, prob, nav_outs):
        batch_size = len(prob)
        if t == 0 or self.last_ask_steps is None or len(self.last_ask_steps) != batch_size:
            self._reset(batch_size)

        viewpoints = nav_outs.get("wta_viewpoints") if nav_outs is not None else None
        if viewpoints is None or len(viewpoints) != batch_size:
            raise ValueError("ESG-WTA requires current viewpoint context")
        probabilities = prob.detach()
        entropies = torch.distributions.Categorical(probabilities).entropy().cpu().tolist()
        maxima = probabilities.max(dim=1).values.cpu().tolist()
        stops = probabilities[:, 0].cpu().tolist()
        proposed_stops = probabilities.argmax(dim=1).eq(0).cpu().tolist()
        top_values = torch.topk(
            probabilities, k=min(2, probabilities.shape[1]), dim=1
        ).values
        margins = (top_values[:, 0] - top_values[:, -1]).cpu().tolist()
        question_logits = nav_outs.get("question_logits") if nav_outs is not None else None
        if question_logits is None:
            question_probabilities = [0.0] * batch_size
        else:
            question_probabilities = (
                torch.softmax(question_logits.detach(), dim=1)[:, 1].cpu().tolist()
            )

        decisions = []
        gains = []
        feature_rows = []
        for index in range(batch_size):
            viewpoint = viewpoints[index]
            self.viewpoint_counts[index][viewpoint] += 1
            if maxima[index] < self.low_confidence_threshold:
                self.low_confidence_streaks[index] += 1
            else:
                self.low_confidence_streaks[index] = 0
            last_ask = self.last_ask_steps[index]
            elapsed = t - last_ask if last_ask is not None else t + 1
            features = {
                "entropy": entropies[index],
                "max_probability": maxima[index],
                "stop_probability": stops[index],
                "probability_margin": margins[index],
                "question_probability": question_probabilities[index],
                "step_fraction": t / self.max_steps,
                "ordinary_ask_count": self.ask_counts[index],
                "steps_since_ordinary_ask": elapsed,
                "viewpoint_visit_count": self.viewpoint_counts[index][viewpoint],
                "low_confidence_streak": self.low_confidence_streaks[index],
            }
            gain = self._predict(features)
            in_cooldown = last_ask is not None and elapsed <= self.cooldown_steps
            ask = (
                not proposed_stops[index]
                and not in_cooldown
                and gain > self.decision_margin
            )
            decisions.append(ask)
            gains.append(gain)
            feature_rows.append(features)
            if ask:
                self.last_ask_steps[index] = t
                self.ask_counts[index] += 1
        self.last_gains = gains
        self.last_features = feature_rows
        return decisions
