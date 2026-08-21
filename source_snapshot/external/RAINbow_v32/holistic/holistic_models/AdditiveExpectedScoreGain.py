import json
from collections import Counter

import torch

from holistic_models.StatefulConfidence import StatefulConfidenceWtaModule


class AdditiveExpectedScoreGainWtaModule:
    """Frozen confidence WTA plus at most one learned positive-gain ASK."""

    def __init__(self, model_path):
        with open(model_path) as handle:
            model = json.load(handle)
        if model.get("model_type") != "additive_ridge_expected_score_gain":
            raise ValueError(f"unsupported additive ESG model: {model.get('model_type')}")
        self.model_path = str(model_path)
        self.feature_names = model["feature_names"]
        self.feature_mean = model["feature_mean"]
        self.feature_scale = model["feature_scale"]
        self.intercept = float(model["intercept"])
        self.weights = model["weights"]
        self.decision_margin = float(model["decision_margin"])
        self.low_confidence_threshold = float(model["low_confidence_threshold"])
        self.max_steps = int(model["max_steps"])
        self.max_extra_asks = int(model.get("max_extra_asks", 1))
        if self.max_extra_asks != 1:
            raise ValueError("V17 causal support requires exactly one maximum extra ASK")
        lengths = {
            len(self.feature_names),
            len(self.feature_mean),
            len(self.feature_scale),
            len(self.weights),
        }
        if len(lengths) != 1:
            raise ValueError("additive ESG model feature arrays have inconsistent lengths")
        if any(float(scale) <= 0 for scale in self.feature_scale):
            raise ValueError("additive ESG feature scales must be positive")
        base = model["base_policy"]
        self.base = StatefulConfidenceWtaModule(
            threshold=float(base["threshold"]),
            cooldown_steps=int(base["cooldown_steps"]),
        )
        self.viewpoint_counts = None
        self.low_confidence_streaks = None
        self.extra_ask_counts = None
        self.last_gains = None
        self.last_features = None
        self.last_base_asks = None
        self.last_additive_asks = None

    def _reset(self, batch_size):
        self.base._reset(batch_size)
        self.viewpoint_counts = [Counter() for _ in range(batch_size)]
        self.low_confidence_streaks = [0] * batch_size
        self.extra_ask_counts = [0] * batch_size

    def _predict(self, features):
        gain = self.intercept
        for index, name in enumerate(self.feature_names):
            standardized = (
                features[name] - float(self.feature_mean[index])
            ) / float(self.feature_scale[index])
            gain += float(self.weights[index]) * standardized
        return gain

    def wta(self, t, prob, nav_outs):
        batch_size = len(prob)
        if (
            t == 0
            or self.viewpoint_counts is None
            or len(self.viewpoint_counts) != batch_size
        ):
            self._reset(batch_size)

        viewpoints = None if nav_outs is None else nav_outs.get("wta_viewpoints")
        if viewpoints is None or len(viewpoints) != batch_size:
            raise ValueError("additive ESG requires current viewpoint context")
        prior_last_asks = list(self.base.last_ask_steps)
        prior_ask_counts = list(self.base.ask_counts)
        base_asks = self.base.wta(t, prob, nav_outs)

        probabilities = prob.detach()
        entropies = (
            torch.distributions.Categorical(probabilities).entropy().cpu().tolist()
        )
        maxima = probabilities.max(dim=1).values.cpu().tolist()
        stops = probabilities[:, 0].cpu().tolist()
        proposed_stops = probabilities.argmax(dim=1).eq(0).cpu().tolist()
        top_values = torch.topk(
            probabilities, k=min(2, probabilities.shape[1]), dim=1
        ).values
        margins = (top_values[:, 0] - top_values[:, -1]).cpu().tolist()
        question_logits = None if nav_outs is None else nav_outs.get("question_logits")
        if question_logits is None:
            question_probabilities = [0.0] * batch_size
        else:
            question_probabilities = (
                torch.softmax(question_logits.detach(), dim=1)[:, 1].cpu().tolist()
            )

        decisions = list(base_asks)
        gains = []
        feature_rows = []
        additive_asks = [False] * batch_size
        for index in range(batch_size):
            viewpoint = viewpoints[index]
            self.viewpoint_counts[index][viewpoint] += 1
            if maxima[index] < self.low_confidence_threshold:
                self.low_confidence_streaks[index] += 1
            else:
                self.low_confidence_streaks[index] = 0
            previous_ask = prior_last_asks[index]
            elapsed = t - previous_ask if previous_ask is not None else t + 1
            features = {
                "entropy": entropies[index],
                "max_probability": maxima[index],
                "stop_probability": stops[index],
                "probability_margin": margins[index],
                "question_probability": question_probabilities[index],
                "step_fraction": t / self.max_steps,
                "ordinary_ask_count": prior_ask_counts[index],
                "steps_since_ordinary_ask": elapsed,
                "viewpoint_visit_count": self.viewpoint_counts[index][viewpoint],
                "low_confidence_streak": self.low_confidence_streaks[index],
            }
            gain = self._predict(features)
            in_cooldown = previous_ask is not None and elapsed <= self.base.cooldown_steps
            add_ask = (
                not bool(base_asks[index])
                and not bool(proposed_stops[index])
                and not in_cooldown
                and self.extra_ask_counts[index] < self.max_extra_asks
                and gain > self.decision_margin
            )
            if add_ask:
                decisions[index] = True
                additive_asks[index] = True
                self.extra_ask_counts[index] += 1
                self.base.last_ask_steps[index] = t
                self.base.ask_counts[index] += 1
            gains.append(gain)
            feature_rows.append(features)

        self.last_gains = gains
        self.last_features = feature_rows
        self.last_base_asks = [bool(value) for value in base_asks]
        self.last_additive_asks = additive_asks
        return decisions
