import json
import math
import re
from pathlib import Path

import numpy as np


TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


class TextRouteLengthPredictor:
    """Predict route edges from the natural-language Guide answer only."""

    def __init__(self, model_path, min_edges=1, max_edges=19):
        self.model_path = Path(model_path)
        payload = json.loads(self.model_path.read_text())
        self.model_type = payload.get("model_type")
        self.vocabulary = None
        self.weights = None
        self.tokenizer = None
        self.model = None
        self.device = None
        self.max_length = None
        self.label_mean = None
        self.label_std = None
        if self.model_type == "text_route_length_bow_ridge_v1":
            self.vocabulary = payload["vocabulary"]
            self.weights = np.asarray(payload["weights"], dtype=np.float64)
            if len(self.weights) != len(self.vocabulary) + 5:
                raise ValueError(
                    "text route-length model has inconsistent dimensions"
                )
        elif self.model_type == "text_route_length_distilbert_regression_v1":
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            model_dir = self.model_path.parent / payload["model_dir"]
            self.max_length = int(payload["max_length"])
            self.label_mean = float(payload["label_mean"])
            self.label_std = float(payload["label_std"])
            if self.max_length <= 0 or self.label_std <= 0.0:
                raise ValueError("invalid Transformer route-length metadata")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, local_files_only=True
            )
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self.model.to(self.device)
            self.model.eval()
        else:
            raise ValueError("unsupported text route-length model")
        self.min_edges = min_edges
        self.max_edges = max_edges
        self.last_raw_predictions = []
        self.last_edge_predictions = []

    def _features(self, text):
        tokens = TOKEN_PATTERN.findall(text.lower())
        features = np.zeros(len(self.weights), dtype=np.float64)
        features[0] = 1.0
        features[1] = len(tokens)
        features[2] = len(text)
        features[3] = text.count(",")
        features[4] = text.count(".")
        for token in tokens:
            index = self.vocabulary.get(token)
            if index is not None:
                features[index + 5] += 1.0
        return features

    def _predict_transformer(self, answers):
        import torch

        inputs = self.tokenizer(
            answers,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        # DistilBERT does not consume segment IDs. Transformers 5 tokenizers
        # may emit them even when the Transformers 4 runtime model rejects them.
        inputs.pop("token_type_ids", None)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            normalized = self.model(**inputs).logits.squeeze(-1)
        predictions = (
            normalized.float().cpu().numpy() * self.label_std + self.label_mean
        )
        return [float(prediction) for prediction in predictions]

    def predict(self, answers):
        if self.model_type == "text_route_length_bow_ridge_v1":
            raw_predictions = [
                float(self._features(answer) @ self.weights)
                for answer in answers
            ]
        else:
            raw_predictions = self._predict_transformer(answers)
        edge_predictions = [
            min(
                self.max_edges,
                max(self.min_edges, int(math.floor(prediction + 0.5))),
            )
            for prediction in raw_predictions
        ]
        self.last_raw_predictions = raw_predictions
        self.last_edge_predictions = edge_predictions
        return edge_predictions
