from interface.WTA import WTA


class BudgetedConfidenceWtaModule(WTA):
    """Confidence thresholding with a per-episode dialog budget."""

    def __init__(self, threshold=0.7, budget=4):
        self.threshold = threshold
        self.budget = budget
        self.ask_counts = None

    def wta(self, t, prob, nav_outs):
        if t == 0 or self.ask_counts is None or len(self.ask_counts) != len(prob):
            self.ask_counts = [0] * len(prob)
        max_probs = prob.max(1).values.detach().cpu().tolist()
        decisions = []
        for index, max_prob in enumerate(max_probs):
            ask = max_prob < self.threshold and self.ask_counts[index] < self.budget
            decisions.append(ask)
            if ask:
                self.ask_counts[index] += 1
        return decisions
