import json

from holistic_models.StatefulConfidence import StatefulConfidenceWtaModule


class CounterfactualScheduleWtaModule:
    """Run confidence WTA with at most one registered ASK intervention per episode."""

    def __init__(self, schedule_path):
        with open(schedule_path) as handle:
            schedule = json.load(handle)
        if schedule.get("model_type") != "counterfactual_ask_schedule_v1":
            raise ValueError(
                f"unsupported counterfactual schedule: {schedule.get('model_type')}"
            )
        self.schedule_path = str(schedule_path)
        self.targets = schedule["targets"]
        self.base = StatefulConfidenceWtaModule(
            threshold=float(schedule["base_threshold"]),
            cooldown_steps=int(schedule["cooldown_steps"]),
        )
        self.fired = set()
        self.last_interventions = None

    def wta(self, t, prob, nav_outs):
        decisions = self.base.wta(t, prob, nav_outs)
        instr_ids = None if nav_outs is None else nav_outs.get("wta_instr_ids")
        viewpoints = None if nav_outs is None else nav_outs.get("wta_viewpoints")
        if instr_ids is None or viewpoints is None:
            raise ValueError(
                "counterfactual schedule requires instruction and viewpoint context"
            )
        if len(instr_ids) != len(decisions) or len(viewpoints) != len(decisions):
            raise ValueError("counterfactual schedule context does not match batch")

        interventions = [False] * len(decisions)
        for index, raw_instr_id in enumerate(instr_ids):
            instr_id = str(raw_instr_id)
            target = self.targets.get(instr_id)
            if target is None or int(target["step"]) != t or instr_id in self.fired:
                continue
            if viewpoints[index] != target["viewpoint"]:
                raise RuntimeError(
                    f"{instr_id}: intervention viewpoint drift at step {t}: "
                    f"{viewpoints[index]} != {target['viewpoint']}"
                )
            expected = bool(target["baseline_ask"])
            if bool(decisions[index]) != expected:
                raise RuntimeError(
                    f"{instr_id}: baseline ASK drift at step {t}: "
                    f"{decisions[index]} != {expected}"
                )
            if not bool(target.get("force_ask", True)):
                raise ValueError("v1 counterfactual schedules only support forced ASK")
            if decisions[index]:
                raise ValueError("forced-ASK target must be a baseline no-ASK state")

            decisions[index] = True
            interventions[index] = True
            self.fired.add(instr_id)
            self.base.last_ask_steps[index] = t
            self.base.ask_counts[index] += 1

        self.last_interventions = interventions
        return decisions
