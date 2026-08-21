from interface.Navigation import Navigation
from interface.WTA import WTA
from interface.AnswerGeneration  import AnswerGeneration
from interface.QuestionGeneration import QuestionGeneration
from interface.Localization import Localization
from interface.GuideAgent import GuideAgent
from holistic_utils.dialog_control import normalize_dialog_text
import numpy as np

class ModularGuide(GuideAgent):
    def __init__(
        self,
        args,
        answer_model: AnswerGeneration,
        localization_model: Localization,
        env_infos: dict,
        goal_description_model: QuestionGeneration = None,
    ):
        super().__init__(args, answer_model, localization_model)
        self.args = args
        self.answer_model = answer_model
        self.localization_model = localization_model
        self.goal_description_model = goal_description_model
        self.localization_metadata = []

        self.shortest_distances = env_infos['shortest_distances']
        self.shortest_paths = env_infos['shortest_paths']
        self.goals_by_instr_id = env_infos['goals_by_instr_id']

    def get_goals(self, instruction_ids):
        return [
            self.goals_by_instr_id[str(instruction_id)]
            for instruction_id in instruction_ids
        ]

    def _choose_path(self, scanId, viewpoint, goal_list):
        distances_all = []
        paths_all = []
        for g in goal_list:
            distances_all.append(self.shortest_distances[scanId][viewpoint][g])
            paths_all.append(self.shortest_paths[scanId][viewpoint][g])
        sorted_indices = np.argsort(distances_all)
        sorted_paths = [paths_all[i] for i in sorted_indices]
        sorted_distances = [distances_all[i] for i in sorted_indices]
        path = sorted_paths[0]
        return path

    ##### Answer Functions #####
    def answer(self, *args, **kwargs):
        if self.answer_model is None:
            raise ValueError("answer_model is not set")
        return self.answer_model.answer(*args, **kwargs)
    
    ##### Localization Functions #####
    def localize(self, scanIds, questions):
        if self.localization_model is None:
            raise ValueError("localization_model is not set")
        predictions = self.localization_model.localize(scanIds, questions)
        self.localization_metadata = getattr(
            self.localization_model, 'last_metadata', []
        )
        return predictions

    def reset_episode(self, batch_size):
        reset = getattr(self.localization_model, "reset_episode", None)
        if reset is not None:
            reset(batch_size)

    def get_safe_goal_descriptions(
        self, scan, viewpoint, all_goals, limit, order_by_distance=True
    ):
        provider = getattr(self.localization_model, "safe_goal_descriptions", None)
        if provider is None:
            return []
        if order_by_distance:
            ordered_goals = sorted(
                all_goals,
                key=lambda goal: self.shortest_distances[scan][viewpoint][goal],
            )
        else:
            ordered_goals = sorted(all_goals)
        return provider(scan, ordered_goals, all_goals, limit)

    def describe_goal_viewpoints(self, scan, goal_viewpoints):
        """Describe Guide-owned goal nodes as deduplicated natural language."""
        if self.goal_description_model is None:
            raise ValueError("goal_description_model is not set")
        goal_viewpoints = list(goal_viewpoints)
        if not goal_viewpoints:
            return []
        descriptions, _ = self.goal_description_model.ask(
            [scan] * len(goal_viewpoints), goal_viewpoints
        )
        unique = {}
        for description in descriptions:
            normalized = normalize_dialog_text(description)
            if normalized and normalized not in unique:
                unique[normalized] = description.strip()
        return list(unique.values())

    def map_caption_matches(self, scan, description):
        provider = getattr(self.localization_model, "map_caption_matches", None)
        if provider is None:
            raise ValueError("localization model does not expose map captions")
        return provider(scan, description)
