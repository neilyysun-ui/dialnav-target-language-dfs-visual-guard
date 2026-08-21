from interface.Navigation import Navigation
from interface.WTA import WTA
from interface.QuestionGeneration import QuestionGeneration
from interface.NavigatorAgent import NavigatorAgent
from holistic_utils.dialog_control import (
    LanguageDFSController,
    extract_target_descriptions,
    normalize_dialog_text,
    strip_target_descriptions,
)

class ModularNavigator(NavigatorAgent):
    def __init__(self, args, navigation_model: Navigation, wta_model: WTA, question_generation_model: QuestionGeneration):
        super().__init__(args)
        self.args = args
        self.navigation_model = navigation_model
        self.wta_model = wta_model
        self.question_generation_model = question_generation_model
        self.visual_signature_verifier = None
        if getattr(args, "navigator_visual_signature_gate", False):
            from holistic_models.VisualSignatureVerifier import VisualSignatureVerifier

            self.visual_signature_verifier = VisualSignatureVerifier(
                args.navigator_visual_signature_features,
                args.navigator_visual_signature_clip_checkpoint,
                args.navigator_visual_signature_target_threshold,
                args.navigator_visual_signature_description_threshold,
                args.navigator_visual_signature_ambiguity_margin,
            )

    ##### Navigation Functions #####
    def set_target_env(self, env_name):
        self.navigation_model.set_target_env(env_name)
    
    def reset_epoch(self):
        self.navigation_model.reset_epoch()
    
    def get_obs(self):
        return self.navigation_model.get_obs()
    
    def set_next_batch(self):
        self.navigation_model.set_next_batch()
    
    def initialize_nav(self, obs):
        self.navigation_model.initialize_nav(obs)
        self.shared_target_descriptions = [set() for _ in obs]
        self.language_dfs = LanguageDFSController(len(obs))
        if self.visual_signature_verifier is not None:
            self.visual_signature_verifier.reset(obs)

    def get_ended(self):
        return self.navigation_model.ended.copy()
    
    def get_next_action(self, nav_idx, obs, suppress_stop_indices=None):
        return self.navigation_model.get_next_action(
            nav_idx,
            obs,
            suppress_stop_indices=suppress_stop_indices,
        )
    
    def navigate(self, next_vp_ids, obs, just_ended, traj):
        return self.navigation_model.navigate(next_vp_ids, obs, just_ended, traj)

    def force_current_stop(self, indices, obs):
        self.navigation_model.force_current_stop(indices, obs)
    
    def update_instruction(self, to_ask_indices, questions, answers, append_behind=False):
        language_dfs_enabled = getattr(self.args, "navigator_language_dfs", False)
        current_obs = self.navigation_model.get_obs() if language_dfs_enabled else None
        for index in to_ask_indices:
            descriptions = extract_target_descriptions(answers[index])
            if descriptions:
                self.shared_target_descriptions[index] = set(descriptions)
                if language_dfs_enabled:
                    self.language_dfs.activate(
                        index, current_obs[index]["viewpoint"], descriptions
                    )
        route_answers = [strip_target_descriptions(answer) for answer in answers]
        self.navigation_model.update_instruction(
            to_ask_indices, questions, route_answers, append_behind
        )

    def language_dfs_step(self, obs, ended_before_step):
        """Choose observed-edge DFS actions and visually verify text STOPs."""
        active = self.language_dfs.active_indices(ended_before_step)
        if not active:
            return [], {}, {}, {}, {}
        descriptions, _ = self.question_generation_model.ask(
            [obs[index]["scan"] for index in active],
            [obs[index]["viewpoint"] for index in active],
        )
        generated = {
            index: normalize_dialog_text(description)
            for index, description in zip(active, descriptions)
        }
        proposed_stops = [
            index
            for index in active
            if self.language_dfs.matches(index, generated[index])
        ]
        accepted_stops = list(proposed_stops)
        visual_metadata = {}
        if proposed_stops and self.visual_signature_verifier is not None:
            accepted_stops, visual_metadata = self.visual_signature_verifier.verify(
                proposed_stops, obs, generated
            )
        accepted_stop_set = set(accepted_stops)
        for index in proposed_stops:
            if index not in accepted_stop_set:
                self.language_dfs.record_rejected_candidate(
                    index,
                    obs[index]["viewpoint"],
                    generated[index],
                    visual_metadata[index],
                )
        stops = []
        moves = {}
        dfs_metadata = {}
        for index, description in zip(active, descriptions):
            neighbors = [
                candidate["viewpointId"] for candidate in obs[index]["candidate"]
            ]
            action, stop, control_metadata = self.language_dfs.step(
                index,
                obs[index]["viewpoint"],
                neighbors,
                description,
                allow_stop=index in accepted_stop_set,
            )
            dfs_metadata[index] = control_metadata
            if stop:
                stops.append(index)
            elif action is not None:
                moves[index] = action
        return stops, moves, generated, visual_metadata, dfs_metadata

    def match_shared_target_descriptions(self, obs, ended_before_step):
        """Match current self-generated scene language to Guide-shared landmarks."""
        candidate_indices = [
            index
            for index, description in enumerate(self.shared_target_descriptions)
            if description and not ended_before_step[index]
        ]
        if not candidate_indices:
            return [], {}, {}
        descriptions, _ = self.question_generation_model.ask(
            [obs[index]["scan"] for index in candidate_indices],
            [obs[index]["viewpoint"] for index in candidate_indices],
        )
        generated = {
            index: normalize_dialog_text(description)
            for index, description in zip(candidate_indices, descriptions)
        }
        matches = [
            index for index in candidate_indices
            if generated[index] in self.shared_target_descriptions[index]
        ]
        visual_metadata = {}
        if matches and self.visual_signature_verifier is not None:
            matches, visual_metadata = self.visual_signature_verifier.verify(
                matches, obs, generated
            )
        return matches, generated, visual_metadata

    ##### WTA Functions #####
    def wta(self, step, nav_probs, nav_outs):
        if self.wta_model is None:
            raise ValueError("wta_model is not set")
        return self.wta_model.wta(step, nav_probs, nav_outs)
    
    def ask(self, *args, **kwargs):
        if self.question_generation_model is None:
            raise ValueError("question_generation_model is not set")
        
        questions = self.question_generation_model.ask(*args, **kwargs)
        return questions

# class ModularNavigatorWta(ModularNavigator):
#     def __init__(self, args, navigation_model: Navigation, wta_model: None, question_generation_model: QuestionGeneration):
#         super().__init__(args, navigation_model, wta_model, question_generation_model)

#     def wta(self):
#         return self.navigation_model.wta()
