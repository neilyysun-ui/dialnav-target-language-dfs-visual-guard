from parser import parse_args
import torch
from holistic_utils.distributed import init_distributed, is_default_gpu
from holistic_utils.misc import set_random_seed
from holistic_utils.data_utils import (
    construct_instrs,
    construct_instrs_universal,
    split_agent_instruction_data,
)
from holistic_utils.dialog_control import (
    RouteEndScheduler,
    OrdinaryAskCooldown,
    StopRecoveryBudget,
    append_target_descriptions,
    select_dialog_indices,
    select_gt_progress_asks,
    select_goal_confirmation_indices,
    select_route_end_verifications,
    select_stop_rejection_indices,
    select_temporal_goal_contradiction_veto_indices,
    select_temporal_stop_goal_override_indices,
)
from holistic_utils.temporal_localization import TemporalLocalizationReranker
from holistic_models.ScaleVLN.ScaleVLN import ScaleVLNModel
from holistic_models.DST.DST import DST
from ModularNavigator import ModularNavigator
from ModularGuide import ModularGuide
from holistic_models.FixedInterval import FixedIntervalWtaModule
from holistic_models.ConfidenceThresholding import ConfidenceThresholdingWtaModule
from holistic_models.BudgetedConfidence import BudgetedConfidenceWtaModule
from holistic_models.StatefulConfidence import StatefulConfidenceWtaModule
from holistic_models.ExpectedScoreGain import ExpectedScoreGainWtaModule
from holistic_models.AdditiveExpectedScoreGain import AdditiveExpectedScoreGainWtaModule
from holistic_models.ProgressRisk import ProgressRiskWtaModule
from holistic_models.CounterfactualSchedule import CounterfactualScheduleWtaModule
from holistic_models.TextRouteLength import TextRouteLengthPredictor
from holistic_models.FixedResponse import FixedAnswerGeneration, FixedQuestionGeneration
from holistic_models.LANA.LANA import LANA
from holistic_models.GCNLoc.GCNLoc import GCNLocModel
from holistic_models.GTL.GTL import GraphVlnAgentModel
from holistic_models.QuestionFingerprintLoc import QuestionFingerprintLocalization
import time
import numpy as np
from evaluator import Evaluator
import copy
import os
import json
import random
from transformers import logging
import sys
logging.set_verbosity_error()

GOAL_CONFIRMATION = (
    "You are already at the target location. Stop here now; "
    "do not move anywhere else."
)
LANGUAGE_DFS_GUIDANCE = (
    "Explore adjacent rooms systematically. Stop only when your current "
    "surroundings exactly match one of the target scene descriptions."
)


def auxiliary_inference_without_rng_side_effects(function, *args, **kwargs):
    state = capture_rng_state()
    try:
        return function(*args, **kwargs)
    finally:
        restore_rng_state(state)

def get_tokenizer():
    from transformers import AutoTokenizer
    cfg_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(cfg_name)
    return tokenizer

def load_instruction_data(args, target_envs, tokenizer):
    env_instructions = {}
    for split in target_envs:
        if split == "val_seen":
            annotation_paths = args.val_seen_anno_paths
        elif split == "val_unseen":
            annotation_paths = args.val_unseen_anno_paths
        elif split == "test":
            annotation_paths = args.test_anno_paths
        else:
            raise ValueError(f"Invalid split: {split}")
        
        annotation_paths = annotation_paths.split(",")
        instruction_data = construct_instrs(annotation_paths, tokenizer, args.max_instr_len)
        print(f"Loaded instruction data for split: {split} ({annotation_paths}) with length: {len(instruction_data)}")
        env_instructions[split] = instruction_data
    return env_instructions

def load_instruction_data_universal(args, target_envs, tokenizer):
    env_instructions = {}

    if args.benchmark in ['cvdn', 'dialnav']:
        prefix = "target : "
    else:
        prefix = ""

    for split in target_envs:
        if split == "val_seen":
            annotation_paths = args.val_seen_anno_paths
        elif split == "val_unseen":
            annotation_paths = args.val_unseen_anno_paths
        elif split == "test":
            annotation_paths = args.test_anno_paths
        else:
            raise ValueError(f"Invalid split: {split}")

        annotation_paths = annotation_paths.split(",")
        instruction_data = construct_instrs_universal(annotation_paths, tokenizer, args.max_instr_len, prefix)
        print(f"Loaded instruction data for split: {split} ({annotation_paths}) with length: {len(instruction_data)}")
        env_instructions[split] = instruction_data
    return env_instructions

def dialog_setup(benchmark):
    if benchmark == 'cvdn':
        return True
    elif benchmark == 'dialnav':
        return True
    else:
        return False

def dialNav(navigator, 
            guide,
            mode,
            max_action_len=50, update_answer_behind=False):
    navigator.set_next_batch()
    obs = navigator.get_obs()
    batch_size = len(obs)
    goals = guide.get_goals([ob['instr_id'] for ob in obs])
    guide.reset_episode(batch_size)


    traj = [{
            'scan': ob['scan'],
            'start_pano': ob['viewpoint'],
            # 'gt_path': ob['gt_path'],
            'end_panos': goals[idx],
            'target': ob['instruction'],
            'instr_id': ob['instr_id'],
            'path': [[ob['viewpoint']]],
            'navigation_detail': []
        } for idx, ob in enumerate(obs)]
    navigator.initialize_nav(obs)

    ask = np.array([False] * batch_size)


    question_seen_path = None
    answer_seen_path = None
    route_end_scheduler = RouteEndScheduler(batch_size)
    text_route_length = None
    if guide.args.navigator_text_route_end_model:
        if guide.args.guide_verify_route_end:
            raise ValueError(
                "exact Guide-path and text-only route-end scheduling are mutually exclusive"
            )
        text_route_length = TextRouteLengthPredictor(
            guide.args.navigator_text_route_end_model
        )
    recovery_route_scheduler = RouteEndScheduler(batch_size)
    max_stop_rejections = guide.args.guide_max_stop_rejections
    stop_recovery_budget = StopRecoveryBudget(
        batch_size,
        max_rejections=(
            None if max_stop_rejections < 0 else max_stop_rejections
        ),
    )
    gt_timing_cooldown = OrdinaryAskCooldown(
        batch_size, guide.args.guide_gt_ask_timing_cooldown
    )
    temporal_localization = None
    if guide.args.guide_temporal_loc_rerank:
        temporal_localization = TemporalLocalizationReranker(
            batch_size,
            guide.shortest_distances,
            weight=guide.args.guide_temporal_loc_rerank_weight,
            top_k=guide.args.guide_temporal_loc_rerank_top_k,
        )
    for step in range(max_action_len):
        ended_before_this_step = navigator.get_ended()
        recovery_route_active = np.logical_and(
            recovery_route_scheduler.active(step),
            np.logical_not(ended_before_this_step),
        )
        recovery_route_indices = np.flatnonzero(
            recovery_route_active
        ).tolist()
        next_vp_ids, ended, nav_probs, instrucion_for_this_nav, nav_outs = navigator.get_next_action(
            step,
            obs,
            suppress_stop_indices=recovery_route_indices,
        )
        next_vp_ids_before_dialog = copy.deepcopy(next_vp_ids)
        nav_probs_before_dialog = nav_probs.detach().clone()
        question_probs_before_dialog = None
        if 'question_logits' in nav_outs:
            question_probs_before_dialog = torch.softmax(
                nav_outs['question_logits'].detach(), dim=1
            )[:, 1].cpu()

        scanIds = [obs[i]['scan'] for i in range(batch_size)]
        viewpoints = [obs[i]['viewpoint'] for i in range(batch_size)]
        target_description_stop_indices = []
        current_scene_descriptions = {}
        target_description_sources = {}
        visual_signature_metadata = {}
        map_caption_ambiguity_veto_indices = []
        language_dfs_active = []
        if guide.args.navigator_language_dfs:
            language_dfs_active = navigator.language_dfs.active_indices(
                ended_before_this_step
            )
        elif guide.args.guide_share_target_description:
            (
                target_description_stop_indices,
                current_scene_descriptions,
                visual_signature_metadata,
            ) = auxiliary_inference_without_rng_side_effects(
                navigator.match_shared_target_descriptions,
                obs,
                ended_before_this_step,
            )
            if guide.args.navigator_map_caption_ambiguity_veto:
                retained_stop_indices = []
                for index in target_description_stop_indices:
                    matches = guide.map_caption_matches(
                        scanIds[index], current_scene_descriptions[index]
                    )
                    unique_at_current = matches == [viewpoints[index]]
                    visual_signature_metadata[index][
                        'map_caption_match_count'
                    ] = len(matches)
                    visual_signature_metadata[index][
                        'map_caption_unique_at_current'
                    ] = unique_at_current
                    visual_signature_metadata[index][
                        'map_caption_ambiguity_veto'
                    ] = not unique_at_current
                    if unique_at_current:
                        retained_stop_indices.append(index)
                    else:
                        map_caption_ambiguity_veto_indices.append(index)
                        visual_signature_metadata[index]['accepted'] = False
                target_description_stop_indices = retained_stop_indices

        ## details
        nav_probs_cache = nav_probs.clone()
        c = torch.distributions.Categorical(nav_probs)
        c_cache = torch.distributions.Categorical(nav_probs_cache)
        nav_outs['wta_viewpoints'] = viewpoints
        nav_outs['wta_next_viewpoints'] = next_vp_ids_before_dialog
        nav_outs['wta_instr_ids'] = [str(ob['instr_id']) for ob in obs]

        if mode == 'navonly':
            ask = np.array([False] * batch_size)
        else:
            ask = navigator.wta(step, nav_probs, nav_outs)
        ordinary_wta_ask = np.array(ask, dtype=bool)
        learned_wta_values = getattr(
            navigator.wta_model,
            'last_gains',
            getattr(navigator.wta_model, 'last_risks', None),
        )
        counterfactual_interventions = getattr(
            navigator.wta_model, 'last_interventions', None
        )
        additive_wta_asks = getattr(
            navigator.wta_model, 'last_additive_asks', None
        )

        gt_timing_ask = np.array([False] * batch_size)
        if guide.args.guide_gt_ask_timing:
            raw_gt_timing_ask = select_gt_progress_asks(
                scanIds,
                viewpoints,
                next_vp_ids_before_dialog,
                goals,
                guide.shortest_distances,
            )
            raw_stop_for_cooldown = (
                nav_probs.argmax(dim=1).eq(0).detach().cpu().tolist()
            )
            gt_timing_ask = np.array(
                gt_timing_cooldown.filter(
                    step, raw_gt_timing_ask, raw_stop_for_cooldown
                )
            )
            ask = gt_timing_ask.copy()

        if guide.args.navigator_language_dfs and step == 0:
            ask = np.logical_or(ask, np.logical_not(ended_before_this_step))

        for index in language_dfs_active:
            ask[index] = False
        for index in recovery_route_indices:
            ask[index] = False

        route_end_verification_due = np.array([False] * batch_size)
        route_end_verification_ask = np.array([False] * batch_size)
        if guide.args.guide_verify_route_end or text_route_length is not None:
            route_end_verification_due = np.array(
                route_end_scheduler.due(step), dtype=bool
            )
            route_end_min_stop_probability = (
                guide.args.guide_verify_route_end_min_stop_probability
                if guide.args.guide_verify_route_end
                else guide.args.navigator_text_route_end_min_stop_probability
            )
            route_end_verification_ask = np.array(
                select_route_end_verifications(
                    route_end_verification_due,
                    nav_probs_before_dialog[:, 0].detach().cpu().tolist(),
                    route_end_min_stop_probability,
                    max_action_probabilities=(
                        nav_probs_before_dialog.max(dim=1).values.detach().cpu().tolist()
                    ),
                    min_stop_to_max_ratio=(
                        guide.args.navigator_text_route_end_min_stop_ratio
                        if text_route_length is not None
                        else 0.0
                    ),
                ),
                dtype=bool,
            )
            ask = np.logical_or(ask, route_end_verification_ask)

        raw_proposed_stop = np.array([False] * batch_size)
        if guide.args.guide_verify_proposed_stop:
            raw_proposed_stop = nav_probs.argmax(dim=1).eq(0).detach().cpu().numpy()
        proposed_stop, stop_verification_skipped = stop_recovery_budget.partition(
            raw_proposed_stop
        )
        if guide.args.guide_verify_proposed_stop:
            ask = np.logical_or(ask, proposed_stop)
        for index in stop_verification_skipped:
            ask[index] = False
        for index in language_dfs_active:
            ask[index] = False
            proposed_stop[index] = False
            raw_proposed_stop[index] = False
        for index in recovery_route_indices:
            ask[index] = False
            proposed_stop[index] = False
            raw_proposed_stop[index] = False
        if guide.args.navigator_language_dfs:
            proposed_stop = np.logical_or(proposed_stop, np.logical_and(ask, ended))

        if target_description_stop_indices:
            for index in target_description_stop_indices:
                ask[index] = False
                proposed_stop[index] = False
                raw_proposed_stop[index] = False

        to_ask_indices = select_dialog_indices(
            ask, ended_before_this_step, ended, proposed_stop
        )
        stop_rejection_indices = []
        raw_localized_viewpoints = None
        temporal_expected_viewpoints = [None] * batch_size
        temporal_selected_probabilities = [None] * batch_size
        temporal_goal_contradiction_veto_indices = []
        temporal_stop_goal_override_indices = []
        text_route_predicted_edges = [None] * batch_size
        text_route_raw_predictions = [None] * batch_size
        need_dialog = len(to_ask_indices) > 0
        if need_dialog:
            print(f"[Step {step}] to_ask_indices: {to_ask_indices}")
        # goals = [obs[i]['gt_path'][-1] for i in range(batch_size)]

        if need_dialog:
            if mode == 'gt_loc':
                questions = ["Where should I go?" for i in range(batch_size)]
                localized_viewpoints = [obs[i]['viewpoint'] for i in range(batch_size)]
            else:
                questions, question_seen_path = navigator.ask(scanIds, viewpoints)
                # print("ask1 questions", questions, question_seen_path)
                # questions, question_seen_path = navigator.ask2(scanIds, viewpoints, goals=goals)
                # print("ask 2 questions", questions, question_seen_path)
                localized_viewpoints = guide.localize(scanIds, questions)
                # print("localized viewpoints", viewpoints)
                if temporal_localization is not None:
                    if len(guide.localization_metadata) != batch_size:
                        raise ValueError(
                            "temporal localization reranking requires per-item "
                            "GTL top-k metadata"
                        )
                    raw_localized_viewpoints = list(localized_viewpoints)
                    for index in to_ask_indices:
                        if guide.localization_metadata[index].get(
                            'lock_temporal_rerank', False
                        ):
                            temporal_selected_probabilities[index] = (
                                guide.localization_metadata[index].get(
                                    'qfp_gtl_probability'
                                )
                            )
                            continue
                        (
                            localized_viewpoints[index],
                            temporal_expected_viewpoints[index],
                            temporal_selected_probabilities[index],
                        ) = temporal_localization.rerank(
                            index,
                            scanIds[index],
                            raw_localized_viewpoints[index],
                            guide.localization_metadata[index],
                            step,
                        )
                    raw_confidences = [
                        float(metadata.get('confidence', 0.0))
                        for metadata in guide.localization_metadata
                    ]
                    if guide.args.guide_temporal_stop_goal_override:
                        temporal_stop_goal_override_indices = (
                            select_temporal_stop_goal_override_indices(
                                to_ask_indices,
                                proposed_stop,
                                raw_localized_viewpoints,
                                localized_viewpoints,
                                goals,
                                raw_confidences,
                                guide.args.guide_temporal_stop_goal_override_min_raw_confidence,
                            )
                        )
                        for index in temporal_stop_goal_override_indices:
                            localized_viewpoints[index] = raw_localized_viewpoints[index]
                            temporal_selected_probabilities[index] = raw_confidences[index]
                    if guide.args.guide_temporal_goal_contradiction_veto:
                        temporal_goal_contradiction_veto_indices = (
                            select_temporal_goal_contradiction_veto_indices(
                                to_ask_indices,
                                proposed_stop,
                                raw_localized_viewpoints,
                                localized_viewpoints,
                                goals,
                                raw_confidences,
                                guide.args.guide_temporal_goal_contradiction_min_raw_confidence,
                            )
                        )
                        for index in temporal_goal_contradiction_veto_indices:
                            localized_viewpoints[index] = raw_localized_viewpoints[index]
                            temporal_selected_probabilities[index] = raw_confidences[index]
            
            if guide.args.navigator_language_dfs:
                paths = [None for _ in scanIds]
                answers = [LANGUAGE_DFS_GUIDANCE for _ in scanIds]
                answer_seen_path = None
            else:
                paths = [guide._choose_path(scanId, viewpoint, goal) for scanId, viewpoint, goal in zip(scanIds, localized_viewpoints, goals)]
                answers, answer_seen_path = guide.answer(scanIds, localized_viewpoints, paths)
            if temporal_localization is not None:
                temporal_localization.update(
                    step, to_ask_indices, answer_seen_path
                )
            if guide.args.guide_verify_route_end:
                route_end_scheduler.update(step, to_ask_indices, answer_seen_path)
            if guide.args.guide_goal_confirmation and not guide.args.navigator_language_dfs:
                localization_confidences = None
                localization_margins = None
                if len(guide.localization_metadata) == batch_size:
                    localization_confidences = [
                        (
                            temporal_selected_probabilities[index]
                            if temporal_selected_probabilities[index] is not None
                            else metadata.get('confidence', 0.0)
                        )
                        for index, metadata in enumerate(
                            guide.localization_metadata
                        )
                    ]
                    localization_margins = [
                        metadata.get('margin', 0.0)
                        for metadata in guide.localization_metadata
                    ]
                elif (
                    guide.args.guide_goal_confirmation_min_loc_confidence > 0
                    or guide.args.guide_goal_confirmation_min_ordinary_loc_confidence > 0
                    or guide.args.guide_goal_confirmation_min_loc_margin > 0
                ):
                    raise ValueError(
                        "localization confidence gating requires per-item "
                        "localization metadata"
                    )
                confirmation_indices = select_goal_confirmation_indices(
                    to_ask_indices,
                    proposed_stop,
                    localized_viewpoints,
                    goals,
                    require_proposed_stop=(
                        guide.args.guide_confirm_only_proposed_stop
                    ),
                    stop_probabilities=(
                        nav_probs_before_dialog[:, 0].detach().cpu().tolist()
                    ),
                    min_stop_probability=(
                        guide.args.guide_goal_confirmation_min_stop_prob
                    ),
                    localization_confidences=localization_confidences,
                    min_localization_confidence=(
                        guide.args.guide_goal_confirmation_min_loc_confidence
                    ),
                    min_ordinary_localization_confidence=(
                        guide.args.guide_goal_confirmation_min_ordinary_loc_confidence
                    ),
                    localization_margins=localization_margins,
                    min_localization_margin=(
                        guide.args.guide_goal_confirmation_min_loc_margin
                    ),
                )
                for index in confirmation_indices:
                    answers[index] = GOAL_CONFIRMATION
            if guide.args.guide_share_target_description:
                for index in to_ask_indices:
                    if answers[index] == GOAL_CONFIRMATION:
                        continue
                    descriptions = guide.get_safe_goal_descriptions(
                        scanIds[index],
                        localized_viewpoints[index],
                        goals[index],
                        guide.args.guide_target_description_limit,
                        order_by_distance=not guide.args.navigator_language_dfs,
                    )
                    description_source = (
                        'qfp_collision_safe' if descriptions else None
                    )
                    if (
                        not descriptions
                        and guide.args.guide_goal_only_target_descriptions
                    ):
                        ordered_goals = sorted(
                            goals[index],
                            key=lambda goal: guide.shortest_distances[
                                scanIds[index]
                            ][localized_viewpoints[index]][goal],
                        )
                        descriptions = auxiliary_inference_without_rng_side_effects(
                            guide.describe_goal_viewpoints,
                            scanIds[index],
                            ordered_goals[
                                :guide.args.guide_target_description_limit
                            ],
                        )
                        description_source = 'goal_only_online_qg'
                    if descriptions:
                        answers[index] = append_target_descriptions(
                            answers[index], descriptions
                        )
                        target_description_sources[index] = description_source
            if text_route_length is not None:
                text_route_indices = [
                    index
                    for index in to_ask_indices
                    if answers[index] != GOAL_CONFIRMATION
                ]
                if text_route_indices:
                    predicted_edges = text_route_length.predict(
                        [answers[index] for index in text_route_indices]
                    )
                    route_end_scheduler.update_edge_counts(
                        step, text_route_indices, predicted_edges
                    )
                    for offset, index in enumerate(text_route_indices):
                        text_route_predicted_edges[index] = predicted_edges[offset]
                        text_route_raw_predictions[index] = (
                            text_route_length.last_raw_predictions[offset]
                        )
            navigator.update_instruction(to_ask_indices, questions, answers, append_behind=update_answer_behind)

            # raise Exception("stop here")
            if guide.args.guide_reject_unconfirmed_stop:
                stop_rejection_indices = select_stop_rejection_indices(
                    to_ask_indices,
                    proposed_stop,
                    answers,
                    GOAL_CONFIRMATION,
                )
                stop_recovery_budget.record_rejections(stop_rejection_indices)
                if guide.args.guide_follow_recovery_route:
                    recovery_route_scheduler.update(
                        step,
                        stop_rejection_indices,
                        answer_seen_path,
                    )

            # update navigation actions with new dialog
            next_vp_ids, ended, nav_probs, instrucion_for_this_nav, nav_outs = navigator.get_next_action(
                step,
                obs,
                suppress_stop_indices=stop_rejection_indices,
            )
            if guide.args.guide_goal_forced_stop:
                forced_stop_indices = [
                    index for index in to_ask_indices
                    if answers[index] == GOAL_CONFIRMATION
                ]
                if forced_stop_indices:
                    route_end_scheduler.clear(forced_stop_indices)
                    recovery_route_scheduler.clear(forced_stop_indices)
                    navigator.force_current_stop(forced_stop_indices, obs)
                    for index in forced_stop_indices:
                        next_vp_ids[index] = None
                        ended[index] = True

        language_dfs_moves = {}
        language_dfs_metadata = {}
        if guide.args.navigator_language_dfs:
            (
                target_description_stop_indices,
                language_dfs_moves,
                current_scene_descriptions,
                dfs_visual_signature_metadata,
                language_dfs_metadata,
            ) = navigator.language_dfs_step(obs, ended_before_this_step)
            visual_signature_metadata.update(dfs_visual_signature_metadata)
            for index, viewpoint in language_dfs_moves.items():
                next_vp_ids[index] = viewpoint
                ended[index] = False

        if target_description_stop_indices:
            route_end_scheduler.clear(target_description_stop_indices)
            navigator.force_current_stop(target_description_stop_indices, obs)
            for index in target_description_stop_indices:
                next_vp_ids[index] = None
                ended[index] = True

        obs, paths = navigator.navigate(next_vp_ids, obs, ended, traj)
        just_ended = ended & ~ended_before_this_step

        ### update trajectory log
        c = torch.distributions.Categorical(nav_probs)
        for i in range(batch_size):
            if ended[i] and not just_ended[i]:
                continue
            
            navigation_detail_item = {
                'nav_idx': step,
                'ask': False,
                'instruction': instrucion_for_this_nav[i],
                'gt_viewpoint': viewpoints[i],
                'next_vp_ids': next_vp_ids[i],
                'ended': ended[i],
                # 'nav_probs': nav_probs[i],
                'entropy': c.entropy()[i].item(),
                'stop_prob': nav_probs[i, 0].item(),
                'max_prob': nav_probs[i].max().item(),
                'margin': (
                    torch.topk(nav_probs[i], k=min(2, nav_probs.shape[1])).values[0]
                    - torch.topk(nav_probs[i], k=min(2, nav_probs.shape[1])).values[-1]
                ).item(),
                'stop_prob_before_dialog': nav_probs_before_dialog[i, 0].item(),
                'max_prob_before_dialog': nav_probs_before_dialog[i].max().item(),
                'margin_before_dialog': (
                    torch.topk(
                        nav_probs_before_dialog[i],
                        k=min(2, nav_probs_before_dialog.shape[1]),
                    ).values[0]
                    - torch.topk(
                        nav_probs_before_dialog[i],
                        k=min(2, nav_probs_before_dialog.shape[1]),
                    ).values[-1]
                ).item(),
                'ordinary_wta_ask': bool(ordinary_wta_ask[i]),
                'proposed_stop_before_dialog': bool(raw_proposed_stop[i]),
                'stop_verification_skipped': i in stop_verification_skipped,
                'stop_rejected': i in stop_rejection_indices,
                'recovery_route_active': i in recovery_route_indices,
                'route_end_verification_due': bool(route_end_verification_due[i]),
                'route_end_verification_ask': bool(route_end_verification_ask[i]),
                'route_end_schedule_source': (
                    'guide_internal_path'
                    if guide.args.guide_verify_route_end
                    else ('answer_text' if text_route_length is not None else None)
                ),
                'target_description_stop': i in target_description_stop_indices,
                'language_dfs_active': i in language_dfs_moves,
                'language_dfs_mode': (
                    language_dfs_metadata.get(i, {}).get('mode')
                ),
                'language_dfs_candidate_count': (
                    language_dfs_metadata.get(i, {}).get('candidate_count', 0)
                ),
                'language_dfs_recovery_viewpoint': (
                    language_dfs_metadata.get(i, {}).get('viewpoint')
                ),
                'language_dfs_recovery_description': (
                    language_dfs_metadata.get(i, {}).get('description')
                ),
                'language_dfs_recovery_unique_description': (
                    language_dfs_metadata.get(i, {}).get('unique_description')
                ),
                'language_dfs_recovery_target_similarity': (
                    language_dfs_metadata.get(i, {}).get('target_similarity')
                ),
                'language_dfs_recovery_description_similarity': (
                    language_dfs_metadata.get(i, {}).get(
                        'description_similarity'
                    )
                ),
                'language_dfs_recovery_target_threshold': (
                    language_dfs_metadata.get(i, {}).get('target_threshold')
                ),
                'language_dfs_recovery_description_threshold': (
                    language_dfs_metadata.get(i, {}).get(
                        'description_threshold'
                    )
                ),
                'language_dfs_recovery_feature_source': (
                    language_dfs_metadata.get(i, {}).get('feature_source')
                ),
                'language_dfs_recovery_target_mentioned': (
                    language_dfs_metadata.get(i, {}).get('target_mentioned')
                ),
                'language_dfs_recovery_base_accepted': (
                    language_dfs_metadata.get(i, {}).get('base_accepted')
                ),
                'gt_timing_ask': bool(gt_timing_ask[i]),
            }
            if i in current_scene_descriptions:
                navigation_detail_item['current_scene_description'] = (
                    current_scene_descriptions[i]
                )
            if i in visual_signature_metadata:
                visual = visual_signature_metadata[i]
                navigation_detail_item['visual_signature_proposed'] = True
                navigation_detail_item['visual_signature_accepted'] = bool(
                    visual['accepted']
                )
                navigation_detail_item['visual_signature_base_accepted'] = bool(
                    visual.get('base_accepted', visual['accepted'])
                )
                navigation_detail_item['visual_signature_target_mentioned'] = bool(
                    visual.get('target_mentioned', False)
                )
                navigation_detail_item['visual_signature_ambiguity_guard_required'] = bool(
                    visual.get('ambiguity_guard_required', False)
                )
                navigation_detail_item['visual_signature_ambiguity_guard_passed'] = bool(
                    visual.get('ambiguity_guard_passed', True)
                )
                navigation_detail_item['visual_signature_max_normalized_evidence'] = (
                    visual.get('max_normalized_evidence')
                )
                navigation_detail_item['visual_signature_ambiguity_margin'] = (
                    visual.get('ambiguity_margin')
                )
                navigation_detail_item['visual_signature_target_similarity'] = (
                    visual['target_similarity']
                )
                navigation_detail_item['visual_signature_description_similarity'] = (
                    visual['description_similarity']
                )
                navigation_detail_item['visual_signature_target_threshold'] = (
                    visual['target_threshold']
                )
                navigation_detail_item['visual_signature_description_threshold'] = (
                    visual['description_threshold']
                )
                navigation_detail_item['visual_signature_feature_source'] = (
                    visual['feature_source']
                )
                navigation_detail_item['map_caption_match_count'] = visual.get(
                    'map_caption_match_count'
                )
                navigation_detail_item['map_caption_unique_at_current'] = visual.get(
                    'map_caption_unique_at_current'
                )
                navigation_detail_item['map_caption_ambiguity_veto'] = (
                    i in map_caption_ambiguity_veto_indices
                )
            if i in target_description_sources:
                navigation_detail_item['target_description_source'] = (
                    target_description_sources[i]
                )
            if question_probs_before_dialog is not None:
                navigation_detail_item['question_prob_before_dialog'] = question_probs_before_dialog[i].item()
            if learned_wta_values is not None:
                navigation_detail_item['learned_wta_value'] = float(
                    learned_wta_values[i]
                )
            if counterfactual_interventions is not None:
                navigation_detail_item['counterfactual_intervention'] = bool(
                    counterfactual_interventions[i]
                )
            if additive_wta_asks is not None:
                navigation_detail_item['additive_wta_ask'] = bool(
                    additive_wta_asks[i]
                )
            if i in to_ask_indices:
                navigation_detail_item['ask'] = True
                navigation_detail_item['question'] = questions[i]
                navigation_detail_item['localized_viewpoint'] = localized_viewpoints[i]
                if raw_localized_viewpoints is not None:
                    navigation_detail_item['localization_raw_viewpoint'] = (
                        raw_localized_viewpoints[i]
                    )
                    navigation_detail_item[
                        'localization_temporal_expected_viewpoint'
                    ] = temporal_expected_viewpoints[i]
                    navigation_detail_item['localization_temporal_reranked'] = (
                        raw_localized_viewpoints[i] != localized_viewpoints[i]
                    )
                    navigation_detail_item[
                        'localization_temporal_goal_contradiction_veto'
                    ] = i in temporal_goal_contradiction_veto_indices
                    navigation_detail_item[
                        'localization_temporal_stop_goal_override'
                    ] = i in temporal_stop_goal_override_indices
                    navigation_detail_item[
                        'localization_temporal_selected_probability'
                    ] = temporal_selected_probabilities[i]
                if guide.localization_metadata:
                    metadata = guide.localization_metadata[i]
                    for key in (
                        'source',
                        'candidate_count',
                        'confidence',
                        'margin',
                        'top_viewpoints',
                        'top_probabilities',
                        'qfp_proposal',
                        'qfp_supported',
                        'qfp_support_top_k',
                        'qfp_gtl_rank',
                        'qfp_gtl_probability',
                        'qfp_accept_budget',
                        'qfp_budget_exhausted',
                        'qfp_accept_count_before',
                        'qfp_accept_count_after',
                        'gtl_prediction',
                        'lock_temporal_rerank',
                    ):
                        if key in metadata:
                            navigation_detail_item[f'localization_{key}'] = metadata[key]
                navigation_detail_item['answer'] = answers[i]
                navigation_detail_item['text_route_predicted_edges'] = (
                    text_route_predicted_edges[i]
                )
                navigation_detail_item['text_route_raw_prediction'] = (
                    text_route_raw_predictions[i]
                )
                # navigation_detail_item['gt_viewpoint'] = viewpoints[i]
                if question_seen_path:
                    navigation_detail_item['question_seen_path'] = question_seen_path[i]
                if answer_seen_path:
                    navigation_detail_item['answer_seen_path'] = answer_seen_path[i]
                navigation_detail_item['vp_before_dialog'] = next_vp_ids_before_dialog[i]
                navigation_detail_item['entropy_before_dialog'] = c_cache.entropy()[i].item()
                navigation_detail_item['entropy_diff'] = navigation_detail_item['entropy'] - navigation_detail_item['entropy_before_dialog']
            traj[i]['navigation_detail'].append(navigation_detail_item)

            ## already processed in make_equiv_action
            # if not just_ended[i]:
            #     traj[i]['path'].append(paths[i])

        if all(ended):
            break

    return traj

def capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['torch_cuda'])


def run(
    navigator,
    guide,
    max_action_len,
    mode,
    env_name,
    output_file,
    benchmark,
    batch_rng_state_input='',
    batch_rng_state_output='',
):
    print("evaluating on env: ", env_name)
    start_time = time.time()

    # Set the target environment
    navigator.set_target_env(env_name)

    # Reset the data index to beginning of epoch. 
    navigator.reset_epoch()
    results = {}

    input_rng_states = None
    if batch_rng_state_input:
        payload = torch.load(batch_rng_state_input, map_location='cpu', weights_only=False)
        if payload.get('schema_version') != 1:
            raise ValueError('unsupported batch RNG state schema')
        if payload.get('env_name') != env_name:
            raise ValueError('batch RNG state split does not match runtime split')
        if int(payload.get('batch_size', -1)) != int(navigator.args.batch_size):
            raise ValueError('batch RNG state batch size does not match runtime')
        input_rng_states = payload['states']
    captured_rng_states = []
    if batch_rng_state_output and os.path.exists(batch_rng_state_output):
        raise FileExistsError(
            f'refusing to overwrite batch RNG states: {batch_rng_state_output}'
        )

    index = 1
    finished = False
    while not finished:
        print(f"Processing data {index}")
        batch_index = index - 1
        index += 1
        # if index > 2:
        #     finished = True
        
        if input_rng_states is not None:
            if batch_index >= len(input_rng_states):
                raise ValueError('batch RNG state file has too few batches')
            restore_rng_state(input_rng_states[batch_index])
        if batch_rng_state_output:
            captured_rng_states.append(capture_rng_state())

        trajectories = dialNav(
            navigator, 
            guide, 
            max_action_len=max_action_len, 
            mode=mode,
            update_answer_behind=dialog_setup(benchmark),
        )
        for traj in trajectories:
            if traj['instr_id'] in results:
                finished = True
            if not finished:
                results[traj['instr_id']] = traj
            
        ### make output in list
        output = [{'instr_id': k, **v} for k, v in results.items()]
        ## save output to json
        with open(output_file, "w") as f:
            json.dump(output, f, default=lambda x: x.item() if isinstance(x, (bool, np.bool_)) else x)
    print("finished all trajectories", len(results))
    processed_batches = batch_index + 1
    if input_rng_states is not None and len(input_rng_states) != processed_batches:
        raise ValueError(
            f'batch RNG state count mismatch: used {processed_batches}, '
            f'file has {len(input_rng_states)}'
        )
    if batch_rng_state_output:
        output_dir = os.path.dirname(os.path.abspath(batch_rng_state_output))
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {
                'schema_version': 1,
                'env_name': env_name,
                'batch_size': navigator.args.batch_size,
                'states': captured_rng_states,
            },
            batch_rng_state_output,
        )
    print("time taken: ", time.time() - start_time, "seconds")

    
    return output


def flatten_path(path):
    flat_path = []
    for step in path:
        if isinstance(step, list):
            flat_path.extend(flatten_path(step))
        else:
            flat_path.append(step)
    return flat_path


def make_submit_output(output):
    submit_output = []
    for item in output:
        submit_item = {k: v for k, v in item.items() if k != 'navigation_detail'}
        submit_item['path'] = flatten_path(item.get('path', []))
        ## remove start_pano, end_panos, nav_error, and gt_path from submit output
        submit_item.pop('start_pano', None)
        submit_item.pop('end_panos', None)
        submit_item.pop('nav_error', None)
        submit_item.pop('gt_path', None)

        dialog = []
        for detail in item.get('navigation_detail', []):
            if detail.get('ask'):
                dialog.append({
                    'nav_idx': detail.get('nav_idx'),
                    'question': detail.get('question'),
                    'answer': detail.get('answer'),
                    'localized_viewpoint': detail.get('localized_viewpoint'),
                    'viewpoint': detail.get('gt_viewpoint'),
                })
        submit_item['dialog'] = dialog
        submit_output.append(submit_item)

    return submit_output
            
def setWta(wta_mode, navigation_model=None, learned_wta_model=''):
    if wta_mode == 'counterfactual_schedule':
        if not learned_wta_model:
            raise ValueError(
                "counterfactual schedule WTA requires --learned_wta_model"
            )
        print("Setting counterfactual ASK schedule", learned_wta_model)
        return CounterfactualScheduleWtaModule(learned_wta_model)
    elif wta_mode == 'esg':
        if not learned_wta_model:
            raise ValueError("esg WTA requires --learned_wta_model")
        print("Setting Expected Score Gain WTA", learned_wta_model)
        return ExpectedScoreGainWtaModule(learned_wta_model)
    elif wta_mode == 'additive_esg':
        if not learned_wta_model:
            raise ValueError("additive ESG WTA requires --learned_wta_model")
        print("Setting additive Expected Score Gain WTA", learned_wta_model)
        return AdditiveExpectedScoreGainWtaModule(learned_wta_model)
    elif wta_mode == 'progress_risk':
        if not learned_wta_model:
            raise ValueError("progress-risk WTA requires --learned_wta_model")
        print("Setting Progress Risk WTA", learned_wta_model)
        return ProgressRiskWtaModule(learned_wta_model)
    elif wta_mode.startswith('every'):
        print("Setting wta to every interval", wta_mode.split('_')[1])
        return FixedIntervalWtaModule(interval=int(wta_mode.split('_')[1]))
    elif wta_mode.startswith('ctbc'):
        _, threshold, cooldown, budget = wta_mode.split('_')
        print(
            "Setting budgeted confidence WTA with cooldown",
            threshold,
            cooldown,
            budget,
        )
        return StatefulConfidenceWtaModule(
            threshold=float(threshold),
            cooldown_steps=int(cooldown),
            max_asks=int(budget),
        )
    elif wta_mode.startswith('ctb'):
        _, threshold, budget = wta_mode.split('_')
        print("Setting budgeted confidence WTA", threshold, budget)
        return BudgetedConfidenceWtaModule(threshold=float(threshold), budget=int(budget))
    elif wta_mode.startswith('cti'):
        _, threshold, cooldown = wta_mode.split('_')
        print("Setting initial-ask confidence WTA", threshold, cooldown)
        return StatefulConfidenceWtaModule(
            threshold=float(threshold),
            cooldown_steps=int(cooldown),
            force_initial_ask=True,
        )
    elif wta_mode.startswith('ctcd'):
        _, threshold, cooldown, decay, floor = wta_mode.split('_')
        print(
            "Setting confidence WTA with cooldown and decay",
            threshold,
            cooldown,
            decay,
            floor,
        )
        return StatefulConfidenceWtaModule(
            threshold=float(threshold),
            cooldown_steps=int(cooldown),
            decay=float(decay),
            floor=float(floor),
        )
    elif wta_mode.startswith('ctc'):
        _, threshold, cooldown = wta_mode.split('_')
        print("Setting confidence WTA with cooldown", threshold, cooldown)
        return StatefulConfidenceWtaModule(
            threshold=float(threshold), cooldown_steps=int(cooldown)
        )
    elif wta_mode.startswith('ctr'):
        _, threshold, refractory_threshold, refractory_steps = wta_mode.split('_')
        print(
            "Setting refractory confidence WTA",
            threshold,
            refractory_threshold,
            refractory_steps,
        )
        return StatefulConfidenceWtaModule(
            threshold=float(threshold),
            refractory_threshold=float(refractory_threshold),
            refractory_steps=int(refractory_steps),
        )
    elif wta_mode.startswith('ctd'):
        _, threshold, decay, floor = wta_mode.split('_')
        print("Setting decaying confidence WTA", threshold, decay, floor)
        return StatefulConfidenceWtaModule(
            threshold=float(threshold), decay=float(decay), floor=float(floor)
        )
    elif wta_mode.startswith('ct'):
        print("Setting wta to confidence thresholding with threshold", wta_mode.split('_')[1])
        return ConfidenceThresholdingWtaModule(threshold=float(wta_mode.split('_')[1]))
    elif wta_mode == 'navigation_model':
        print("Setting wta to navigation model's internal wta")
        return navigation_model
    
def setAgents(args, target_envs, env_instructions, evaluator, scans):

    navigator_instructions, guide_goals = split_agent_instruction_data(
        env_instructions
    )

    if args.nav_model == 'ScaleVLN':
        current_dir = os.path.dirname(os.path.abspath(__file__))
        modules_path = os.path.join(current_dir, '../../../modules/nav/ScaleVLN/map_nav_src')
        sys.path.insert(0, modules_path)
        ### Initialize Modules
        navigation_model_args = {
            'batch_size': args.batch_size, 
            'basepath': args.basepath, 
            'resume_file': args.nav_resume_file,
            'act_visited_nodes': args.nav_act_visited_nodes,
            'connectivity_dir': args.connectivity_dir,
            'wta_question_threshold': args.nav_wta_question_threshold,
        }
        navigation_model = ScaleVLNModel(args.basepath, navigation_model_args)
        navigation_model.eval()
        navigation_model.set_envs(target_envs, navigator_instructions)
    elif args.nav_model == 'DST':
        current_dir = os.path.dirname(os.path.abspath(__file__))
        modules_path = os.path.join(current_dir, '../../../modules/nav/DST/map_nav_src')
        sys.path.insert(0, modules_path)
        navigation_model_args = {
            'batch_size': args.batch_size, 
            'basepath': args.basepath, 
            'resume_file': args.nav_resume_file,
            'act_visited_nodes': args.nav_act_visited_nodes,
            'question_weight': args.nav_wta_question_threshold,
            'max_instr_len': args.max_instr_len,
            'max_action_len': args.max_action_len,
            'retain_dialog_history': args.retain_dialog_history,
        }
        navigation_model = DST(args.basepath, navigation_model_args)
        navigation_model.eval()
        navigation_model.set_envs(target_envs, navigator_instructions)
    else:
        raise ValueError(f"Invalid navigation model: {args.nav_model}")
    localization_model = None
    question_model = None
    answer_model = None
    wta_model = None
    if args.mode != 'navonly':
        wta_model = setWta(
            args.wta_mode, navigation_model, args.learned_wta_model
        )
        # wta_model = FixedIntervalWtaModule(interval=32) 
        # wta_model = ConfidenceThresholdingWtaModule(threshold=0.5) 
        # question_model = FixedQuestionGeneration(question='')
        # answer_model = FixedAnswerGeneration(response='Go straight')
        answer_model = LANA(args.basepath, {
            'scan_list': scans,
            'resume_file': args.ag_resume_file,
            'connectivity_dir': args.connectivity_dir,
            'bpe_path': args.qa_clip_tokenizer_path,
            'max_action_len': args.ag_max_answer_seen_path,
        }, type='ag')

        if args.mode != 'gt_loc':
            question_model = LANA(args.basepath, {
                'scan_list': scans,
                'resume_file': args.qg_resume_file,
                'connectivity_dir': args.connectivity_dir,
                'bpe_path': args.qa_clip_tokenizer_path,
            }, type='qg')

            if args.loc_model == 'GCN':
                localization_model = GCNLocModel(args.basepath, {
                    'eval_ckpt': args.loc_resume_file,
                    'panofeat_dir': args.loc_node_feats_dir,
                    'geodistance_file': args.loc_geodistance_nodes_path,
                    'connect_dir': args.connectivity_dir+"/",
                    'embedding_dir': args.loc_embedding_dir,
                    'bert_enc': args.loc_bert_enc,
                })
            elif args.loc_model == 'GTL':
                localization_model = GraphVlnAgentModel(args.basepath, {
                    'resume_file': args.loc_resume_file,
                    'scan_list': scans,
                })
            else:
                raise ValueError(f"Invalid localization model: {args.loc_model}")

            if args.loc_question_fingerprints:
                localization_model = QuestionFingerprintLocalization(
                    localization_model,
                    question_model,
                    scans,
                    cache_path=args.loc_question_fingerprint_cache or None,
                    require_base_top_k=(
                        args.loc_question_fingerprint_require_gtl_top_k
                    ),
                    accept_budget=(
                        args.loc_question_fingerprint_accept_budget
                    ),
                )

    env_infos = {
        "shortest_distances": evaluator.shortest_distances,
        "shortest_paths": evaluator.shortest_paths,
        "goals_by_instr_id": guide_goals,
    }
    guide_agent = ModularGuide(
        args,
        answer_model,
        localization_model,
        env_infos,
        goal_description_model=question_model,
    )
    navigator_agent = ModularNavigator(args, navigation_model, wta_model, question_model)
    return navigator_agent, guide_agent



def main():
    print("run parser")
    args = parse_args()
    if args.mode == 'gtloc':
        args.mode = 'gt_loc'
    target_envs = args.env_names.split(",")


    ### make output path
    os.makedirs(args.output_path, exist_ok=True)

    print("MAIN ARGS")
    print("args", args)
    args_log_file = f"{args.output_path}/args.txt"
    with open(args_log_file, "w") as f:
        f.write("--- MAIN ARGS --- \n")
        f.write("Time: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        for key, value in vars(args).items():
            if isinstance(value, (np.int64, np.float64)):
                value = value.item()
            f.write(f"{key}: {value}\n")
        f.write("\n\n")

    if args.world_size > 1:
        rank = init_distributed(args)
        torch.cuda.set_device(args.local_rank)
    else:
        rank = 0


    set_random_seed(args.seed + rank)

    tokenizer = get_tokenizer()
    env_instructions = load_instruction_data_universal(args, target_envs, tokenizer)
    if args.debug and 'val_seen' in env_instructions:
        env_instructions['val_seen'] = env_instructions['val_seen'][:16]
        # print(f"Debug mode enabled: using first 16 samples from val_seen only.")
        # target_envs = ['val_seen']
        env_instructions['val_unseen'] = env_instructions['val_unseen'][:16]
        env_instructions['test'] = env_instructions['test'][:16]

    ## set up evaluator
    scans = list(set([item['scan'] for env_name in target_envs for item in env_instructions[env_name]]))
    evaluator = Evaluator(
        args.connectivity_dir,
        scans,
        success_margin=args.success_margin,
        error_margin=args.error_margin,
    )

    navigator_agent, guide_agent = setAgents(args, target_envs, env_instructions, evaluator, scans)

    with open(args_log_file, "a") as f:
        targets = {
            "navigation": navigator_agent.navigation_model.args,
        }
        if args.mode != 'navonly':
            targets['answer_generation'] = guide_agent.answer_model.args
        if args.mode == 'holistic':
            targets['question_generation'] = navigator_agent.question_generation_model.args
            targets['localization'] = guide_agent.localization_model.args
        
        f.write("--- NAVIGATOR ARGS --- \n")
        for key, value in targets.items():
            f.write(f"{key}: \n")
            for key, value in vars(value).items():
                if isinstance(value, (np.int64, np.float64)):
                    value = value.item()
                f.write(f"{key}: {value}\n")
            f.write("\n\n")


    submit_output = {}
    for env_name in target_envs:
        metrics_acc = {}
        avg_metrics_acc = {}
        output = run(
            navigator_agent, 
            guide_agent, 
            max_action_len=args.max_action_len,
            mode=args.mode,
            env_name=env_name,
            output_file=f"{args.output_path}/{env_name}.json",
            benchmark=args.benchmark,
            batch_rng_state_input=args.batch_rng_state_input,
            batch_rng_state_output=args.batch_rng_state_output,
        )


        for item in output:
            item['nav_error'] = float(evaluator.get_shortest(item['scan'], item['path'][-1][-1], item['end_panos']))
            for detail in item['navigation_detail']:
                if 'localized_viewpoint' in detail:
                    detail['loc_error'] = float(evaluator.get_shortest(item['scan'], detail['gt_viewpoint'], [detail['localized_viewpoint']]))


        ## save output to json
        with open(f"{args.output_path}/{env_name}.json", "w") as f:
            json.dump(output, f, default=lambda x: x.item() if isinstance(x, (bool, np.bool_)) else x)

        submit_output[env_name]=make_submit_output(output)

        avg_metrics, metrics = evaluator.eval_metrics(output)
        metrics_acc[env_name] = metrics
        avg_metrics_acc[env_name] = avg_metrics
        avg_metrics_acc[env_name]['Agg'] = f"{','.join([str(round(avg_metrics_acc[env_name][key], 2)) for key in ['sr','oracle_sr','spl','nav_error','steps','dtc','le']])}"

        with open(f"{args.output_path}/avg_metrics_{env_name}.json", "w") as f:
            json.dump({'avg_metrics_acc': avg_metrics_acc[env_name]}, f, default=lambda x: x.item() if isinstance(x, (np.int64, np.float64)) else x)
        with open(f"{args.output_path}/metrics_{env_name}.json", "w") as f:
            json.dump({'metrics_acc': metrics_acc[env_name]}, f, default=lambda x: x.item() if isinstance(x, (np.int64, np.float64)) else x)

    with open(f"{args.output_path}/submit.json", "w") as f:
        json.dump(submit_output, f, default=lambda x: x.item() if isinstance(x, (bool, np.bool_)) else x)


if __name__ == '__main__':
    main()
