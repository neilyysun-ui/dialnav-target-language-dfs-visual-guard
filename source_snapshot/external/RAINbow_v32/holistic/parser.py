import argparse
from ast import arg
import os


def parse_args():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--id', type=str, default='default_project')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--batch_rng_state_input',
        type=str,
        default=os.environ.get('DIALNAV_BATCH_RNG_STATE_INPUT', ''),
    )
    parser.add_argument(
        '--batch_rng_state_output',
        type=str,
        default=os.environ.get('DIALNAV_BATCH_RNG_STATE_OUTPUT', ''),
    )


    parser.add_argument('--world_size', type=int, default=1, help='number of gpus')
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument("--node_rank", type=int, default=0, help="Id of the node")

    ### model
    parser.add_argument('--max_instr_len', type=int, default=512)
    

    parser.add_argument('--basepath', type=str, default='')
    
    ### navigation data
    parser.add_argument('--connectivity_dir', type=str, default='')

    ### environment
    parser.add_argument('--env_names', type=str, default='val_seen,val_unseen,test')
    parser.add_argument('--val_seen_anno_paths', type=str, default='')
    parser.add_argument('--val_unseen_anno_paths', type=str, default='')
    parser.add_argument('--test_anno_paths', type=str, default='')

    ### batch size
    parser.add_argument('--batch_size', type=int, default=8)

    ## navigation setup
    parser.add_argument('--max_action_len', type=int, default=50)
    parser.add_argument('--mode', type=str, default='holistic', choices=['navonly', 'gtloc', 'gt_loc', 'holistic'])

    ### output path
    parser.add_argument('--output_path', type=str, default='./output')

    # Exp Setups
    parser.add_argument('--nav_resume_file', type=str, default='')
    parser.add_argument('--qg_resume_file', type=str, default='')
    parser.add_argument('--ag_resume_file', type=str, default='')
    parser.add_argument('--loc_resume_file', type=str, default='')
    parser.add_argument('--wta_mode', type=str, default='navigation_model')
    parser.add_argument(
        '--learned_wta_model',
        type=str,
        default=os.environ.get('DIALNAV_LEARNED_WTA_MODEL', ''),
    )
    parser.add_argument('--nav_model', type=str, default='ScaleVLN', choices=['ScaleVLN', 'DST'])
    parser.add_argument('--loc_model', type=str, default='GTL', choices=['GCN', 'GTL'])
    parser.add_argument('--nav_wta_question_threshold', type=float, default=0.5)
    parser.add_argument('--benchmark', type=str, default='dialnav') 
    parser.add_argument('--success_margin', type=float, default=0, help='Navigation success threshold in meters.')
    parser.add_argument('--error_margin', type=float, default=3.0, help='Error margin threshold for DTW and CLS metrics.')
    

    ### nav options
    parser.add_argument('--nav_act_visited_nodes', action='store_true', default=False)
    
    ### loc options  # TODO
    parser.add_argument('--loc_node_feats_dir', type=str, default='')
    parser.add_argument('--loc_geodistance_nodes_path', type=str, default='')
    parser.add_argument('--loc_embedding_dir', type=str, default='')
    parser.add_argument('--loc_bert_enc', action='store_true', default=False)
    parser.add_argument('--loc_question_fingerprints', action='store_true', default=False)
    parser.add_argument('--loc_question_fingerprint_cache', type=str, default='')
    parser.add_argument(
        '--loc_question_fingerprint_require_gtl_top_k', type=int, default=0
    )
    parser.add_argument(
        '--loc_question_fingerprint_accept_budget', type=int, default=0
    )
    
    ### lana options
    parser.add_argument('--qa_clip_tokenizer_path', type=str, default='')
    parser.add_argument('--ag_max_answer_seen_path', type=int, default=20)
    parser.add_argument('--guide_goal_confirmation', action='store_true', default=False)
    parser.add_argument('--guide_goal_confirmation_min_stop_prob', type=float, default=0.0)
    parser.add_argument('--guide_goal_confirmation_min_loc_confidence', type=float, default=0.0)
    parser.add_argument('--guide_goal_confirmation_min_ordinary_loc_confidence', type=float, default=0.0)
    parser.add_argument('--guide_goal_confirmation_min_loc_margin', type=float, default=0.0)
    parser.add_argument('--guide_confirm_only_proposed_stop', action='store_true', default=False)
    parser.add_argument('--guide_goal_forced_stop', action='store_true', default=False)
    parser.add_argument('--guide_verify_proposed_stop', action='store_true', default=False)
    parser.add_argument('--guide_reject_unconfirmed_stop', action='store_true', default=False)
    parser.add_argument('--guide_max_stop_rejections', type=int, default=-1)
    parser.add_argument('--guide_follow_recovery_route', action='store_true', default=False)
    parser.add_argument('--guide_verify_route_end', action='store_true', default=False)
    parser.add_argument('--guide_verify_route_end_min_stop_probability', type=float, default=0.0)
    parser.add_argument(
        '--navigator_text_route_end_model',
        type=str,
        default=os.environ.get('DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MODEL', ''),
    )
    parser.add_argument(
        '--navigator_text_route_end_min_stop_probability',
        type=float,
        default=float(
            os.environ.get(
                'DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_PROBABILITY',
                '0.1',
            )
        ),
    )
    parser.add_argument(
        '--navigator_text_route_end_min_stop_ratio',
        type=float,
        default=float(
            os.environ.get(
                'DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_RATIO',
                '0.0',
            )
        ),
    )
    parser.add_argument('--guide_gt_ask_timing', action='store_true', default=False)
    parser.add_argument(
        '--guide_gt_ask_timing_cooldown',
        type=int,
        default=int(os.environ.get('DIALNAV_GUIDE_GT_ASK_TIMING_COOLDOWN', '2')),
    )
    parser.add_argument('--guide_temporal_loc_rerank', action='store_true', default=False)
    parser.add_argument('--guide_temporal_loc_rerank_weight', type=float, default=0.5)
    parser.add_argument('--guide_temporal_loc_rerank_top_k', type=int, default=5)
    parser.add_argument(
        '--guide_temporal_goal_contradiction_veto',
        action='store_true',
        default=False,
    )
    parser.add_argument(
        '--guide_temporal_goal_contradiction_min_raw_confidence',
        type=float,
        default=0.7,
    )
    parser.add_argument(
        '--guide_temporal_stop_goal_override',
        action='store_true',
        default=False,
    )
    parser.add_argument(
        '--guide_temporal_stop_goal_override_min_raw_confidence',
        type=float,
        default=0.3,
    )
    parser.add_argument('--guide_share_target_description', action='store_true', default=False)
    parser.add_argument(
        '--guide_goal_only_target_descriptions',
        action='store_true',
        default=False,
    )
    parser.add_argument('--guide_target_description_limit', type=int, default=1)
    parser.add_argument('--navigator_language_dfs', action='store_true', default=False)
    parser.add_argument(
        '--navigator_visual_signature_gate', action='store_true', default=False
    )
    parser.add_argument('--navigator_visual_signature_features', type=str, default='')
    parser.add_argument(
        '--navigator_visual_signature_clip_checkpoint', type=str, default=''
    )
    parser.add_argument(
        '--navigator_visual_signature_target_threshold', type=float, default=0.0
    )
    parser.add_argument(
        '--navigator_visual_signature_description_threshold', type=float, default=0.0
    )
    parser.add_argument(
        '--navigator_visual_signature_ambiguity_margin', type=float, default=1.0
    )
    parser.add_argument(
        '--navigator_map_caption_ambiguity_veto', action='store_true', default=False
    )
    parser.add_argument('--retain_dialog_history', action='store_true', default=False)


    parser.add_argument('--debug', action='store_true', default=False)

    
    return parser.parse_args()
