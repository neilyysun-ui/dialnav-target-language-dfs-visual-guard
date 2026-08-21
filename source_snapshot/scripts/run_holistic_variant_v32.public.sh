#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "Usage: $0 RUN_ID GPU_ID SPLIT ANNOTATION_PATH WTA_MODE [MAX_ACTION_LEN]" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAINBOW_ROOT="${PROJECT_ROOT}/external/RAINbow_v32"
MATTERSIM_BUILD="${PROJECT_ROOT}/external/Matterport3DSimulator/build-conda6"
PYTHON_BIN="${DIALNAV_PYTHON:-python}"
if [[ "${PYTHON_BIN}" == */* ]]; then
  PYTHON_PATH="$(realpath "${PYTHON_BIN}")"
else
  PYTHON_PATH="$(command -v "${PYTHON_BIN}")"
fi
ENV_LIB="$(dirname "$(dirname "${PYTHON_PATH}")")/lib"

RUN_ID="$1"
GPU_ID="$2"
SPLIT="$3"
ANNOTATION_PATH="$(realpath "$4")"
WTA_MODE="$5"
MAX_ACTION_LEN="${6:-50}"
THREADS="${DIALNAV_THREADS:-20}"
BATCH_SIZE="${DIALNAV_BATCH_SIZE:-8}"
MODE="${DIALNAV_MODE:-holistic}"
ANSWER_PATH_LEN="${DIALNAV_ANSWER_PATH_LEN:-20}"
ACT_VISITED_NODES="${DIALNAV_ACT_VISITED_NODES:-1}"
GUIDE_GOAL_CONFIRMATION="${DIALNAV_GUIDE_GOAL_CONFIRMATION:-0}"
GUIDE_GOAL_CONFIRMATION_MIN_STOP_PROB="${DIALNAV_GUIDE_GOAL_CONFIRMATION_MIN_STOP_PROB:-0.0}"
GUIDE_GOAL_CONFIRMATION_MIN_LOC_CONFIDENCE="${DIALNAV_GUIDE_GOAL_CONFIRMATION_MIN_LOC_CONFIDENCE:-0.0}"
GUIDE_GOAL_CONFIRMATION_MIN_ORDINARY_LOC_CONFIDENCE="${DIALNAV_GUIDE_GOAL_CONFIRMATION_MIN_ORDINARY_LOC_CONFIDENCE:-0.0}"
GUIDE_GOAL_CONFIRMATION_MIN_LOC_MARGIN="${DIALNAV_GUIDE_GOAL_CONFIRMATION_MIN_LOC_MARGIN:-0.0}"
GUIDE_CONFIRM_ONLY_PROPOSED_STOP="${DIALNAV_GUIDE_CONFIRM_ONLY_PROPOSED_STOP:-0}"
GUIDE_GOAL_FORCED_STOP="${DIALNAV_GUIDE_GOAL_FORCED_STOP:-0}"
GUIDE_VERIFY_PROPOSED_STOP="${DIALNAV_GUIDE_VERIFY_PROPOSED_STOP:-0}"
GUIDE_REJECT_UNCONFIRMED_STOP="${DIALNAV_GUIDE_REJECT_UNCONFIRMED_STOP:-0}"
GUIDE_MAX_STOP_REJECTIONS="${DIALNAV_GUIDE_MAX_STOP_REJECTIONS:--1}"
GUIDE_FOLLOW_RECOVERY_ROUTE="${DIALNAV_GUIDE_FOLLOW_RECOVERY_ROUTE:-0}"
GUIDE_VERIFY_ROUTE_END="${DIALNAV_GUIDE_VERIFY_ROUTE_END:-0}"
GUIDE_VERIFY_ROUTE_END_MIN_STOP_PROBABILITY="${DIALNAV_GUIDE_VERIFY_ROUTE_END_MIN_STOP_PROBABILITY:-0.0}"
GUIDE_GT_ASK_TIMING="${DIALNAV_GUIDE_GT_ASK_TIMING:-0}"
GUIDE_TEMPORAL_LOC_RERANK="${DIALNAV_GUIDE_TEMPORAL_LOC_RERANK:-0}"
GUIDE_TEMPORAL_LOC_RERANK_WEIGHT="${DIALNAV_GUIDE_TEMPORAL_LOC_RERANK_WEIGHT:-0.5}"
GUIDE_TEMPORAL_LOC_RERANK_TOP_K="${DIALNAV_GUIDE_TEMPORAL_LOC_RERANK_TOP_K:-5}"
GUIDE_TEMPORAL_GOAL_CONTRADICTION_VETO="${DIALNAV_GUIDE_TEMPORAL_GOAL_CONTRADICTION_VETO:-0}"
GUIDE_TEMPORAL_GOAL_CONTRADICTION_MIN_RAW_CONFIDENCE="${DIALNAV_GUIDE_TEMPORAL_GOAL_CONTRADICTION_MIN_RAW_CONFIDENCE:-0.7}"
GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE="${DIALNAV_GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE:-0}"
GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE_MIN_RAW_CONFIDENCE="${DIALNAV_GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE_MIN_RAW_CONFIDENCE:-0.3}"
GUIDE_SHARE_TARGET_DESCRIPTION="${DIALNAV_GUIDE_SHARE_TARGET_DESCRIPTION:-0}"
GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS="${DIALNAV_GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS:-0}"
GUIDE_TARGET_DESCRIPTION_LIMIT="${DIALNAV_GUIDE_TARGET_DESCRIPTION_LIMIT:-1}"
NAVIGATOR_LANGUAGE_DFS="${DIALNAV_NAVIGATOR_LANGUAGE_DFS:-0}"
NAVIGATOR_VISUAL_SIGNATURE_GATE="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_GATE:-0}"
NAVIGATOR_VISUAL_SIGNATURE_FEATURES="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_FEATURES:-${PROJECT_ROOT}/artifacts/features/clip_b16_views_v1.hdf5}"
NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT:?set DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT}"
NAVIGATOR_VISUAL_SIGNATURE_TARGET_THRESHOLD="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_TARGET_THRESHOLD:-0.0}"
NAVIGATOR_VISUAL_SIGNATURE_DESCRIPTION_THRESHOLD="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_DESCRIPTION_THRESHOLD:-0.0}"
NAVIGATOR_VISUAL_SIGNATURE_AMBIGUITY_MARGIN="${DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_AMBIGUITY_MARGIN:-1.0}"
NAVIGATOR_MAP_CAPTION_AMBIGUITY_VETO="${DIALNAV_NAVIGATOR_MAP_CAPTION_AMBIGUITY_VETO:-0}"
RETAIN_DIALOG_HISTORY="${DIALNAV_RETAIN_DIALOG_HISTORY:-0}"
QUESTION_FINGERPRINTS="${DIALNAV_QUESTION_FINGERPRINTS:-0}"
QUESTION_FINGERPRINT_CACHE="${DIALNAV_QUESTION_FINGERPRINT_CACHE:-${PROJECT_ROOT}/artifacts/cache/q_rainbow_fingerprints.json}"
QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K="${DIALNAV_QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K:-0}"
QUESTION_FINGERPRINT_ACCEPT_BUDGET="${DIALNAV_QUESTION_FINGERPRINT_ACCEPT_BUDGET:-0}"
NAVIGATOR_TEXT_ROUTE_END_MODEL="${DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MODEL:-}"
NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_PROBABILITY="${DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_PROBABILITY:-0.0}"
NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_RATIO="${DIALNAV_NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_RATIO:-0.0}"
RUN_DIR="${PROJECT_ROOT}/artifacts/runs/${RUN_ID}"
LOG_PATH="${PROJECT_ROOT}/logs/${RUN_ID}.log"

if [[ "${SPLIT}" != "val_seen" && "${SPLIT}" != "val_unseen" && "${SPLIT}" != "test" ]]; then
  echo "SPLIT must be val_seen, val_unseen, or test" >&2
  exit 2
fi
if ! [[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "DIALNAV_BATCH_SIZE must be a positive integer" >&2
  exit 2
fi
if [[ -f "${RUN_DIR}/submit.json" ]]; then
  echo "Refusing to overwrite completed run: ${RUN_DIR}" >&2
  exit 3
fi

mkdir -p "${RUN_DIR}" "$(dirname "${LOG_PATH}")"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export PYTHONPATH="${MATTERSIM_BUILD}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${ENV_LIB}:${MATTERSIM_BUILD}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

annotation_args=()
if [[ "${SPLIT}" == "val_seen" ]]; then
  annotation_args+=(--val_seen_anno_paths "${ANNOTATION_PATH}")
elif [[ "${SPLIT}" == "test" ]]; then
  annotation_args+=(--test_anno_paths "${ANNOTATION_PATH}")
else
  annotation_args+=(--val_unseen_anno_paths "${ANNOTATION_PATH}")
fi
nav_flags=()
if [[ "${ACT_VISITED_NODES}" == "1" ]]; then
  nav_flags+=(--nav_act_visited_nodes)
elif [[ "${ACT_VISITED_NODES}" != "0" ]]; then
  echo "DIALNAV_ACT_VISITED_NODES must be 0 or 1" >&2
  exit 2
fi
guide_flags=()
if [[ "${GUIDE_GOAL_CONFIRMATION}" == "1" ]]; then
  guide_flags+=(
    --guide_goal_confirmation
    --guide_goal_confirmation_min_stop_prob "${GUIDE_GOAL_CONFIRMATION_MIN_STOP_PROB}"
    --guide_goal_confirmation_min_loc_confidence "${GUIDE_GOAL_CONFIRMATION_MIN_LOC_CONFIDENCE}"
    --guide_goal_confirmation_min_ordinary_loc_confidence "${GUIDE_GOAL_CONFIRMATION_MIN_ORDINARY_LOC_CONFIDENCE}"
    --guide_goal_confirmation_min_loc_margin "${GUIDE_GOAL_CONFIRMATION_MIN_LOC_MARGIN}"
  )
elif [[ "${GUIDE_GOAL_CONFIRMATION}" != "0" ]]; then
  echo "DIALNAV_GUIDE_GOAL_CONFIRMATION must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_CONFIRM_ONLY_PROPOSED_STOP}" == "1" ]]; then
  if [[ "${GUIDE_GOAL_CONFIRMATION}" != "1" || "${GUIDE_VERIFY_PROPOSED_STOP}" != "1" ]]; then
    echo "confirm-only-proposed-stop requires goal confirmation and STOP verification" >&2
    exit 2
  fi
  guide_flags+=(--guide_confirm_only_proposed_stop)
elif [[ "${GUIDE_CONFIRM_ONLY_PROPOSED_STOP}" != "0" ]]; then
  echo "DIALNAV_GUIDE_CONFIRM_ONLY_PROPOSED_STOP must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_GOAL_FORCED_STOP}" == "1" ]]; then
  guide_flags+=(--guide_goal_confirmation --guide_goal_forced_stop)
elif [[ "${GUIDE_GOAL_FORCED_STOP}" != "0" ]]; then
  echo "DIALNAV_GUIDE_GOAL_FORCED_STOP must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_VERIFY_PROPOSED_STOP}" == "1" ]]; then
  guide_flags+=(
    --guide_goal_confirmation
    --guide_goal_forced_stop
    --guide_verify_proposed_stop
  )
elif [[ "${GUIDE_VERIFY_PROPOSED_STOP}" != "0" ]]; then
  echo "DIALNAV_GUIDE_VERIFY_PROPOSED_STOP must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_REJECT_UNCONFIRMED_STOP}" == "1" ]]; then
  if ! [[ "${GUIDE_MAX_STOP_REJECTIONS}" =~ ^-1$|^[0-9]+$ ]]; then
    echo "DIALNAV_GUIDE_MAX_STOP_REJECTIONS must be -1 or a non-negative integer" >&2
    exit 2
  fi
  guide_flags+=(
    --guide_goal_confirmation
    --guide_goal_forced_stop
    --guide_verify_proposed_stop
    --guide_reject_unconfirmed_stop
    --guide_max_stop_rejections "${GUIDE_MAX_STOP_REJECTIONS}"
  )
elif [[ "${GUIDE_REJECT_UNCONFIRMED_STOP}" != "0" ]]; then
  echo "DIALNAV_GUIDE_REJECT_UNCONFIRMED_STOP must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_FOLLOW_RECOVERY_ROUTE}" == "1" ]]; then
  if [[ "${GUIDE_REJECT_UNCONFIRMED_STOP}" != "1" ]]; then
    echo "recovery-route commitment requires STOP rejection" >&2
    exit 2
  fi
  guide_flags+=(--guide_follow_recovery_route)
elif [[ "${GUIDE_FOLLOW_RECOVERY_ROUTE}" != "0" ]]; then
  echo "DIALNAV_GUIDE_FOLLOW_RECOVERY_ROUTE must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_VERIFY_ROUTE_END}" == "1" ]]; then
  guide_flags+=(
    --guide_verify_route_end
    --guide_verify_route_end_min_stop_probability "${GUIDE_VERIFY_ROUTE_END_MIN_STOP_PROBABILITY}"
  )
elif [[ "${GUIDE_VERIFY_ROUTE_END}" != "0" ]]; then
  echo "DIALNAV_GUIDE_VERIFY_ROUTE_END must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_GT_ASK_TIMING}" == "1" ]]; then
  guide_flags+=(--guide_gt_ask_timing)
elif [[ "${GUIDE_GT_ASK_TIMING}" != "0" ]]; then
  echo "DIALNAV_GUIDE_GT_ASK_TIMING must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_TEMPORAL_LOC_RERANK}" == "1" ]]; then
  if ! [[ "${GUIDE_TEMPORAL_LOC_RERANK_TOP_K}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DIALNAV_GUIDE_TEMPORAL_LOC_RERANK_TOP_K must be a positive integer" >&2
    exit 2
  fi
  if [[ ( "${QUESTION_FINGERPRINTS}" != "0" && "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" == "0" ) || "${NAVIGATOR_LANGUAGE_DFS}" != "0" ]]; then
    echo "temporal localization reranking requires ordinary GTL localization" >&2
    exit 2
  fi
  guide_flags+=(
    --guide_temporal_loc_rerank
    --guide_temporal_loc_rerank_weight "${GUIDE_TEMPORAL_LOC_RERANK_WEIGHT}"
    --guide_temporal_loc_rerank_top_k "${GUIDE_TEMPORAL_LOC_RERANK_TOP_K}"
  )
elif [[ "${GUIDE_TEMPORAL_LOC_RERANK}" != "0" ]]; then
  echo "DIALNAV_GUIDE_TEMPORAL_LOC_RERANK must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_TEMPORAL_GOAL_CONTRADICTION_VETO}" == "1" ]]; then
  if [[ "${GUIDE_TEMPORAL_LOC_RERANK}" != "1" ]]; then
    echo "temporal goal contradiction veto requires temporal reranking" >&2
    exit 2
  fi
  guide_flags+=(
    --guide_temporal_goal_contradiction_veto
    --guide_temporal_goal_contradiction_min_raw_confidence "${GUIDE_TEMPORAL_GOAL_CONTRADICTION_MIN_RAW_CONFIDENCE}"
  )
elif [[ "${GUIDE_TEMPORAL_GOAL_CONTRADICTION_VETO}" != "0" ]]; then
  echo "DIALNAV_GUIDE_TEMPORAL_GOAL_CONTRADICTION_VETO must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE}" == "1" ]]; then
  if [[ "${GUIDE_TEMPORAL_LOC_RERANK}" != "1" || "${GUIDE_VERIFY_PROPOSED_STOP}" != "1" ]]; then
    echo "temporal STOP-goal override requires temporal reranking and STOP verification" >&2
    exit 2
  fi
  guide_flags+=(
    --guide_temporal_stop_goal_override
    --guide_temporal_stop_goal_override_min_raw_confidence "${GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE_MIN_RAW_CONFIDENCE}"
  )
elif [[ "${GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE}" != "0" ]]; then
  echo "DIALNAV_GUIDE_TEMPORAL_STOP_GOAL_OVERRIDE must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_SHARE_TARGET_DESCRIPTION}" == "1" ]]; then
  if ! [[ "${GUIDE_TARGET_DESCRIPTION_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DIALNAV_GUIDE_TARGET_DESCRIPTION_LIMIT must be a positive integer" >&2
    exit 2
  fi
  guide_flags+=(
    --guide_share_target_description
    --guide_target_description_limit "${GUIDE_TARGET_DESCRIPTION_LIMIT}"
  )
elif [[ "${GUIDE_SHARE_TARGET_DESCRIPTION}" != "0" ]]; then
  echo "DIALNAV_GUIDE_SHARE_TARGET_DESCRIPTION must be 0 or 1" >&2
  exit 2
fi
if [[ "${GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS}" == "1" ]]; then
  if [[ "${GUIDE_SHARE_TARGET_DESCRIPTION}" != "1" ]]; then
    echo "goal-only target descriptions require Guide target-description sharing" >&2
    exit 2
  fi
  if [[ "${QUESTION_FINGERPRINTS}" != "0" && "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" == "0" ]]; then
    echo "goal-only target descriptions prohibit a QFP evaluation-scan index" >&2
    exit 2
  fi
  guide_flags+=(--guide_goal_only_target_descriptions)
elif [[ "${GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS}" != "0" ]]; then
  echo "DIALNAV_GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS must be 0 or 1" >&2
  exit 2
fi
if [[ "${NAVIGATOR_LANGUAGE_DFS}" == "1" ]]; then
  if [[ "${GUIDE_SHARE_TARGET_DESCRIPTION}" != "1" ]]; then
    echo "language DFS requires target descriptions" >&2
    exit 2
  fi
  if [[ "${QUESTION_FINGERPRINTS}" != "1" && "${GUIDE_GOAL_ONLY_TARGET_DESCRIPTIONS}" != "1" ]]; then
    echo "language DFS requires either QFP or goal-only target descriptions" >&2
    exit 2
  fi
  guide_flags+=(--navigator_language_dfs)
elif [[ "${NAVIGATOR_LANGUAGE_DFS}" != "0" ]]; then
  echo "DIALNAV_NAVIGATOR_LANGUAGE_DFS must be 0 or 1" >&2
  exit 2
fi
visual_signature_flags=()
if [[ "${NAVIGATOR_VISUAL_SIGNATURE_GATE}" == "1" ]]; then
  if [[ "${GUIDE_SHARE_TARGET_DESCRIPTION}" != "1" ]]; then
    echo "visual signature gate requires target descriptions" >&2
    exit 2
  fi
  if [[ "${QUESTION_FINGERPRINTS}" != "0" && "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" == "0" ]]; then
    echo "visual signature gate prohibits QFP evaluation-scan indexes" >&2
    exit 2
  fi
  NAVIGATOR_VISUAL_SIGNATURE_FEATURES="$(realpath "${NAVIGATOR_VISUAL_SIGNATURE_FEATURES}")"
  NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT="$(realpath "${NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT}")"
  visual_signature_flags+=(
    --navigator_visual_signature_gate
    --navigator_visual_signature_features "${NAVIGATOR_VISUAL_SIGNATURE_FEATURES}"
    --navigator_visual_signature_clip_checkpoint "${NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT}"
    --navigator_visual_signature_target_threshold "${NAVIGATOR_VISUAL_SIGNATURE_TARGET_THRESHOLD}"
    --navigator_visual_signature_description_threshold "${NAVIGATOR_VISUAL_SIGNATURE_DESCRIPTION_THRESHOLD}"
    --navigator_visual_signature_ambiguity_margin "${NAVIGATOR_VISUAL_SIGNATURE_AMBIGUITY_MARGIN}"
  )
elif [[ "${NAVIGATOR_VISUAL_SIGNATURE_GATE}" != "0" ]]; then
  echo "DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_GATE must be 0 or 1" >&2
  exit 2
fi
if [[ "${NAVIGATOR_MAP_CAPTION_AMBIGUITY_VETO}" == "1" ]]; then
  if [[ "${NAVIGATOR_VISUAL_SIGNATURE_GATE}" != "1" || "${QUESTION_FINGERPRINTS}" != "1" || "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" == "0" ]]; then
    echo "map-caption ambiguity veto requires visual STOP and GTL-supported QFP" >&2
    exit 2
  fi
  visual_signature_flags+=(--navigator_map_caption_ambiguity_veto)
elif [[ "${NAVIGATOR_MAP_CAPTION_AMBIGUITY_VETO}" != "0" ]]; then
  echo "DIALNAV_NAVIGATOR_MAP_CAPTION_AMBIGUITY_VETO must be 0 or 1" >&2
  exit 2
fi
history_flags=()
if [[ "${RETAIN_DIALOG_HISTORY}" == "1" ]]; then
  history_flags+=(--retain_dialog_history)
elif [[ "${RETAIN_DIALOG_HISTORY}" != "0" ]]; then
  echo "DIALNAV_RETAIN_DIALOG_HISTORY must be 0 or 1" >&2
  exit 2
fi
localization_flags=()
if [[ "${QUESTION_FINGERPRINTS}" == "1" ]]; then
  if ! [[ "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" =~ ^[0-9]+$ ]]; then
    echo "DIALNAV_QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K must be non-negative" >&2
    exit 2
  fi
  if [[ "${QUESTION_FINGERPRINT_CACHE}" != /* ]]; then
    QUESTION_FINGERPRINT_CACHE="${PROJECT_ROOT}/${QUESTION_FINGERPRINT_CACHE}"
  fi
  if [[ "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" != "0" && ! -f "${QUESTION_FINGERPRINT_CACHE}" ]]; then
    echo "GTL-supported fingerprint cache not found: ${QUESTION_FINGERPRINT_CACHE}" >&2
    exit 2
  fi
  localization_flags+=(
    --loc_question_fingerprints
    --loc_question_fingerprint_cache "${QUESTION_FINGERPRINT_CACHE}"
    --loc_question_fingerprint_require_gtl_top_k "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}"
  )
elif [[ "${QUESTION_FINGERPRINTS}" != "0" ]]; then
  echo "DIALNAV_QUESTION_FINGERPRINTS must be 0 or 1" >&2
  exit 2
fi
if [[ "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" != "0" && "${QUESTION_FINGERPRINTS}" != "1" ]]; then
  echo "GTL-supported fingerprints require DIALNAV_QUESTION_FINGERPRINTS=1" >&2
  exit 2
fi
if ! [[ "${QUESTION_FINGERPRINT_ACCEPT_BUDGET}" =~ ^[0-9]+$ ]]; then
  echo "DIALNAV_QUESTION_FINGERPRINT_ACCEPT_BUDGET must be a non-negative integer" >&2
  exit 2
fi
if [[ "${QUESTION_FINGERPRINT_ACCEPT_BUDGET}" != "0" ]]; then
  if [[ "${QUESTION_FINGERPRINTS}" != "1" || "${QUESTION_FINGERPRINT_REQUIRE_GTL_TOP_K}" == "0" ]]; then
    echo "QFP accept budget requires GTL-supported fingerprints" >&2
    exit 2
  fi
  if [[ "${BATCH_SIZE}" != "1" ]]; then
    echo "QFP accept budget requires DIALNAV_BATCH_SIZE=1" >&2
    exit 2
  fi
  localization_flags+=(
    --loc_question_fingerprint_accept_budget "${QUESTION_FINGERPRINT_ACCEPT_BUDGET}"
  )
fi
text_route_flags=()
if [[ -n "${NAVIGATOR_TEXT_ROUTE_END_MODEL}" ]]; then
  if [[ "${NAVIGATOR_TEXT_ROUTE_END_MODEL}" != /* ]]; then
    NAVIGATOR_TEXT_ROUTE_END_MODEL="${PROJECT_ROOT}/${NAVIGATOR_TEXT_ROUTE_END_MODEL}"
  fi
  if [[ ! -f "${NAVIGATOR_TEXT_ROUTE_END_MODEL}" ]]; then
    echo "text route-length model not found: ${NAVIGATOR_TEXT_ROUTE_END_MODEL}" >&2
    exit 2
  fi
  text_route_flags+=(
    --navigator_text_route_end_model "${NAVIGATOR_TEXT_ROUTE_END_MODEL}"
    --navigator_text_route_end_min_stop_probability "${NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_PROBABILITY}"
    --navigator_text_route_end_min_stop_ratio "${NAVIGATOR_TEXT_ROUTE_END_MIN_STOP_RATIO}"
  )
fi

cd "${RAINBOW_ROOT}/holistic"
"${PYTHON_PATH}" -u main.py \
  --id "${RUN_ID}" \
  --seed 0 \
  --output_path "${RUN_DIR}" \
  --basepath "${RAINBOW_ROOT}" \
  --connectivity_dir "${RAINBOW_ROOT}/dataset/connectivity" \
  "${annotation_args[@]}" \
  --qa_clip_tokenizer_path "${RAINBOW_ROOT}/dataset/modules/clip_tokenizer/bpe_simple_vocab_16e6.txt.gz" \
  --env_names "${SPLIT}" \
  --batch_size "${BATCH_SIZE}" \
  --max_action_len "${MAX_ACTION_LEN}" \
  --mode "${MODE}" \
  --nav_resume_file "${RAINBOW_ROOT}/dataset/checkpoints/nav_rainbow" \
  --nav_model DST \
  "${nav_flags[@]}" \
  --qg_resume_file "${RAINBOW_ROOT}/dataset/checkpoints/q_rainbow" \
  --wta_mode "${WTA_MODE}" \
  --ag_resume_file "${RAINBOW_ROOT}/dataset/checkpoints/a_rainbow" \
  --ag_max_answer_seen_path "${ANSWER_PATH_LEN}" \
  "${text_route_flags[@]}" \
  "${guide_flags[@]}" \
  "${visual_signature_flags[@]}" \
  "${history_flags[@]}" \
  --loc_resume_file "${RAINBOW_ROOT}/dataset/checkpoints/loc_rainbow.pth" \
  "${localization_flags[@]}" \
  --loc_model GTL 2>&1 | tee "${LOG_PATH}"
