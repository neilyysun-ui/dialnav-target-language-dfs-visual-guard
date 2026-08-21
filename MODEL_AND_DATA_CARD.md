# Model and data card

- **Team / method:** SE team / Target-Language DFS with Visual Ambiguity Guard.
- **Contribution:** deterministic Guide-Navigator controller and visual STOP
  gate; no new model training.
- **Base code:** official RAINbow commit
  `4ef165fad77e675026958e16d9e516e523192a33` plus submitted overlay.
- **Frozen learned components:** official RAINbow DST Navigator, LANA QG and
  Answer Generator, GTL Localizer, and OpenAI CLIP ViT-B/16.
- **Upstream data provenance:** challenge-provided RAIN; RAINbow, which
  reformats RxR, R2R, and CVDN; Matterport3D imagery/connectivity.
- **Selection data:** 806 RAIN training episodes over 30 scans in three
  scan-disjoint folds.
- **Evaluation inputs:** official DialNav seen, unseen, and released Test
  annotations. Withheld Test dialog/trajectory references were unavailable.
- **Visual representation:** 36 CLIP-B/16 views per current panorama; no
  all-panorama retrieval.
- **API use:** none. Gemini, UniAPI, and hosted/commercial inference APIs were
  not used in training, selection, inference, or metric computation.
- **Execution:** Python 3.10.20, PyTorch 2.10.0, seed 0, batch size 1, one GPU,
  one dialog, and maximum 450 actions.
- **Known limitations:** deterministic exact-text signatures are
  checkpoint-sensitive; DFS is route-inefficient; nine of 285 released-Test
  episodes stopped outside a goal; hidden Test Score is unknown.
- **Compliance boundary:** scan-wide QFP and goal membership checks are
  disabled. The target-only language signature and historical project-level
  exposure to official splits are disclosed for organizer review.
- **Intended use:** reproduction and organizer audit of this DialNav entry.
  This package is not a claim of general embodied-navigation performance.
