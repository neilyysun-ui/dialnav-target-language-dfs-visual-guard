# DialNav Challenge rules confirmation

**Leaderboard name:** SE team  
**Final entry:** Target-Language DFS with Visual Ambiguity Guard  
**Rules reviewed:** <https://happilee12.github.io/dialnav-challenge/#rules>, accessed 2026-08-20 UTC

To the best of our knowledge and based on the frozen code, configuration, and
execution records included with this delivery, we confirm that the submitted
execution follows the DialNav Challenge rules as understood below.

| Rule | Confirmation |
|---|---|
| Navigator and/or Guide may be modified | Both are modified through the submitted deterministic controller and STOP verifier. |
| Navigator-Guide communication must be natural language only | The Guide sends only generated natural-language text. It sends no target IDs, paths, images, or feature vectors. The Navigator's own visual observation is not transmitted by the Guide. |
| No manual annotation of evaluation data | No evaluation example was manually annotated. |
| No direct training/adaptation on val-seen, val-unseen, or Test | The method has no weight training. Its thresholds and controller were selected by train-only evidence and frozen before the final official execution. Official outcomes did not modify the submitted policy. |
| Test targets are for the Guide/evaluation protocol, not parameter tuning | The Guide uses task-supplied episode target nodes to produce up to five target-view language descriptions. Test outcomes were not used to change the method after freeze. |
| Dialog and navigation turns are unlimited | The method uses one dialog and an explicit 450-action cap. |
| No re-guess after episode termination | The policy emits one terminal STOP and does not restart or choose another completed rollout. |
| External resources must be disclosed | RAIN/RAINbow, RxR/R2R/CVDN provenance, Matterport3D, official RAINbow checkpoints, and OpenAI CLIP ViT-B/16 are disclosed in the report and manifests. No hosted API was used. |
| Seeds and execution details must be supplied | Seed 0, bootstrap seed 20260830, environment versions, exact thresholds, batch size, action cap, code, weights, and hashes are supplied. |

## Explicit interpretation disclosures

The method disables the scan-wide QFP localization/cache, and its final records have
zero QFP events. It still compares deterministic QG descriptions generated at
Guide-owned target nodes with descriptions generated at the Navigator's current
panorama. We disclose this as a **target-only language signature** and rely on
the fact that the actual inter-agent message is natural language only.

The Navigator uses exhaustive online DFS over observed adjacent edges, with a
450-action cap. It does not load a target route or use future observations.
Challenge rules state that navigation turns are not limited.

Earlier variants in the broader project had accessed official validation and
released-Test inputs/results. The promotion gate and frozen parameters use
train-only evidence, and the final official outcomes did not alter the method. We do
not claim project-wide Test blindness and provide this history so the organizers
can make the final compliance determination from complete information.

**Confirmation text for the email:**

> We confirm that the final SE team entry, Target-Language DFS with Visual
> Ambiguity Guard, follows the DialNav Challenge rules to the best of our knowledge. Its
> target-only natural-language signature, online DFS policy, external frozen
> models, seeds, and prior project-level official-split exposure are fully
> disclosed in the attached report and rules confirmation.
