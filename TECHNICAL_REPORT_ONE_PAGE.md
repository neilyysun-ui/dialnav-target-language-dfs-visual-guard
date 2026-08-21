# Target-Language DFS with Visual Ambiguity Guard

**Team:** SE team  
**Entry:** Target-Language DFS with Visual Ambiguity Guard  
**Purpose:** Final prize-candidate technical report; the PDF is the controlling one-page A4 version.

## Method

Our method is a single online Guide-Navigator policy. At the first dialog turn, the
Guide uses the task-supplied target nodes and ordinary frozen GTL localization
to order them by graph distance. It runs frozen RAINbow/LANA question generation
(QG) at at most five target nodes, deduplicates the outputs, and sends those
natural-language target-view descriptions to the Navigator. It sends no target
node ID, target path, image, visual feature, success label, or hidden reference.

The Navigator performs depth-first search (DFS) over adjacent edges observed
online. At each visited panorama, the same QG creates a current-view
description. Normalized exact equality with a Guide description proposes STOP.
The proposal must pass current-panorama CLIP ViT-B/16 target and description
thresholds of 0.24636824429035187 and 0.25656741857528687. If the description
omits the target noun, at least one normalized evidence channel must reach 1.12.
A rejected exact match can be revisited only after DFS exhaustion, along
observed parent edges. There is no all-panorama retrieval, ground-truth goal
check, trajectory splice, parallel-rollout selection, or second terminal guess.
Scan-wide QFP is disabled and produced zero final events, although deterministic
exact QG equality is disclosed as a target-only language signature.

## Data, models, and external resources

Selection used 806 challenge-provided RAIN training episodes from 30 scans in
three scan-disjoint folds. Matterport3D imagery/connectivity and official
DialNav split annotations are runtime inputs. Frozen learned components are the
official RAINbow DST Navigator, LANA QG and Answer Generator, and GTL Localizer
from RAINbow commit `4ef165fad77e675026958e16d9e516e523192a33`.
Their upstream data are RAIN and RAINbow; RAINbow reformats RxR, R2R, and CVDN.
OpenAI CLIP ViT-B/16 is the only additional pretrained model. The method trains no
new weights. The five exact runtime checkpoints are supplied and hashed in
`WEIGHTS_MANIFEST.json`. No Gemini, UniAPI, commercial API, hosted model,
manual evaluation annotation, or private external dataset was used.

## Selection and execution

The two CLIP thresholds were calibrated in an earlier train-only stage. The
1.12 margin was promoted after all three train-only folds exceeded V28, with
aggregate Score/SR 97.9416/98.0149, 1.0 mean dialogs, fewer than 160 mean steps
per fold, zero false strict/recovery STOPs, and zero QFP events. The
scan-clustered Score gain over V28 was 26.0829 points (95% CI
[22.1447, 30.2724], 10,000 samples, bootstrap seed 20260830).

Final inference used Python 3.10.20, PyTorch 2.10.0, one NVIDIA GPU, seed 0,
batch size 1, deterministic decoding/controller order, one dialog per episode,
at most five target descriptions, and a 450-action cap. There is no optimizer,
epoch count, or method-training seed because the controller is deterministic and
all learned components are frozen.

## Results and scope

| Split | Episodes | Score (%) | SR (%) | Mean steps |
|---|---:|---:|---:|---:|
| Train-only CV | 806 | 97.9416 | 98.0149 | 125.39 |
| Official seen | 91 | 95.6044 | 95.6044 | 121.57 |
| Official unseen | 241 | 97.7962 | 97.9253 | 114.10 |
| Released Test | 285 | hidden | 96.8421 | 126.84 |

Released-Test SR is 276/285 and is not the hidden final ranking Score. Nine
released-Test episodes stopped outside a goal after passing the visual gate.
Exact equality is checkpoint-sensitive and exhaustive DFS is inefficient.

The method was frozen from train-only evidence before one final official execution;
official outcomes did not change it. Earlier project variants had accessed
official validation and released-Test inputs/results, so project-wide Test
blindness is not claimed. The final policy uses natural-language-only
Guide-Navigator communication and one terminal decision. The accompanying code,
weights, configurations, exact submission, evidence, seeds, and hashes permit
reconstruction. See `RULES_CONFIRMATION.md` for the signed-text confirmation
and disclosed interpretation boundaries.
