# Target-Language DFS with Visual Ambiguity Guard: reproducibility

## 1. Scope

The method adds a deterministic controller to frozen upstream components. It has no
training stage and no newly trained weights. Reproduction therefore consists
of reconstructing the pinned code environment, installing the exact five
checkpoints, converting the official CLIP view features, and running inference
with the frozen configuration.

The provided `submission.json` is the immutable final output. Reproduction is
not permission to tune on validation or Test.

## 2. Environment and upstream code

Recorded core environment:

```text
Python 3.10.20
PyTorch 2.10.0
NumPy 1.23.5
NetworkX 2.5.1
h5py 3.11.0
Transformers 4.30.0
clip 1.0
```

Install the official Matterport3D simulator and the full RAINbow dependencies.
Then create a clean workspace and overlay the submitted source:

```bash
git clone https://github.com/happilee12/RAINbow.git workspace/external/RAINbow_v32
git -C workspace/external/RAINbow_v32 checkout 4ef165fad77e675026958e16d9e516e523192a33
cp -a source_snapshot/external/RAINbow_v32/. workspace/external/RAINbow_v32/
cp -a source_snapshot/scripts workspace/
cp -a source_snapshot/configs workspace/
```

The full overlay files are authoritative. `source_snapshot/v32_against_upstream.patch`
is an additional review aid.

## 3. Install exact runtime weights

Copy the supplied files as follows:

```bash
install -d workspace/external/RAINbow_v32/dataset/checkpoints
cp weights/nav_rainbow weights/q_rainbow weights/a_rainbow \
  weights/loc_rainbow.pth workspace/external/RAINbow_v32/dataset/checkpoints/
cp weights/ViT-B-16.pt /path/to/private/clip-cache/ViT-B-16.pt
sha256sum -c WEIGHTS_CHECKSUMS.sha256
```

All byte sizes, roles, origins, and hashes are in `WEIGHTS_MANIFEST.json`.
These files are unmodified official RAINbow checkpoints and OpenAI CLIP
ViT-B/16. Respect the upstream licenses and data terms.

## 4. Prepare visual features

Obtain the official `CLIP-ViT-B-16-views.tsv` and convert it to random-access
HDF5:

```bash
cd workspace
python scripts/convert_clip_b16_tsv_to_hdf5.py \
  --input external/RAINbow_v32/dataset/features/CLIP-ViT-B-16-views.tsv \
  --output artifacts/features/clip_b16_views_v1.hdf5 \
  --audit artifacts/features/clip_b16_views_v1.audit.json
sha256sum artifacts/features/clip_b16_views_v1.hdf5
```

Expected HDF5 SHA256:

```text
46195e86f29b8c367749d6f74e5d9033e635e227b87e144ddfee22dfc4040860
```

## 5. Frozen settings and inference

```bash
cd workspace
set -a
source configs/v32_a_ambiguity_guard.public.env
source configs/v22_a_visual_signature_full.env
set +a
export DIALNAV_PYTHON=/path/to/python
export DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_FEATURES="$PWD/artifacts/features/clip_b16_views_v1.hdf5"
export DIALNAV_NAVIGATOR_VISUAL_SIGNATURE_CLIP_CHECKPOINT=/path/to/private/clip-cache/ViT-B-16.pt

bash scripts/run_holistic_variant_v32.public.sh \
  REPRODUCTION_RUN 0 test /path/to/test_public.json ctc_0.7_2 450
```

The runner hard-codes seed 0 and refuses to overwrite a completed
`submit.json`. Frozen values are batch size 1, maximum 450 actions, at most five
target descriptions, CLIP thresholds 0.24636824429035187 and
0.25656741857528687, and ambiguity margin 1.12. QFP localization, goal
confirmation, forced STOP, temporal localization, hosted APIs, and post-hoc
rollout selection are disabled.

The exact final execution used one NVIDIA GPU and one dialog per episode.
There is no optimizer, learning rate, epoch count, or method-training seed.
The train-CV cluster bootstrap used seed 20260830 with 10,000 samples.

## 6. Static checks and output reconstruction

Run the unit tests from the complete `workspace` **after** the pinned upstream
checkout has been created and the submitted overlay has been applied. The
snapshot intentionally contains changed/added files rather than a second full
copy of every upstream dependency, so the core import test is not standalone.

```bash
cd workspace
python scripts/test_v32_ambiguity_guard.py
python scripts/test_build_submission.py
PYTHONPATH=scripts python scripts/test_audit_route_verify_run.py
bash -n scripts/run_holistic_variant_v32.public.sh
cd ..
sha256sum -c submission.json.sha256
```

For a rerun, audit trajectories with `audit_route_verify_run.py` and
`audit_v32_ambiguity_guard.py`, then assemble the three splits with
`build_submission.py`. The exact delivered output contains 617 records and has
SHA256:

```text
56e2596e5fc17f02439352e9ef76e4e0694c64715be67e67ae6caa929e47c652
```

Expected aggregate metrics are recorded in
`results/FINAL_AGGREGATE_RESULTS.json`. Raw per-run logs are excluded from the
delivery because they contain machine-local paths and evaluation identifiers;
they are not required by the policy or reconstruction steps. A path-redacted
copy can be supplied privately if the organizers request additional audit rows.
