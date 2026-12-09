# Using DisPAM

## Data protocol

`configs/splits/` defines disjoint training and evaluation case lists:
KiTS19 uses 179/20 cases, BraTS18 uses 228/57, and LiTS uses 104/27.
Use the same partitions for all training seeds and comparison methods.
HCDD and CDFT use a preset optimization budget of 100 epochs per stage.
Each stage selects the earliest epoch with the lowest mean training loss across batches. Selection uses the existing weak supervision and requires no additional volume labels. See `history.json` for the loss at each epoch.

Custom split files require nonempty `train` and `test` lists. An optional,
pairwise-disjoint `val` list enables validation monitoring during training;
validation scores do not select the exported checkpoints. Evaluation cases
are accessed only by the final evaluation script.

Download the datasets from their official providers and use these layouts:

```text
data/KiTS19/case_00000/imaging.nii.gz
data/KiTS19/case_00000/segmentation.nii.gz

data/BraTS18/HGG/<case_id>/<case_id>_flair.nii.gz
data/BraTS18/HGG/<case_id>/<case_id>_seg.nii.gz

data/LiTS/ct/volume-0.nii
data/LiTS/seg/segmentation-0.nii
```

Prepare one dataset and target at a time:

```bash
DATASET=kits19
DATA_ROOT=data/KiTS19
SPLIT=configs/splits/kits19.json
TARGET=kidney
PROMPT=mask
OUT="outputs/$DATASET/$PROMPT"
SEED=0

python scripts/prepare_dataset.py \
  --dataset "$DATASET" --dataset-root "$DATA_ROOT" \
  --split-file "$SPLIT" --splits train test --check-volumes \
  --output "$OUT/dataset.json"
```

Targets: `kidney`, `tumor` for KiTS19; `wt`, `tc`, `et` for BraTS18;
`liver`, `tumor` for LiTS. Full-volume labels provide evaluation references;
only the selected guiding slice initializes teacher propagation for training.

## Guiding-slice selection

Obtain the frozen PAM propagation checkpoint from its original provider and
place it at `checkpoints/pam/propmask.pth`. The box extension additionally
requires `checkpoints/pam/box2mask.pth`.

For an OpenAI-compatible multimodal endpoint, set `VLM_API_KEY` in your local
environment and supply its chat-completions URL through `VLM_ENDPOINT`:

```bash
python scripts/build_pam_cache.py \
  --dataset "$DATASET" --dataset-root "$DATA_ROOT" --split-file "$SPLIT" \
  --targets "$TARGET" --cache-root "$OUT/pam_cache" \
  --pam-checkpoint checkpoints/pam/propmask.pth \
  --prompt-type "$PROMPT" --prompt-file configs/vlm_prompts.json \
  --agent-backend api --agent-model gpt-5.5 \
  --agent-endpoint "$VLM_ENDPOINT" --device cuda:0 --seed "$SEED"
```

The agent makes one call per candidate with deterministic decoding parameters.
Candidates are examined in PASE order until an affirmative decision. If no
candidate is accepted for a present target, cache generation stops with an
error.

For replay, use `--agent-backend replay --agent-decisions <decisions.json>`
instead of the API options. The JSON maps `case_id/target/slice_index` to one
boolean, as in [the example](../examples/agent_decisions.example.json).
Build caches for `train`; use `--overwrite` to regenerate them.

For box experiments, set `PROMPT=box` before assigning `OUT` and add
`--box2mask-checkpoint checkpoints/pam/box2mask.pth`. Each present target
receives one box enclosing all of its foreground on the selected slice.

## Hard-Core Dual Distillation

Confident foreground or background agreement between the Dilation and Erosion
branches corrects the Normal-derived hard target; other voxels retain the
Normal prediction.

```bash
for MODEL in vista3d primusv2 segmambav2 urwkv; do
  python scripts/train_dual_distillation.py \
    --dataset "$DATASET" --dataset-root "$DATA_ROOT" --split-file "$SPLIT" \
    --cache-root "$OUT/pam_cache" --target "$TARGET" --model "$MODEL" \
    --output-dir "$OUT/dual/$TARGET/$MODEL/seed_$SEED" \
    --epochs 100 --device cuda:0 --amp --seed "$SEED"
done
```

Each student uses only training-case teacher targets for optimization.
Use each student’s `best.pt` for refinement. The latest epoch is also saved as `last.pt`.

## Consensus-Divergence refinement

```bash
CHECKPOINTS=(
  --checkpoint "vista3d=$OUT/dual/$TARGET/vista3d/seed_$SEED/best.pt"
  --checkpoint "primusv2=$OUT/dual/$TARGET/primusv2/seed_$SEED/best.pt"
  --checkpoint "segmambav2=$OUT/dual/$TARGET/segmambav2/seed_$SEED/best.pt"
  --checkpoint "urwkv=$OUT/dual/$TARGET/urwkv/seed_$SEED/best.pt"
)

python scripts/build_cdft_regions.py \
  --dataset "$DATASET" --dataset-root "$DATA_ROOT" --split-file "$SPLIT" \
  --target "$TARGET" "${CHECKPOINTS[@]}" \
  --output-root "$OUT/cdft_regions/seed_$SEED" \
  --device cuda:0 --amp --seed "$SEED"

python scripts/train_cdft.py \
  --dataset "$DATASET" --dataset-root "$DATA_ROOT" --split-file "$SPLIT" \
  --cache-root "$OUT/pam_cache" --region-root "$OUT/cdft_regions/seed_$SEED" \
  --target "$TARGET" "${CHECKPOINTS[@]}" \
  --output-dir "$OUT/cdft/$TARGET/seed_$SEED" \
  --epochs 100 --device cuda:0 --amp --seed "$SEED"
```

Regions are built on training cases from the frozen HCDD bank. CDFT saves all four students and the descriptors from the same lowest-loss epoch in `best/`. The latest bank remains in `last/`. Core hyperparameters are listed in
[the configuration](../configs/hyperparameters.json).

## Final test and aggregation

```bash
python scripts/evaluate.py \
  --dataset "$DATASET" --dataset-root "$DATA_ROOT" --split-file "$SPLIT" \
  --split test \
  --bank "$TARGET:vista3d=$OUT/cdft/$TARGET/seed_$SEED/best/vista3d.pt" \
  --bank "$TARGET:primusv2=$OUT/cdft/$TARGET/seed_$SEED/best/primusv2.pt" \
  --bank "$TARGET:segmambav2=$OUT/cdft/$TARGET/seed_$SEED/best/segmambav2.pt" \
  --bank "$TARGET:urwkv=$OUT/cdft/$TARGET/seed_$SEED/best/urwkv.pt" \
  --output-dir "$OUT/evaluation/seed_$SEED" \
  --device cuda:0 --amp --seed "$SEED"
```

Test prediction requires neither PAM nor a slice prompt. Evaluation defaults
to `--split test`; use `--split val` for diagnostics when a separate validation list is provided.

Repeat training and evaluation with seeds 0 through 4. Average each case across seeds, then compute the mean and population standard deviation across cases.

```bash
RUNS=()
for SEED in 0 1 2 3 4; do
  RUNS+=(--run "$OUT/evaluation/seed_$SEED/${TARGET}_cases.csv")
done
python scripts/aggregate_runs.py "${RUNS[@]}" \
  --output-dir "$OUT/evaluation/aggregate/$TARGET"
```

## Paired comparisons

Run one comparison per dataset, target, and baseline. Set `BASELINE` to the baseline name. Both CSV files contain
one row per case after averaging the five seeds.

```bash
python scripts/statistical_tests.py \
  --baseline "outputs/baselines/$BASELINE/$DATASET/aggregate/$TARGET/cases.csv" \
  --method "$OUT/evaluation/aggregate/$TARGET/cases.csv" \
  --output "$OUT/evaluation/aggregate/$TARGET/$BASELINE.json"
```

The script pairs rows by `case_id` and runs two-sided Wilcoxon signed-rank
tests for `dice`, `iou`, `hd95`, and `assd`. It reports raw and Holm-adjusted
p-values and uses the adjusted values for significance at α = 0.05.
