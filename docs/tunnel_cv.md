# Nested five-fold evaluation on user-supplied tunnel faces

This script implements image-level stratification, inner model selection and held-out scoring. The original project photographs, expert masks and fold memberships are restricted. Running the script with other images estimates performance on that collection. It cannot reconstruct the private results from the public benchmark splits.

## Input

Use a directory containing either `manifest.csv` or all three files `manifest_train.csv`, `manifest_val.csv` and `manifest_test.csv`. The latter are pooled **before** splitting for this experiment. Keep any truly external field-validation faces outside this pool. Use one row per original image, with no augmented copies. The following shows the CSV schema and one illustrative row.

```csv
sample_id,source_project,confirmed_empty,image_path,mask_path,prior_path
example_01,site_A,0,images/example_01.jpg,masks/example_01.png,priors/example_01.npz
```

- Use unique, filename-safe IDs. Paths are relative to the manifest directory unless absolute.
- `source_project` identifies a stratum. This protocol does not hold out entire sites. Check for related photos or duplicate scene content before use. The script checks duplicate IDs and repeated paths only.
- Set `confirmed_empty` to 1 for a verified fracture-free image and 0 for a positive image. Supply a grayscale fracture mask at the original resolution, with background 0 and fracture pixels 255.
- Supply one Stage I archive per image. The `priors` array has shape `[5, height, width]`. Generate the priors with the frozen tunnel model and `--engine tunnel_exact`, without using the fracture annotations.
- For a split-only run the first three columns suffice. No image, annotation or prior files are read in this mode.

## Commands

Run these commands from the repository root. For an offline check, the following test creates temporary synthetic arrays and uses a tiny surrogate network to exercise the training and evaluation loop. It does not download weights.

```bash
python tests/test_cv.py -v
```

Generate and inspect the partitions before training.

```bash
python scripts/run_tunnel_cv.py --manifest-dir data/tunnel --output-root outputs/tunnel_cv --split-only
```

Train the Swin-Base branch followed by the conditioned local branch in all five folds. The backbones use pretrained weights from the model cache or their configured upstream providers.

```bash
python scripts/run_tunnel_cv.py --manifest-dir data/tunnel --output-root outputs/tunnel_cv
```

To include the independent local branch, probability post-fusion, UPerNet-Swin and SAM2-FT, use a separate output directory. Install the SAM 2 dependencies and supply the Hiera-L checkpoint.

```bash
python scripts/run_tunnel_cv.py --manifest-dir data/tunnel --output-root outputs/tunnel_cv_full --preset full --sam2-checkpoint weights/sam2_hiera_large.pt
```

Append `--folds 0 1` to run selected folds. Completed runs are reused by default. Supply `--force` to retrain the selected folds. Use a clean output directory if data, preprocessing, model weights or training code change. The configuration check records manifest metadata and paths, not file contents.

To recompute the pooled summaries from saved per-image scores, use the corresponding output directory.

```bash
python scripts/run_tunnel_cv.py --output-root outputs/tunnel_cv --aggregate-only
```

## Protocol and outputs

Original image IDs are sorted, shuffled within project and empty-status strata using seed 42 by default, and assigned to five held-out folds in round-robin order. Within the remaining images, each positive stratum containing at least four images contributes approximately one fifth to inner validation. The remaining positives and confirmed negatives form the training partition. Every fold needs training, validation and test samples. A run stops if the eligible strata leave an empty validation set.

The global and local models train for 55 epochs each. Inner-validation macro mIoU selects the checkpoint. The threshold grid runs from 0.35 to 0.60 in steps of 0.05. The fusion weights are 0, 0.15, 0.25, 0.35 and 0.45. Only inner validation selects the threshold and, where applicable, fusion weight. Held-out images are scored using locked settings and a fixed-threshold comparator. The post-fusion control combines the two independent branches after prediction. Neither control receives held-out labels in training.

- `splits_5fold.json` records the training, validation and test IDs for each fold.
- `fold*/<model>/` contains per-image scores, summaries and compact probability maps. Trained models also have a checkpoint. The global branch caches maps by fold and partition.
- `cv5_final_summary.json` and `cv5_leaderboard.csv` pool all held-out images. A model enters the leaderboard only after all five folds are complete. Macro mIoU averages image-level scores. Micro mIoU pools pixel counts before computing IoUs. Paired comparisons use 10,000 resamples. The geological component uses a common predicted rock boundary for both skeletons. An independent boundary audit requires separate manual rock annotations.

Keep generated IDs, checkpoints and probability maps private where the data agreement requires it.
