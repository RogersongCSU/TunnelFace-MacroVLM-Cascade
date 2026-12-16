# Training, evaluation and data preparation

Run commands from the repository root after [installing the model dependencies](../README.md#model-dependencies). Use a fresh output directory when changing data, splits or training settings. The examples specify one seed and illustrate usage. Record the environment, seed, checkpoint, threshold and fusion weight for each experiment.

## User-supplied tunnel faces

Create `data/tunnel/manifest_train.csv`, `manifest_val.csv` and `manifest_test.csv`. The first two are sufficient for fitting the global and local branches. Each file uses the following schema with relative paths based on the CSV location.

```csv
sample_id,source_project,confirmed_empty,image_path,mask_path,prior_path
face_001,site_A,0,images/face_001.jpg,masks/face_001.png,priors/face_001.npz
```

Use one unique ID per original photo. Keep related views and all augmentations of one image in the same split. Use an aligned 8-bit fracture mask with 255 for fractures and 0 for background. Set `confirmed_empty` to 1 only for verified negative images. The example assumes the image stem equals the ID.

### Stage I

```bash
python scripts/run_stage1_priors.py --input data/tunnel/images --output-dir data/tunnel/priors --domain tunnel_face --sam2-checkpoint weights/sam2_hiera_large.pt
```

The default `--engine auto` selects `tunnel_exact` for tunnel faces. This places prompts on the native raster with a 12% interior inset. GeoCrack and S2DS use the domain engine on the cache grid with a 10% inset. Each archive contains a five-channel `priors` array and JSON metadata. Use a new cache directory or `--overwrite` when changing the input image, weights or prompts. Older archives without engine tags require regeneration. To use a local CLIPSeg directory, add `--clipseg-source weights/clipseg`.

For IDs that differ from image stems, pass each CSV to `--input` in turn. The reader uses `sample_id` and `image_path`. The masks are not used in prior generation.

### Stage II

```bash
python src/stage2_hetero_cascade/train_stage2_cascade.py --variant swin_base_film_whole --prepared-dir data/tunnel --output-dir outputs/global --seed 42 --tta-mode none
python src/stage2_hetero_cascade/train_stage2_cascade.py --variant convnext_film_hetero_cascade --prepared-dir data/tunnel --stage1-ckpt outputs/global/train/best.pt --output-dir outputs/local --seed 42 --tta-mode none
```

Here `--stage1-ckpt` designates the global branch within the cascade. The spatial priors enter separately through `prior_path`. The trainer loads both training and validation images into RAM. For single-image prediction with this checkpoint format, see [inference](inference.md). Select the decision threshold and fusion weight using validation images before scoring held-out data.

To evaluate the proposed cascade with the separate benchmark runner, use the three manifests and the following command. The runner fits its own global and local models and exports calibrated per-image results. Its checkpoints use a different format from the single-image example. For nested evaluation, see [five-fold evaluation](tunnel_cv.md).

```bash
python scripts/run_benchmarks.py train --benchmark tunnel_face --manifest-dir data/tunnel --variants hetero_cascade_vlm --output-root outputs/benchmarks --seed 42
```

## Public benchmarks

Obtain the datasets separately. Place them under `data/open_benchmarks/` with the names and capitalization below. See the linked manifests for exact relative paths.

| Dataset directory | Image and mask directories | Train / validation / test |
| --- | --- | ---: |
| [GeoCrack](../splits/geocrack_splits.csv) | `Original_Images` and `Edge_Masks` | 31 / 8 / 10 |
| [S2DS](../splits/s2ds_splits.csv) | `train`, `val` and `test` inside `S2DS` or `S2DS/extracted` | 563 / 87 / 93 |
| [DeepCrack](../splits/deepcrack_splits.csv) | `train_img`, `train_lab`, `test_img` and `test_lab` | 270 / 30 / 237 |

Check the files and generate local manifests without loading any models.

```bash
python scripts/run_benchmarks.py prepare --dataset all --no-priors
python scripts/verify_splits.py
```

The verifier compares sample IDs and image filenames with the supplied splits, checks mask presence and looks for byte-identical images across partitions within each dataset using SHA-256. It cannot detect related scenes, crops or re-encoded copies. The S2DS converter saves derived masks under `outputs/benchmarks/masks/s2ds`. The binary task treats white crack pixels as foreground.

To generate the priors needed for GeoCrack and S2DS, rerun preparation without `--no-priors`. DeepCrack uses the RGB cascade with no macro priors. To prepare a single dataset, replace `all` with `geocrack`, `s2ds` or `deepcrack`.

```bash
python scripts/run_benchmarks.py prepare --dataset all --sam2-checkpoint weights/sam2_hiera_large.pt
python scripts/run_benchmarks.py train --benchmark geocrack --variants hetero_cascade_vlm --seed 42
python scripts/run_benchmarks.py train --benchmark s2ds --variants hetero_cascade_vlm upernet_swin_base --seed 42
python scripts/run_benchmarks.py train --benchmark deepcrack --variants hetero_cascade_noprior --seed 42
```

To run all default public comparison models, omit `--variants` and supply `--sam2-checkpoint weights/sam2_hiera_large.pt` during training as well. The SAM2-FT baseline requires those weights on all three datasets. The default tunnel-face comparison suite covers the external baselines. Select the proposed cascade explicitly as shown above.

## Paired comparison

The command below uses per-image `miou` values from the two S2DS runs. It pairs records by ID, computes the mean difference in fractional units, estimates a paired bootstrap 95% interval and performs a two-sided sign-flip permutation test. Both procedures use 10,000 draws by default. Duplicate or mismatched IDs stop the comparison.

```bash
python scripts/run_benchmarks.py stats --json-a outputs/benchmarks/s2ds/hetero_cascade_vlm__s42/per_photo_test_cal.json --json-b outputs/benchmarks/s2ds/upernet_swin_base__s42/per_photo_test_cal.json
```
