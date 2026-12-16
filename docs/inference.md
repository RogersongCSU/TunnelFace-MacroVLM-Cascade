# Single-image fracture mapping

Run these commands from the repository root after installing the [dependencies](../requirements.txt). Supply your own image, a matching Stage I cache and trained checkpoints. The release includes no field photographs or trained weights.

## Inputs

For a new image, generate the five-channel prior using your CLIPSeg and SAM 2 assets. Skip this step if you already have the matching cache. The example assumes that SAM 2 is installed and a CUDA device is available.

```bash
python scripts/run_stage1_priors.py --input data/face.jpg --output-dir outputs/priors --domain tunnel_face --engine tunnel_exact --clipseg-source weights/clipseg --sam2-checkpoint weights/sam2_hiera_large.pt
```

Use the same raster for both stages. A crop, rotation or flip requires a new prior even if the dimensions stay the same.

The two `train/best.pt` files must come from the [Stage II trainer](../src/stage2_hetero_cascade/train_stage2_cascade.py). Use `swin_base_film_whole` for the global branch and `convnext_film_hetero_cascade` with the default ConvNeXt-V2 Tiny backbone for the local branch. Use the global model that conditions the local model. The loader checks `variant`, `backbone` and `model_state` and restores the CLAHE and ASPP flags. Other checkpoint formats, including bare state dictionaries, need conversion.

## Stage II

```bash
python scripts/run_stage2_inference.py --image data/face.jpg --prior-npz outputs/priors/face.npz --global-ckpt outputs/global/train/best.pt --local-ckpt outputs/local/train/best.pt --output-prefix outputs/face --threshold 0.50 --global-weight 0.35
```

This single-scale command runs offline once the inputs are available. It uses the trainer’s whole-image prediction, 8-bit global probability cache and overlapping local tiles. It loads the branches sequentially. Use `--device cpu` to run on CPU. CUDA runs use bfloat16 autocasting.

- Match `--whole-size` to global training. The default is 1024. Local inference uses 512-pixel inputs, `--canon-max-long 1536`, `--stride 256` and `--tile-batch-size 2`.
- Select `--tta none`, `--tta flip4` or `--tta d4` for both branches. The default is `none`. Match the settings used during validation.
- The final probability is `w * global + (1 - w) * local`, where `w` is `--global-weight`. At zero weight the local model still receives the global map. Select both the weight and threshold on validation data. The example uses the CLI defaults.

All outputs have the original image dimensions. The mask uses the floating-point probability before preview quantization.

| Output | Contents |
| --- | --- |
| `outputs/face_mask.png` | Fracture pixels at or above the threshold are 255. Other pixels are 0. |
| `outputs/face_probability.npy` | Height × width array of float32 probabilities in [0, 1]. |
| `outputs/face_probability.png` | Grayscale preview rounded to 8 bits. |

## Stage III

```bash
python scripts/run_stage3_vectorize.py --mask outputs/face_mask.png --prior-npz outputs/priors/face.npz --output-prefix outputs/traces
```

This exports JSON and GeoJSON in image coordinates. For measurements in physical units, provide `--scale-m-per-px` or both `--span-m` and `--span-px`. See [scale calibration](example.md#scale-calibration) for how to measure the span.
