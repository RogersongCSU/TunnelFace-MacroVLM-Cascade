# MVL-CasNet

**Vision-Language Priors for Fracture Segmentation and 2D Geological Mapping of Drill-and-Blast Tunnel Faces**

Renjie Song, Yimin Wu, Helin Fu, Zhicheng Zhang, Guangzheng Zhuang and Changming Wan  
Corresponding author — Yimin Wu, Central South University

MVL-CasNet maps fractures in photographs of newly exposed tunnel faces. Frozen CLIPSeg and SAM 2 identify large regions across the full image. A global Swin-Base branch and a local ConvNeXt-V2 branch use these spatial priors to segment fractures. A sparse graph converts the fracture skeleton into polylines. The bare-rock region also defines the area used to calculate trace intensity.

## Try the mapping workflow

Run these commands from the repository root in a fresh Python environment. The synthetic example needs no field photographs, trained weights or GPU.

```bash
python -m pip install numpy scipy scikit-image opencv-python Pillow
python scripts/demo_synthetic.py
python scripts/evaluate_geology.py --manifest outputs/demo/geology.csv --output-dir outputs/geology
```

Inspect `outputs/demo/traces.geojson` for the four synthetic branches, `outputs/demo/traces.json` for their measurements and `outputs/geology/summary.json` for the paired evaluation. Coordinates refer to image pixels. The example uses a known span to convert projected lengths to metres. See the [worked example](docs/example.md) for assumptions and units.

## Choose a workflow

| Task | Instructions |
| --- | --- |
| Generate priors, fit both branches and run an independent evaluation | [Training and public benchmarks](docs/training.md) |
| Segment a new photograph with trained checkpoints | [Single-image inference](docs/inference.md) |
| Partition a user-supplied collection and evaluate held-out folds | [Nested five-fold evaluation](docs/tunnel_cv.md) |
| Export fracture traces and calibrate the image scale | [Vectorization and scale](docs/example.md) |
| Separate fracture extraction error from bare-rock boundary effects | [Paired geological evaluation](docs/geology.md) |

### Model dependencies

The offline checks used Python 3.11, PyTorch 2.4.1 and torchvision 0.19.1. Install an appropriate PyTorch and torchvision pair for your hardware, followed by the dependencies below. Use a fresh environment for the full model if you installed the minimal example separately.

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test_release.py
python -m unittest discover -s tests -v
```

For SAM 2 refinement and the SAM2-FT baseline, install [Meta SAM 2](https://github.com/facebookresearch/sam2) and obtain the original Hiera-L checkpoint `sam2_hiera_large.pt`. The default CLIPSeg model is [CIDAS/clipseg-rd64-refined](https://huggingface.co/CIDAS/clipseg-rd64-refined). Model training may download pretrained backbones on first use. The offline tests use small synthetic inputs and untrained models. They do not score the manuscript datasets.

## Results reported in the manuscript

| Evaluation | Macro mIoU | Protocol |
| --- | ---: | --- |
| Independent tunnel-face test | 59.43 ± 0.25% | Mean and standard deviation over three seeds |
| Tunnel-face five-fold evaluation | 58.75% | Pooled out-of-fold predictions, micro mIoU 61.04% |
| [GeoCrack](splits/geocrack_splits.csv) | 60.94% | Whole-image rock priors |
| [S2DS](splits/s2ds_splits.csv) | 86.16% | Whole-image concrete priors |
| [DeepCrack](splits/deepcrack_splits.csv) | 86.63% | Close-range images, spatial priors disabled |

On the independent tunnel-face test, the median dominant orientation error was 10°. The median absolute relative errors were 39.58% for total trace length and 47.47% for bare-rock trace intensity. **Holding predicted traces fixed** and changing only the bare-rock boundary from manual to automatic gave a median absolute relative difference of 3.40%. This comparison isolates the effect of boundary selection.

End-to-end mapping took 1.57–3.50 seconds per image in a single pass and 3.77–8.41 seconds with eight-way test-time augmentation on one RTX 4080 SUPER. Timings depend on image size, hardware and inference settings.

## Data and code availability

This release includes source code, relative-path split manifests for GeoCrack, S2DS and DeepCrack, and a synthetic example. Obtain public images, annotations and third-party weights from their original providers under the applicable terms. The repository contains no trained project checkpoints.

Project confidentiality agreements restrict distribution of the original tunnel-face photographs and annotations. De-identified fracture trace statistics and selected evaluation samples may be requested from the corresponding author for academic research, subject to the applicable restrictions. Independent reproduction of the reported tunnel-face scores requires access to those inputs and the original partitions.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. The code is distributed under the [MIT License](LICENSE). The license covers the code in this repository. Third-party data, models and libraries retain their own terms.
