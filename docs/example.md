# Stage III example

Run the following from the repository root with NumPy, SciPy, scikit-image, OpenCV and Pillow installed. The example draws synthetic traces and rock boundaries in memory. It needs no photographs, checkpoints or network access.

```bash
python scripts/demo_synthetic.py
python scripts/evaluate_geology.py --manifest outputs/demo/geology.csv --output-dir outputs/geology
```

The first command creates four masks, a relative-path CSV, `traces.json` and `traces.geojson` in `outputs/demo/`. It checks the exported measurements and four branches against known geometry. Pass `--output-dir` to change that location. The second command uses the same masks to exercise [paired evaluation](geology.md). All values in this example are synthetic.

## Scale calibration

To repeat the vectorization step on its own, run

```bash
python scripts/run_stage3_vectorize.py --mask outputs/demo/pred_mask.png --rock-mask outputs/demo/auto_rock.png --span-m 12 --span-px 240 --output-prefix outputs/demo/traces
```

Measure the pixel distance between the two endpoints of the known span on the input mask grid. Use the full image width only if its edges coincide with those endpoints. A uniform scale assumes an approximately planar face with negligible perspective variation. The results describe projected two-dimensional geometry. They cannot recover depth or true three-dimensional fracture lengths.

The uniform scale in metres per pixel is the measured span in metres divided by the corresponding pixel distance. Here the scale is 0.05 m/px. Three calibration options are supported.

- Pass both `--span-m` and `--span-px` for a known span.
- Pass `--scale-m-per-px 0.05` alone for a direct scale estimate.
- Omit all three options to report pixel-based measurements only.

## Interpreting the output

| Synthetic measurement | Pixel units | Physical units |
| --- | ---: | ---: |
| Image area | 40,960 px² | 102.4 m² |
| Total trace length | 340 px | 17.00 m |
| Bare-rock area | 24,576 px² | 61.44 m² |
| Trace length within bare rock | 291 px | 14.55 m |
| Whole-image trace intensity | 0.008301 px⁻¹ | 0.166016 m⁻¹ |
| Bare-rock trace intensity | 0.011841 px⁻¹ | 0.236816 m⁻¹ |

Each intensity is the trace length in the selected region divided by the area of that region. The graph counts an edge within bare rock only when both endpoints are inside the mask. Multiplying the whole-image intensity by the image-to-rock area ratio alone would include traces outside the rock. Lengths scale with the calibration factor, areas with its square, and intensities with its reciprocal.

The statistics use the original skeleton before branch filtering or simplification. The default minimum export length is 3 px. The Ramer–Douglas–Peucker tolerance is 2 px. These settings affect the exported features. The orientation histogram uses the principal axes of connected components, with arc-length weights in 10° bins. Individual feature orientations use the basis recorded in `orientation_basis`.

The GeoJSON-style output stores image pixel centres with x increasing rightward and y downward. It has no geographic reference. Calibrated lengths are feature properties. Keep the image coordinates separate from longitude and latitude when importing the output into GIS software. Orientation angles are axial and computed with positive y upward.

## Using other masks

Provide a binary fracture mask encoded as 0/1 or 0/255, or an 8-bit grayscale prediction. The default probability threshold is 0.5. Supply one binary rock mask with the same field of view, or use `--prior-npz` for a Stage I cache. The script resizes binary rock masks by nearest neighbour. For a cache, it interpolates the fifth channel of the `priors` array bilinearly and applies `--rock-threshold`, which defaults to 0.5.

Without a rock mask or prior, the program omits rock-specific statistics. An empty rock mask produces a null rock intensity. A zero whole-image intensity leaves the dilution correction factor undefined.
