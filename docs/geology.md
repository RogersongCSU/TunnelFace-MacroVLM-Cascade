# Paired evaluation of fracture traces and bare-rock boundaries

This evaluation separates changes in mapped trace intensity due to the fracture traces from changes due to the rock boundary. It operates on aligned binary masks at the original image resolution. The input contains no photograph or calibration target.

## Running the synthetic example

Run these commands from the repository root.

```bash
python scripts/demo_synthetic.py
python scripts/evaluate_geology.py --manifest outputs/demo/geology.csv --output-dir outputs/geology
python tests/test_geology.py
```

The synthetic example demonstrates the calculation. Reproducing the numerical results in the paper requires the corresponding project masks and predictions, which are not distributed.

## Evaluating your own predictions

Create a UTF-8 CSV with one row per image and prediction seed. File paths are relative to the CSV directory unless absolute. Example filenames below refer to user-supplied data.

```csv
sample_id,seed,pred_mask,gt_mask,auto_rock,manual_rock
example,1,run1/pred.png,ref/fractures.png,auto/rock.png,ref/rock.png
example,2,run2/pred.png,ref/fractures.png,auto/rock.png,ref/rock.png
```

- Use single-channel 0/1 or 0/255 masks, with positive values for fractures or exposed rock. Check image registration beforehand. The evaluator performs no resizing.
- Prepare the final fracture mask with the threshold and fusion weight selected on the appropriate validation split. For the automatic rock mask, restore the fifth prior channel to the original resolution using bilinear interpolation and threshold at 0.50. Apply the same exclusions as the manual annotation protocol to the reference rock mask.
- Omit the seed column for one prediction per image. For repeated runs, provide the same set of seeds for each sample and use consistent reference paths. Duplicate image–seed pairs are rejected.

## Four intensity measurements

Each fracture mask is skeletonized once on the full image. An edge contributes to the length inside a rock mask only when both endpoints are inside it. Orthogonal edges contribute one pixel, and diagonals contribute the square root of two pixels unless the corner already has an orthogonal connection. Intensity equals the sum of the included edge lengths divided by the area of the corresponding mask, in inverse pixels.

| Output | Trace mask | Rock mask |
| --- | --- | --- |
| A | Manual | Manual |
| B | Manual | Automatic |
| C | Predicted | Manual |
| D | Predicted | Automatic |

For each pair, the percentage is `100 × abs(value − reference) / reference`.

| Output field | Value | Reference | Interpretation |
| --- | --- | --- | --- |
| `boundary_only_pct` | B | A | Boundary change with manual traces fixed |
| `traces_only_pct` | C | A | Trace change within the manual boundary |
| `joint_pct` | D | A | Combined trace and boundary error relative to manual measurements |
| `fixed_prediction_pct` | D | C | Boundary change with predicted traces fixed |
| `fixed_auto_rock_pct` | D | B | Trace change within the automatic boundary |

The joint error compares the entire prediction with the manual reference. The fixed-prediction comparison uses exactly the same predicted skeleton twice. Only the clipping region and its area change. The separate errors need not sum to the joint error.

## Trace lengths and orientations

The evaluator measures total length and positive-length components on the full skeleton before clipping. It reports component count, maximum length, mean length, and absolute relative errors against the manual fracture mask. Isolated pixels have zero arc length.

Each connected component contributes its arc length to a 10° bin according to its principal axis, with the positive x-axis pointing right and the positive y-axis pointing up. Isotropic components have no unique axis. The dominant direction is the center of the highest-weight bin. Ties use the lowest bin index and are recorded per run. For peak directions α and β, `axial_error_deg` is the smaller of |α − β| and 180° − |α − β|. The separate `orientation_distribution_error` is the dimensionless squared Hellinger distance between normalized orientation histograms, using the missed-trace convention of `geology_fidelity`.

## Outputs and aggregation

- `per_run.csv` contains the four intensities, full-image geometry and errors for each image and seed.
- `per_image.csv` averages the per-run errors within each image. The angular error is calculated before averaging. The same rule applies to absolute relative errors.
- `summary.json` reports unweighted means, medians, quartiles and valid image counts. It includes fractions within 10°, 20° and 30°, and Pearson and Spearman correlations for D versus A and D versus C using paired per-image intensities.

Undefined values appear as blank CSV cells or JSON null. An empty rock mask has undefined intensity. A zero reference makes a percentage error undefined. A missing peak makes the angular difference undefined. Means and quantiles omit undefined entries and report the counts used. Correlations require at least two paired observations and variation in both quantities.
