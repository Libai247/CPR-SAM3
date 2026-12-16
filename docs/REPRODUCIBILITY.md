# Reproducing the revised manuscript

## Table 18, rebuilt banks

Follow [installation](../README.md#installation) and [data preparation](DATASETS.md).
Use the pinned SegEarth-OV3 commit `87e5cc18c8bc9c0b4713b975587281ac1c97c79a`,
the SAM3 checkpoint and the DINOv3 ViT-L/16 LVD checkpoint. Configure
`paths.json`. From the repository root, choose one command.

```bash
# Validate the 256 reference files without loading either model
python reproduce.py --check-only

# Rebuild and evaluate a single dataset
python reproduce.py --dataset vaihingen --output work_dirs/one

# Rebuild and evaluate all four datasets sequentially on CUDA
python reproduce.py --dataset all --output work_dirs/table18
```

Use `--data-dir` for the parent of the four dataset directories if it differs
from `data`. Each output dataset directory must be new. The script checks
the exact bytes and order of the 64 reference images against the
[manifests](../configs/references), passes the list to the bank builder,
checks the evaluation count and writes `metrics.json` and `comparison.json`.
A hash mismatch indicates different image bytes. Check preprocessing and file
encoding before comparing scores. Hashes cover the reference subset only.

| Dataset | Inputs | Primary rule | Table 1 | Archived bank | Rebuilt bank |
|---|---:|---|---:|---:|---:|
| Vaihingen | 398 | direct_vote | 62.93 | 62.92 | 62.92 |
| Potsdam | 2016 | presence_vote | 60.15 | 60.15 | 60.15 |
| LoveDA | 1669 | schema_route | 49.59 | 49.60 | 49.60 |
| OpenEarthMap | 384 | direct_raw | 47.23 | 47.25 | 47.20 |

Values are dataset mIoU in percent. The last column is the target of
`reproduce.py`. The archived banks are not distributed. The four rebuilt
results come from the recorded evaluations of commit `5d5d3e9` with the
CPU histogram adapter now included in [tools/eval.py](../tools/eval.py).
The adapter transfers predictions and masks to CPU for MMSegmentation
intersection and union counts. Model inference stays on GPU.
The runner orchestrates the same builder and evaluator. The comparison
reports the measured difference without enforcing a target score.

The recorded environment used Python 3.12.13, PyTorch 2.10.0+cu128,
TorchVision 0.25.0+cu128, MMCV 2.1.0, MMEngine 0.10.7, MMSegmentation 1.2.2,
NumPy 1.26.4 and Pillow 12.2.0. See [environment notes](ENVIRONMENT.md).
The original reference protocol is transductive. It uses RGB images from
the evaluation collection without masks. The new runner targets this
protocol. It does not run image-disjoint ablations.

## How a prediction is selected

The [profiles](../configs) fix the primary prediction before evaluation.
The release evaluates CPR-SAM3 on the four primary datasets. It does
not run baseline, ablation or cross-model transfer experiments.
The runner never selects a branch by its evaluation score.

1. **Section 3.2.** The candidate pool combines SAM3 outputs and the aligned
   prediction. A map casts one vote per pixel. The reference label receives
   no extra vote simply by being the reference.
2. **Section 3.3.** [Prototype construction](../cpr_sam3/prototypes.py)
   pools reliable features from the specified RGB images. DINOv3 supplies
   visual affinity. Local support measures neighborhood agreement.
3. **Section 3.4.** [Branch verification](../cpr_sam3/research/unified_cross_foundation_trajectory/segmentor.py)
   can undo a change or rescue a runner-up. The latter may lie outside the vote pool.
   The call with `eligible=cfv.eq(official)` refines only pixels still holding
   the native label.
4. **Equations 12 and 13.** [Candidate refinement](../cpr_sam3/research/trajectory_cross_foundation_selector/segmentor.py)
   ranks voted classes by affinity plus 0.025 times votes. At one vote the
   minimum adds no filter. A different class must improve affinity and have
   local support of at least 0.35. The update considers at most 8% per branch,
   ranked by affinity gain plus 0.01 times votes. This controls how many
   eligible pixels change. It is separate from the earlier rescue step.
5. **Equations 14 and 15.** [Reconciliation](../cpr_sam3/research/cross_expert_trajectory_consensus/segmentor.py)
   uses affinity plus 0.05 times local support on disagreements. A tie keeps
   the primary label. [The wrapper](../cpr_sam3/model.py) returns the
   configured `evidence_max` output.

In Table 6, the two verified maps give 54.65 and the two refined maps
give 54.97. The 0.32-point difference measures the whole refinement step.
The one-vote minimum alone excludes no voted label.
