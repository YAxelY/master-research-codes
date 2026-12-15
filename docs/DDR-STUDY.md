# DDR study (2026-12-15)

Asked after the focus batch: understand the gap between the patch models and
the full image on DDR before deciding the next steps.

| Question | What runs | Output |
|---|---|---|
| Spread over initialisations | group `seeds64`: `ddr_ips64`, `ddr_ms64_32`, `ddr_h64_32`, `ddr_base896`, seeds 42, 43, 44 (896 = 14 x 64: no padded patch) | `aggregate-ips-suite-v3.py`: `configs.csv` gives mean and SD over seeds |
| Patch size and number of patches, separately | group `seen`: IPS with patches of 32, 64, 128 px and M so that about 5, 10, 20, 41 % of the image is seen, plus M = 10 at each size (13 configs, seed 42) | analysis `plot-seen`: `seen.csv`, `seen.png` (kappa against the share seen; against the patch size at equal share) |
| Can a CNN find the lesions in a patch? | analysis `lesion-patches` (64 px) or `lesion-patches-sizes` (32, 64, 128): ResNet-18 on the patches of the DDR lesion-segmentation images | `summary.md`: AUROC and AP per lesion type on the 149 validation images (and the 225 test images) |
| Where does the gap come from? | analysis `confusion`, on any results folder | `confusion_<split>.png/.md/.csv`, `per_grade_<split>.csv` (recall and precision per grade, SD over seeds) |

Launch (one account per line; a push never replaces a queued or running
notebook unless `--force`):

    python kaggle/launch.py --env-file accounts/A.env --runs seeds64 --seeds 42,43,44 --hub <user>/<repo>
    python kaggle/launch.py --env-file accounts/B.env --runs seen --seeds 42 --hub <user>/<repo>
    python kaggle/launch.py --env-file accounts/C.env --analysis lesion-patches --gpu --hub <user>/<repo>
    python kaggle/launch.py --env-file accounts/D.env --analysis confusion --hub <user>/<repo>

Locally, on a results folder (Hub mirror or a results branch):

    python analysis/confusion.py <results>/ips-suite-v3 --out confusion-out
    python aggregate-ips-suite-v3.py <results> && python analysis/plot_seen.py <results>/_aggregate --out seen-out

Several accounts can share one group: `--accounts accounts/` splits the runs,
and run claims on the Hub keep two sessions from training the same run.
