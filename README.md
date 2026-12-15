# GEN_GAN_StyleGAN2ADA

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36, 64 px (official NVlabs code, fetched at run time) |
| Verdict | **pass** - converged |
| Metric | FD = **33.3276** (reference: chance / trivial baseline = 584.4215) |
| Training loss, first 10 % → last 10 % | 2.83142 → 1.80846 |
| Compute | 0.002 GPU-h on one RTX 4090, seed 777 |

![training loss](results/curve.png)
![samples](results/samples.png)

## Notes

official NVlabs code, network-snapshot-000300.pkl, FD first/last snapshot [82.9, 33.3]

## Method and Workshop deviations

See the docstring at the top of `code/stylegan2ada.sh`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
bash code/stylegan2ada.sh
python - <<'EOF'
import json; print(json.load(open("runs/gen_stylegan2ada/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
