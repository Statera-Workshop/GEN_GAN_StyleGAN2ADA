"""sg_eval.py - score the StyleGAN2-ADA snapshots (first and last) with the same FD as gen.py; writes result.json."""
import glob
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, Run, device, feats, frechet, load_crops, load_fdnet, save_grid, seed_all  # noqa: E402

sys.path.insert(0, str(ROOT / "ext" / "stylegan2-ada-pytorch"))
import legacy  # noqa: E402

seed_all()
dev = device()
run = Run("gen_stylegan2ada", "GEN", "S-train", 30)
pk = sorted(glob.glob(str(ROOT / "runs/gen_stylegan2ada/train/*/network-snapshot-*.pkl")))
if not pk:
    run.finish("blocked", "no snapshot written (see logs/gen_stylegan2ada.out)")
    sys.exit(0)
data, _ = load_crops(dev)
fd = load_fdnet(dev)
n = 2000
real = feats(fd, data["test"][0][:n])
chance = frechet(feats(fd, torch.rand(n, 1, 64, 64, device=dev) * 2 - 1), real)
stats = [json.loads(l) for l in open(glob.glob(str(ROOT / "runs/gen_stylegan2ada/train/*/stats.jsonl"))[-1])]
for s in stats:
    run.log(int(s["Progress/kimg"]["mean"]), loss=s["Loss/G/loss"]["mean"], loss_d=s["Loss/D/loss"]["mean"],
            ada_p=s.get("Progress/augment", {}).get("mean"))
fds = []
for p in (pk[0], pk[-1]):
    with open(p, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(dev).eval()
    with torch.no_grad():
        g = torch.cat([G(torch.randn(500, G.z_dim, device=dev), None, noise_mode="const").clamp(-1, 1)
                       for _ in range(n // 500)])
    fds.append(frechet(feats(fd, g), real))
save_grid(g, run.dir / "samples.png")
ok = fds[-1] < 0.5 * chance and (len(pk) == 1 or fds[-1] < fds[0])
run.finish("pass" if ok else "fail", "converged" if ok else "FD not improved / not below half of noise FD", "FD",
           fds[-1], chance, f"official NVlabs code, {Path(pk[-1]).name}, FD first/last snapshot "
           f"{[round(v, 1) for v in fds]}")
