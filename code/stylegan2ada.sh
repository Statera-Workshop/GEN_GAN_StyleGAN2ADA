#!/usr/bin/env bash
# StyleGAN2-ADA (Karras et al. 2020), official NVlabs PyTorch code, Crop36 64 px grayscale, 300 kimg, then sg_eval.py.
set -eu
cd "$(dirname "$0")/.."
E=ext/stylegan2-ada-pytorch
[ -d $E ] || git clone -q https://github.com/NVlabs/stylegan2-ada-pytorch.git $E
python p1/sg_patch.py $E
pip install -q click requests tqdm pyspng ninja psutil imageio-ffmpeg 2>&1 | tail -1 || true
[ -f data/crop36_sg.zip ] || { python p1/export_png.py && python $E/dataset_tool.py --source data/crop36_png --dest data/crop36_sg.zip; }
python $E/train.py --outdir runs/gen_stylegan2ada/train --data data/crop36_sg.zip --gpus 1 --cfg auto \
  --kimg ${SG_KIMG:-300} --snap 25 --aug ada --metrics none --seed 777
python p1/sg_eval.py
