#!/bin/sh
# サーバー（Hugging Face）の組み立てのときに 1 回だけ動かす。server/make_space.py が作る Dockerfile から呼ぶ。Mac では使わない
# 曲分離AI とは部品の版が違うので、別の環境 .venv-server に入れる
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv-server
PIP=".venv-server/bin/pip install --no-cache-dir"
$PIP torch==2.15.0 torchaudio==2.11.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
$PIP "setuptools<81" wheel "Cython==3.3.1"
$PIP -r server/requirements.txt -c server/constraints.txt
# basic-pitch は Linux だと tensorflow（numpy 2 と一緒に入らない）を求めるので、本体だけを入れ、付属の ONNX のモデルを使う
# （2026-12-28 Mac で Mac 用のモデルと比べ、作った音 83 個の始まり・終わり・高さが全部同じ）
$PIP --no-deps basic-pitch==0.4.0
# モデルを先に取っておく（1 つでも取れなければ、ここで組み立てを止める）
mkdir -p "$MG_MODEL_DIR"
.venv-server/bin/python - <<'P'
import os
from audio_separator.separator import Separator
s = Separator(model_file_dir=os.environ["MG_MODEL_DIR"], output_dir="/tmp")
for m in ("MDX23C-DrumSep-aufr33-jarredou.ckpt", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"):
    s.load_model(model_filename=m)
from huggingface_hub import hf_hub_download
hf_hub_download("lj1995/VoiceConversionWebUI", "rmvpe.pt")
from beat_this.inference import Audio2Beats
Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
from basic_pitch import ICASSP_2022_MODEL_PATH
assert str(ICASSP_2022_MODEL_PATH).endswith(".onnx"), ICASSP_2022_MODEL_PATH
import essentia.standard, modal, sklearn, transformers  # noqa: F401  入っているかだけ確かめる
P
