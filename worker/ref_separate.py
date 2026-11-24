"""参考曲を楽器ごとに分ける（music-separator と同じやり方）

music-separator（~/Downloads/music-separator/backend/app/main.py）と同じ:
  - AI は Demucs の htdemucs_6s（歌・ドラム・ベース・ギター・ピアノ・その他）
  - 読み込みは pydub → wav → torchaudio、モノラルはステレオに、AI の求める周波数に変換
  - demucs.apply.apply_model を初期設定のまま使う
music-separator の Python（backend/venv）で動かす:
  ~/Downloads/music-separator/backend/venv/bin/python ref_separate.py 曲ファイル 出力フォルダ
出力: Vocals.wav / Drums.wav / Bass.wav / Guitar.wav / Piano.wav / Other.wav
"""
import io
import os
import sys

import torch
import torchaudio
from pydub import AudioSegment
from demucs.apply import apply_model
from demucs.pretrained import get_model

AUDIO_EXTENSIONS = {"mp3", "flac", "m4a", "ogg", "mp4"}   # music-separator と同じ（wav はそのまま読む）


def load_waveform(path):
    ext = path.rsplit(".", 1)[-1].lower()
    if ext in AUDIO_EXTENSIONS:
        buf = io.BytesIO()
        AudioSegment.from_file(path).export(buf, format="wav")
        buf.seek(0)
        return torchaudio.load(buf, backend="soundfile")
    return torchaudio.load(path, backend="soundfile")


def main(src, out):
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs_6s")
    model.to(device)
    wav, sr = load_waveform(src)
    if wav.shape[0] == 1:
        wav = torch.cat([wav, wav], dim=0)
    if sr != model.samplerate:
        wav = torchaudio.transforms.Resample(sr, model.samplerate)(wav)
        sr = model.samplerate
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device)[0]
    for i, name in enumerate(model.sources):
        torchaudio.save(os.path.join(out, f"{name.capitalize()}.wav"), sources[i].cpu(), sr)
        print("保存:", name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
