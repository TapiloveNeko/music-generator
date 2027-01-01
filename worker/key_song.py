"""できている曲のキー・転調・外れ音を、曲分離アプリと同じ判定で測る（Mac で動かす。Modal・Claude は使わない）

「!」のデータを持たない前の曲（2026-12-11 より前に作った曲など）を、画面の「今の判定で測り直す」から測るため（2026-12-25）。
曲分離アプリの判定（~/Downloads/music-separator/backend/app/key_analysis.py）をそのまま呼び、分離のやり方・乱数も
曲分離アプリの main.py と同じにする（同じ曲なら、曲分離アプリに入れたときと同じ結果になる）。
曲分離アプリの Python で動かす:
  ~/Downloads/music-separator/backend/venv/bin/python key_song.py 曲ファイル 結果.json
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEP_APP = os.environ.get("MG_SEPARATOR_APP") or os.path.expanduser("~/Downloads/music-separator/backend/app")


def main(src, out):
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from ref_separate import load_waveform
    # keyjudge などは曲分離アプリの方を使う（このフォルダの同じ名前のファイルを先に読まない）
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
    sys.path.insert(0, SEP_APP)
    import key_analysis
    model = get_model("htdemucs_6s")
    model.eval()
    wav, sr = load_waveform(src)
    if wav.shape[0] == 1:
        wav = torch.cat([wav, wav], dim=0)
    if sr != model.samplerate:
        wav = torchaudio.transforms.Resample(sr, model.samplerate)(wav)
        sr = model.samplerate
    m = wav.abs().max()
    if m > 1.0:
        wav = wav / m
    random.seed(0)
    torch.manual_seed(0)
    with torch.no_grad():
        got = apply_model(model, wav[None], device="cpu")[0]
    sources = {name: got[i] for i, name in enumerate(model.sources)}
    del model
    vocal_job = key_analysis.start_vocal_pitch(sources["vocals"].numpy(), sr)
    a1_job = key_analysis.start_allin1(sources, sr)
    M, res = key_analysis.judge_key(sources, sr, pitch_job=vocal_job, a1_job=a1_job)
    d = key_analysis.detail(res)
    if d.get("vocal_failed"):
        raise RuntimeError("歌声の高さを読み取れませんでした")
    if d.get("accidentals"):
        key_analysis.add_ranges(d, M)
    json.dump({"key_label": res["label"], "key_result": d}, open(out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
