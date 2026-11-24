"""参考曲を分析する一連の流れ（Mac で動かす）

  1. 楽器ごとに分ける: ref_separate.py（music-separator と同じやり方。music-separator の Python で動かす）
  2. ドラムを打楽器ごとに分ける: audio-separator の MDX23C-DrumSep（music-separator にはない機能）
  3. 中身を測る: ref_analyze.py
結果（analysis.json と summary.txt）は、曲の中身から作った番号のフォルダに保存し、同じ曲は 2 回目から使い回す。
分けた音（数百 MB）は、測り終わったら消す。

使い方: python ref_pipeline.py 曲ファイル 保存先のフォルダ [BPM]
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEPARATOR_PY = os.path.expanduser("~/Downloads/music-separator/backend/venv/bin/python")
DRUMSEP = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
MODEL_DIR = os.path.expanduser("~/.cache/audio-separator-models")


def file_id(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def split_drums(drums_wav, out):
    from audio_separator.separator import Separator
    os.makedirs(out, exist_ok=True)
    s = Separator(output_dir=out, model_file_dir=MODEL_DIR, log_level=40)
    s.load_model(model_filename=DRUMSEP)
    for f in s.separate(drums_wav):
        name = f.split("_(", 1)[1].split(")", 1)[0]   # Drums_(kick)_MDX... → kick
        os.replace(os.path.join(out, f), os.path.join(out, f"{name}.wav"))


def run(song, cache_root, bpm=None, log=print):
    """(analysis, summary)。キャッシュがあればそれを返す"""
    import ref_analyze
    d = os.path.join(cache_root, file_id(song))
    a_path, s_path = os.path.join(d, "analysis.json"), os.path.join(d, "summary.txt")
    if os.path.exists(a_path) and os.path.exists(s_path):
        log("前に分析した結果を使います")
        return json.load(open(a_path)), open(s_path).read()
    os.makedirs(d, exist_ok=True)
    stems, drums = os.path.join(d, "stems"), os.path.join(d, "drums")
    try:
        log("楽器ごとに分けています")
        subprocess.run([SEPARATOR_PY, os.path.join(HERE, "ref_separate.py"), song, stems], check=True,
                       capture_output=True, text=True)
        log("ドラムを打楽器ごとに分けています")
        split_drums(os.path.join(stems, "Drums.wav"), drums)
        log("中身を測っています")
        r = ref_analyze.analyze(song, stems, drums, bpm)
        s = ref_analyze.summarize(r)
        json.dump(r, open(a_path, "w"), ensure_ascii=False, indent=1)
        open(s_path, "w").write(s)
        return r, s
    finally:
        shutil.rmtree(stems, ignore_errors=True)
        shutil.rmtree(drums, ignore_errors=True)


if __name__ == "__main__":
    # アプリのサーバーからは別の処理として動かす（同じ処理の中で重い計算をすると、画面からの問い合わせに答えられなくなるため）。
    # 進み具合は「LOG 」で始まる行で知らせ、結果は保存先のフォルダ（曲ごとの番号）に書く
    sys.path.insert(0, HERE)
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None,
        log=lambda m: print("LOG " + m, flush=True))
