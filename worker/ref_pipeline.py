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
SEPARATOR_PY = os.environ.get("MG_SEPARATOR_PY") or os.path.expanduser("~/Downloads/music-separator/backend/venv/bin/python")   # サーバーでは環境変数で場所を渡す
DRUMSEP = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
MODEL_DIR = os.environ.get("MG_MODEL_DIR") or os.path.expanduser("~/.cache/audio-separator-models")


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


BPM_KEY = "拍から数えた速さ"


def same_bpm(song, r):
    """参考曲の BPM の数字を、できた曲の判定・曲分離AI と同じ測り方（check_song.analyze）にそろえる（2026-12-31 ユーザー「統一して」）。
    小節・拍の位置は、これまでどおりドラムから取ったものを使う。その速さは BPM_KEY に残し、BPM と食い違う曲は文章に書いて伝える（ref_analyze.summarize）"""
    import check_song
    return dict(r, **{BPM_KEY: r["テンポ"], "テンポ": check_song.analyze(song)[3]})


PITCH = "歌の高さ"


def separate(song, stems, log):
    log("楽器ごとに分けています")
    subprocess.run([SEPARATOR_PY, os.path.join(HERE, "ref_separate.py"), song, stems], check=True, capture_output=True, text=True)


def pitch(stems, log):
    """歌の高さの内訳（ref_pitch.py。キーの判定と同じ読み方）"""
    log("歌の高さを測っています")
    dst = os.path.join(stems, "pitch.json")
    p = subprocess.run([SEPARATOR_PY, os.path.join(HERE, "ref_pitch.py"), stems, dst], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError("歌の高さを測れませんでした:\n" + p.stderr[-600:])
    return json.load(open(dst))


def pitch_old(r):
    import ref_pitch
    return (r.get(PITCH) or {}).get("版") != ref_pitch.VERSION


LYRICS = "歌詞"


def lyrics(stems, r, log):
    """歌詞の聞き取り（ref_lyrics.py）。歌の高さ（pitch）で推定した区切りに分ける。聞き取れなくても、ほかの分析は使えるので止めない"""
    import ref_lyrics
    log("歌詞を聞き取っています")
    dst = os.path.join(stems, "lyrics.json")
    secs = r[PITCH].get("区切りの時刻") or []
    p = subprocess.run([SEPARATOR_PY, os.path.join(HERE, "ref_lyrics.py"), stems, dst, json.dumps([x[0] for x in secs])], capture_output=True, text=True)
    if p.returncode:
        log("歌詞を聞き取れませんでした: " + p.stderr.strip()[-200:])
        return None
    j = json.load(open(dst))
    return {"版": j["版"], "文": j["文"], "区切り": ref_lyrics.by_section(j["文"], secs or [[0, 1e9, ""]])}


def lyrics_old(r):
    import ref_lyrics
    return (r.get(LYRICS) or {}).get("版") != ref_lyrics.VERSION


def run(song, cache_root, bpm=None, log=print):
    """(analysis, summary)。キャッシュがあればそれを返す"""
    import ref_analyze
    d = os.path.join(cache_root, file_id(song))
    a_path, s_path = os.path.join(d, "analysis.json"), os.path.join(d, "summary.txt")
    if os.path.exists(a_path) and os.path.exists(s_path):
        log("前に分析した結果を使います")
        r, s = json.load(open(a_path)), open(s_path).read()
        if BPM_KEY not in r:   # 2026-12-31 より前の分析は、BPM の数字だけ測り直す
            r, s = same_bpm(song, r), None
            s = ref_analyze.summarize(r)
            json.dump(r, open(a_path, "w"), ensure_ascii=False, indent=1)
            open(s_path, "w").write(s)
        if pitch_old(r) or lyrics_old(r):   # 2027-01-01 より前の分析には、歌の高さの内訳と歌詞がない。そこだけ測り足す
            stems = os.path.join(d, "stems")
            try:
                separate(song, stems, log)
                if pitch_old(r):
                    r[PITCH] = pitch(stems, log)
                r[LYRICS] = lyrics(stems, r, log)
            finally:
                shutil.rmtree(stems, ignore_errors=True)
            json.dump(r, open(a_path, "w"), ensure_ascii=False, indent=1)
        s = ref_analyze.summarize(r)   # 文章は毎回、今の書き方で作る
        open(s_path, "w").write(s)
        return r, s
    os.makedirs(d, exist_ok=True)
    stems, drums = os.path.join(d, "stems"), os.path.join(d, "drums")
    try:
        separate(song, stems, log)
        log("ドラムを打楽器ごとに分けています")
        split_drums(os.path.join(stems, "Drums.wav"), drums)
        log("中身を測っています")
        r = same_bpm(song, ref_analyze.analyze(song, stems, drums, bpm))
        r[PITCH] = pitch(stems, log)
        r[LYRICS] = lyrics(stems, r, log)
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
