"""参考曲の歌の高さの内訳を測る（キーの判定と同じ道具で、歌を音符にして長さで数える。2027-01-01）

ref_separate.py と同じく、music-separator の Python（backend/venv）で動かす:
  python ref_pitch.py 分けた音のフォルダ 結果の json
結果: {"版", "区切り": {"verse": {"hist": {高さ: 割合}, "lines": [2 小節ごとの真ん中の高さ]}, …}, "全体": {…}}
区切りは、キーの判定と同じ推定（sections.py）の、それぞれ最初に出てくる所
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = 1
PART_EN = {"Aメロ": "verse", "Bメロ": "pre-chorus", "サビ": "chorus", "Cメロ": "bridge"}


MIN_SUNG = 5.0   # 歌がこれより短い区切りは使わない（秒）。間奏のギターの漏れを、Cメロの歌と読むことがあった


def part(notes, a, b, two_bars, least=MIN_SUNG):
    """a〜b 秒の歌の内訳。歌がほとんどなければ None"""
    import pitch_range as pr
    h = pr.hist_of(notes, a, b)
    T = sum(h.values())
    if T < least:
        return None
    lines, t = [], a
    while t < b - two_bars / 2:
        w = pr.hist_of(notes, t, min(b, t + two_bars))
        if sum(w.values()) >= pr.LINE_SEC:
            lines.append(pr.mid_of(w))
        t += two_bars / 2   # 1 小節ずつずらす
    return {"hist": {str(p): round(v / T, 4) for p, v in sorted(h.items())}, "lines": lines}


def profile(M, res):
    """M・res: キーの判定の測定と結果"""
    import numpy as np
    import keyjudge
    import pitch_range as pr
    root = int((res.get("longest") or res)["scale_root"])
    pcs = {(root + k) % 12 for k in pr.SCALE[0]}
    notes = [(float(s), float(d), pr.snap(int(p), pcs)) for s, d, p in keyjudge.ear_notes(M, root)]   # 音の変わり目で拾った、キーにない間の高さは隣の音に数える
    beats = M.get("bt_beats")
    two_bars = 8 * float(np.median(np.diff(beats))) if beats is not None and len(beats) > 8 else 4.0
    out, secs = {}, [[float(s[0]), float(s[1]), s[2]] for s in res.get("sections") or []]
    for s in secs:
        en = PART_EN.get(s[2])
        if en and en not in out:
            p = part(notes, float(s[0]), float(s[1]), two_bars)
            if p:
                out[en] = p
    whole = part(notes, 0, float(M["dur"]) + 1, two_bars, 1.0)   # 曲の一部だけの短い参考曲もある
    return {"版": VERSION, "区切り": out, "全体": whole, "区切りの時刻": secs}


def main(stems, dst):
    import soundfile as sf
    import key_analysis
    key_analysis.start_lyrics = lambda v16: None   # 歌詞の聞き取りは、ここでは使わない
    src = {}
    for n in ("Vocals", "Bass", "Drums", "Other", "Guitar", "Piano"):
        y, sr = sf.read(os.path.join(stems, n + ".wav"), dtype="float32", always_2d=True)
        src[n.lower()] = y.T
    # 曲の区切りは、曲分離AI と同じく All-In-One の結果も使って決める（ないと、ゴールデンタイムラバーの B メロの始まりが 0:54.8 ではなく 0:51 になった）
    sep = os.environ.get("MG_SEPARATOR_APP") or os.path.expanduser("~/Downloads/music-separator/backend/app")
    key_analysis.__file__ = os.path.join(sep, "key_analysis.py")   # a1_run.py の場所
    key_analysis.A1_PY = os.path.join(sep, "..", "a1venv", "bin", "python")
    M, res = key_analysis.judge_key(src, sr, a1_job=key_analysis.start_allin1(src, sr))
    json.dump(profile(M, res), open(dst, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
