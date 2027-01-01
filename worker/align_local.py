"""今ある曲の歌詞の時間だけを、アプリが動いているパソコンの中で合わせる（2027-01-01。Modal は使わない。計算は曲を作るときと同じ align.py）

使い方: python align_local.py 曲の音声 入力.json 出力.json
入力: {"lyrics", "abc", "readings"}  出力: {"lyric_timing", "lyric_match_rate", "lyric_timing_method"}
"""
import json
import sys

import align

if __name__ == "__main__":
    src, inp, out = sys.argv[1:4]
    job = json.load(open(inp))
    align.READINGS.update(job.get("readings") or {})
    r = align.align(src, job["lyrics"], job.get("abc"))
    json.dump({"lyric_timing": r["lines"], "lyric_match_rate": r["match_rate"], "lyric_timing_method": r.get("method", "score")},
              open(out, "w"), ensure_ascii=False)
