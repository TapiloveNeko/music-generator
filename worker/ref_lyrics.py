"""参考曲の歌詞を歌声から聞き取る（2027-01-01 ユーザー「全部完璧に直して」。それまで、相談の AI には参考曲の歌詞を渡していなかった）

music-separator の Python（backend/venv。faster-whisper が入っている）で動かす:
  python ref_lyrics.py 分けた音のフォルダ 結果の json [曲の区切りの時刻の一覧]
結果: {"版", "文": [[始まり, 終わり, 文], …]}。行を区切りに分けるのは by_section
"""
import json
import os
import re
import sys

VERSION = 1
MODELS = ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "small")   # 正解の歌詞がある曲で比べて、違いが少ない方から（README）
PIECE = 12.0   # 一度に聞かせる長さ（秒）
LINE_MIN, LINE_MAX = 5, 26   # 1 行の音の数の下限・これを超えたら一番よい切れ目で分ける長さ
REST = .22     # 歌声がこれより長く途切れたら、行を分ける（秒）
FIT = .33      # 聞き取った文と歌声の合い方の下限。ゴールデンタイムラバーで、正しい文は 0.37 以上、声のない所で作った文は 0.29 以下
AGAIN = .36    # 合い方 × 言葉の多さがこれより低い範囲は、聞き直す
MADE_UP = re.compile(r"ご視聴|チャンネル登録|字幕|最後までご覧|お疲れ様でした")   # 声のない所で Whisper がよく作る文
SR = 16000


def spans(y):
    """歌声のある所 [(始まり, 終わり)]（秒）。大きさが曲の最大から 35dB 以内。0.5 秒より短いすき間はつなぐ"""
    import numpy as np
    h = 320
    db = 20 * np.log10(np.sqrt(np.convolve(y ** 2, np.ones(h) / h, "same")[::h] + 1e-12))
    on, out, i = db > db.max() - 35, [], 0
    while i < len(on):
        j = i
        while j < len(on) and on[j]:
            j += 1
        if j > i:
            a, b = max(0, i * h / SR - .2), min(len(y) / SR, j * h / SR + .2)
            if out and a - out[-1][1] < .5:
                out[-1][1] = b
            elif b - a > .6:
                out.append([a, b])
        i = max(j, i + 1)
    return out


def pieces(y, marks=(), size=None):
    """歌声のある所を、size 秒（なければ PIECE）以内の短い範囲に分ける。長い所は、一番静かな所で切る。marks: 曲の区切りの時刻。そこでは必ず分ける（前後 1 秒の、一番静かな所）。
    曲全体を一度に聞かせると、Whisper が途中を飛ばす（2027-01-01: ゴールデンタイムラバーの 2 番の A メロが丸ごと落ちた）"""
    import numpy as np
    size = size or PIECE
    h, out = 320, []
    e = np.convolve(y ** 2, np.ones(h * 5) / (h * 5), "same")[::h]

    def quiet(a, b):
        i, j = max(0, int(a * SR / h)), max(int(a * SR / h) + 1, int(b * SR / h))
        return (i + int(np.argmin(e[i:j]))) * h / SR if i < len(e) else a
    cuts, sp = [quiet(m - 1, m + 1) for m in marks if m > 1], []
    for a, b in spans(y):
        for c in cuts:
            if a + .5 < c < b - .5:
                sp.append([a, c])
                a = c
        sp.append([a, b])
    for a, b in sp:   # 近い所はまとめる（曲の区切りはまたがない）
        if out and b - out[-1][0] <= size and not any(out[-1][0] + .3 < c < a + .3 for c in cuts):
            out[-1][1] = b
            continue
        while b - a > size:
            c = quiet(a + size * .45, a + size)
            out.append([a, c])
            a = c
        out.append([a, b])
    return out


def words_of(text, kks):
    """[(元の文字, ローマ字, 直前に空白があったか)]"""
    out, sp = [], False
    for part in re.findall(r"\s+|[A-Za-z'’]+|[^A-Za-z'’\s]+", text):
        if not part.strip():
            sp = True
            continue
        for x in ([{"orig": part, "hepburn": part}] if re.match(r"[A-Za-z]", part) else kks.convert(part)):
            out.append((x["orig"], re.sub(r"[^a-z]", "", x["hepburn"].lower()), sp))
            sp = False
    return out


def place(y, a, b, text, mms):
    """範囲 a〜b で聞き取った文を、言葉ごとに歌声へ当てて行に分ける。([[始まり, 終わり, 文]], 歌声との合い方 0〜1)"""
    import numpy as np
    import torch
    model, tok, align, kks = mms
    ws = words_of(text, kks)
    roms = [r for _, r, _ in ws if r]
    if not roms:
        return [], 0.0
    with torch.inference_mode():
        em, _ = model(torch.from_numpy(y[int(a * SR):int(b * SR)])[None])
    em = em[0]
    if sum(map(len, roms)) + 2 > em.shape[0]:   # 歌える長さではない
        return [], 0.0
    sp = align(em, tok(roms))
    f = (b - a) / em.shape[0]
    fit = float(np.average([x.score for w in sp for x in w], weights=[len(x) for w in sp for x in w]))
    t, k = [], 0
    for o, r, gap in ws:   # 読みのない文字（記号）は前の言葉に付ける
        if r:
            t.append([a + sp[k][0].start * f, a + sp[k][-1].end * f, o, len(re.findall(r"[aiueo]|n(?![aiueo])", r)), gap])
            k += 1
        elif t:
            t[-1][2] += o
    h = 160
    e = 20 * np.log10(np.sqrt(np.convolve(y ** 2, np.ones(h * 3) / (h * 3), "same")[::h] + 1e-12))
    top = float(np.percentile(e[int(a * 100):int(b * 100) + 1], 90))

    def rest(i):
        """言葉 i の前の休みの長さ（秒）: 次の言葉との間で、歌声が一番大きい所より 25dB 以上小さい時間"""
        u, v = int(t[i - 1][0] * 100), int(t[i][0] * 100) + 5
        return float((e[u:v] < top - 25).sum()) / 100

    def split(i, j):
        n = lambda p, q: sum(x[3] for x in t[p:q])
        c = [(rest(k) + (.15 if t[k][4] else 0) + .1 * (t[k][0] - t[k - 1][1]), k) for k in range(i + 1, j) if n(i, k) >= LINE_MIN and n(k, j) >= LINE_MIN]
        if not c:
            return [(i, j)]
        g, k = max(c)
        return split(i, k) + split(k, j) if g >= REST or n(i, j) > LINE_MAX else [(i, j)]
    out = []
    for i, j in split(0, len(t)):
        l = ""
        for x in t[i:j]:
            l += (" " if l and (x[4] or re.search(r"[A-Za-z]$", l) and re.match(r"[A-Za-z]", x[2])) else "") + x[2]
        out.append([round(t[i][0], 2), round(t[j - 1][1], 2), l])
    return out, fit


def listen(y, marks=()):
    """[[始まり, 終わり, 文]]。1 つが歌詞の 1 行くらい
    （Whisper の単語ごとの時刻を求める設定は、範囲の残りを何度も聞き直して終わらないので使わない）"""
    from faster_whisper import WhisperModel
    w = None
    for m in MODELS:
        try:
            w = WhisperModel(m, device="cpu", compute_type="int8", cpu_threads=min(4, os.cpu_count() or 2))
            break
        except Exception as e:  # noqa: BLE001  モデルがない・メモリが足りない
            print("聞き取りのモデルを読めません:", m, repr(e)[:200], file=sys.stderr)
    if w is None:
        raise RuntimeError("歌詞の聞き取りのモデルを読み込めませんでした")
    def hear(a, b, beam=1):
        return " ".join(s.text.strip() for s in w.transcribe(y[int(a * SR):int(b * SR)], beam_size=beam, condition_on_previous_text=False, vad_filter=False,
                                                             temperature=0.0, without_timestamps=True, language="ja")[0]
                        if s.compression_ratio < 2.4)   # 同じ言葉のくり返しは使わない
    return settle(y, [(a, b, hear(a, b)) for a, b in pieces(y, marks)], hear)


def settle(y, got, hear=None):
    """聞き取った文 [(始まり, 終わり, 文)] を行に分け、歌声と合わない文（声のない所で Whisper が作った文）を捨てる。
    合わない範囲・言葉が少なすぎる範囲は、hear があれば、半分ずつに切る・候補を増やす の 2 通りで聞き直し、歌声に一番合うものを使う"""
    import pykakasi
    import torchaudio
    m = torchaudio.pipelines.MMS_FA
    mms = m.get_model(with_star=False).eval(), m.get_tokenizer(), m.get_aligner(), pykakasi.kakasi()

    def take(parts):
        """[(始まり, 終わり, 文)] → (点数, 行)。点数は、歌声との合い方 × 言葉の多さ（1 秒に 2 音で満点）"""
        ls, pts, sec = [], 0.0, 0.0
        for a, b, text in parts:
            l, fit = place(y, a, b, text, mms) if text.strip() and not MADE_UP.search(text) else ([], 0.0)
            if fit >= FIT:
                n = sum(x[1] for x in map(_size, [text]))
                ls, pts = ls + l, pts + (b - a) * fit * min(1, n / (b - a) / 2)
            sec += b - a
        return pts / max(.1, sec), ls
    _size = lambda t: (t, sum(len(re.findall(r"[aiueo]|n(?![aiueo])", r)) for _, r, _ in words_of(t, mms[3])))
    out = []
    for a, b, text in got:
        best = take([(a, b, text)])
        if hear and best[0] < AGAIN and b - a > 1.5:
            halves = pieces(y[int(a * SR):int(b * SR)], (), (b - a) * .6) if b - a > 4 else []
            tries = [[(a, b, hear(a, b, 5))]] + ([[(a + p, a + q, hear(a + p, a + q)) for p, q in halves]] if len(halves) > 1 else [])
            best = max([best] + [take(t) for t in tries], key=lambda x: x[0])
        out += best[1]
        if os.environ.get("REF_LYRICS_LOG"):
            print(round(a, 1), round(b, 1), round(best[0], 2), [len(l[2]) for l in best[1]], text[:6], file=sys.stderr)
    return out


def by_section(texts, secs):
    """聞き取った文を、曲の区切り [(始まり, 終わり, 名前)] に分ける。区切りをまたぐ文は、長く重なる方へ"""
    out = [{"名前": n or "区切り", "始まり（秒）": a, "終わり（秒）": b, "行": []} for a, b, n in secs]
    for a, b, t in texts:
        if out:
            s = max(out, key=lambda s: min(b, s["終わり（秒）"]) - max(a, s["始まり（秒）"]))
            s["行"].append({"始まり（秒）": a, "文": t})
    return out


def main(stems, dst, marks=()):
    import librosa
    import numpy as np
    y, _ = librosa.load(os.path.join(stems, "Vocals.wav"), sr=SR, mono=True)
    json.dump({"版": VERSION, "文": listen(np.asarray(y, np.float32), marks)}, open(dst, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else ())
