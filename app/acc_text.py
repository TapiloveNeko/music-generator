"""「!」に出す外れ音の場所の文を、歌詞の言葉どおりに書く（2027-01-02 ユーザー「「限界」の中に「すぴいどげん」って単語はないだろ」）

判定（worker/keyjudge.py。曲分離AI と同じファイル）は、外れた音に当たった文字の読みと、その中の漢字の言葉 1 つだけを文にする。そのため、
  - 続けて歌った同じ音が、途中で切れた 2 つの音に数えられると、同じ所が 2 つの文になる（図の赤いバーは 1 本）
  - 2 つ以上の言葉にまたがると、「限界」の「すぴいどげん」のように、その言葉にない読みが付く
ここでは判定の結果（どの音が外れたか）は変えず、画面に出す直前に、同じ所を 1 つにまとめ、文を書き直す。保存した曲も書き換えない。
"""
import re

GAP = .1   # 同じ外れ音の間がこれ以下なら、続けて歌った 1 つの所（残っている曲では、別の所どうしは 1.7 秒以上空いている）


def _line(timing, pl):
    """外れ音の行の、かな 1 音ずつの並び [(文字の番号, 読み, 時刻)] と、文字・言葉の区切り"""
    import align
    import lyricmora
    best = None
    for l in timing or []:
        us = l.get("units") or []
        ts = [u.get("st", u.get("t")) for u in us if u.get("t") is not None and u["text"].strip()]
        if ts and "".join(u["text"] for u in us) == pl.get("line"):
            d = abs(min(ts) - pl.get("line_time", pl["start"]))
            if best is None or d < best[0]:
                best = d, us
    if not best:
        return None
    us = best[1]
    roms = [u["rom"] for u in us] if all("rom" in u for u in us) else align.romanize_line(us)
    word, pos, line = {}, 0, pl["line"]   # 文字の位置 → 何番目の言葉か
    for k, (w, _r) in enumerate(align._readings(line)):
        at = line.find(w, pos)
        if at >= 0:
            word.update({c: k for c in range(at, at + len(w))})
            pos = at + len(w)
    out, p, words = [], 0, []
    for i, (u, r) in enumerate(zip(us, roms)):
        words.append(word.get(p, -1 - i))
        p += len(u["text"])
        t = u.get("st", u.get("t"))
        out += [(i, lyricmora.KANA.get(m, m), t) for m in (lyricmora.split_mora(r) if r and r != align.WILD else [])]
    return us, words, out


def _hit(ms, pl):
    """外れ音に当たった読み（pl["kana"]）が、行の何音目から何音目か"""
    want, got = pl.get("kana") or "", []
    for a in range(len(ms)):
        s = ""
        for b in range(a, len(ms)):
            s += ms[b][1]
            if s == want:
                got.append((abs((ms[a][2] if ms[a][2] is not None else pl["start"]) - pl["start"]), a, b))
            if len(s) >= len(want):
                break
    return min(got)[1:] if got else None


def _reading(ms):
    """読み。1 つの言葉の途中で子音と母音が分かれていれば（「仕掛」の sh と i）、つないでから、かなにする"""
    import lyricmora
    back = {v: k for k, v in lyricmora.KANA.items()}
    return "".join(lyricmora.KANA.get(m, m) for m in lyricmora.split_mora("".join(back.get(k, k) for k in ms)))


def describe(places, timing):
    """1 つにまとめた外れ音の所の文。作れなければ None（元の文のまま出す）"""
    got = _line(timing, places[0]) if places[0].get("line") else None
    if not got or any(p.get("line") != places[0]["line"] for p in places):
        return None
    us, words, ms = got
    hits = [_hit(ms, p) for p in places]
    if None in hits:
        return None
    a, b = min(h[0] for h in hits), max(h[1] for h in hits)
    kanji = lambda t: re.search(r"[一-鿿々]", t)
    first, last = ms[a][0], ms[b][0]
    inner, partial, i = "", False, first
    while i <= last:
        w = words[i]
        js = [j for j in range(len(us)) if words[j] == w]
        mine = [k for k in range(a, b + 1) if ms[k][0] in js]
        whole = len(mine) == sum(m[0] in js for m in ms)
        if whole or not any(kanji(us[j]["text"]) for j in js if first <= j <= last):
            lo, hi = (js[0], js[-1]) if whole and mine else (i, min(last, js[-1]))
            inner += "".join(us[j]["text"] for j in range(max(i, lo), hi + 1))
        elif words[first] == words[last]:   # 1 つの漢字の言葉の途中だけ: 「道標」の「るべ」
            inner, partial = _reading([ms[k][1] for k in mine]), True
        else:   # ほかの言葉にまたがる: 当たった字をそのまま書く（「スピード 限」）。1 字の途中だけなら読みを添える（「い信（し）」）
            for j in js:
                n = [k for k in mine if ms[k][0] == j]
                if n:
                    inner += us[j]["text"] + ("" if len(n) == sum(m[0] == j for m in ms) or not kanji(us[j]["text"]) else "（" + _reading([ms[k][1] for k in n]) + "）")
        i = js[-1] + 1
    inner = inner.strip()
    at = min(j for j in range(len(us)) if words[j] == words[first])
    to = max(j for j in range(len(us)) if words[j] == words[last])
    around = "".join(u["text"] for u in us[at:to + 1]).strip()
    s = int(places[0]["start"])
    return f"{s // 60}:{s % 60:02d}の「{places[0]['line']}」" + (f"の「{around}」" if partial else "") + f"の「{inner}」"


def places(accidentals, timing):
    """画面に出す形の外れ音の一覧（渡されたものは変えない）"""
    out = []
    for a in accidentals or []:
        groups = []
        for p in sorted(a.get("places") or [], key=lambda p: p["start"]):
            q = groups[-1][-1] if groups else None
            if q and p["start"] - (q["start"] + q["dur"]) <= GAP and (p.get("view") or {}).get("midi") == (q.get("view") or {}).get("midi"):
                groups[-1].append(p)
            else:
                groups.append([p])
        new = []
        for g in groups:
            one = dict(g[0])
            if len(g) > 1:
                one["dur"] = round(g[-1]["start"] + g[-1]["dur"] - g[0]["start"], 2)
                if all(p.get("phrase") for p in g):
                    one["phrase"] = [g[0]["phrase"][0], g[-1]["phrase"][1]]
                if all(p.get("view") for p in g):
                    v = dict(g[0]["view"])
                    for k in ("bars", "red", "curve"):
                        if isinstance(v.get(k), list):
                            v[k] = sorted({str(x): x for p in g for x in p["view"].get(k) or []}.values(), key=lambda x: x[0] if isinstance(x, list) else 0)
                    one["view"] = v
            try:
                one["text"] = describe(g, timing) or one.get("text")
            except Exception as e:  # noqa: BLE001  文を書き直せなくても、元の文は出す
                print("外れ音の文を書き直せませんでした:", repr(e), flush=True)
            new.append(one)
        out.append(dict(a, places=new))
    return out
