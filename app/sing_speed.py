"""できた歌の早口度合い（1 秒あたりに歌う音の数）を、区切り（Aメロ・Bメロ・サビ・Cメロ）ごとに測る（2026-12-25）

歌詞の時間合わせの結果（lyric_timing: 歌詞の 1 文字ずつの、実際の歌声での時刻）だけを使う。音は聞き直さないので一瞬で終わり、
Modal・Claude は使わない。時間合わせが済んでいれば、前に作った曲でも測れる。
測り方は、市販の 8 曲で確かめたもの（README.md「歌の早口度合い」）。
- 数え方: 「きょ」は 1 音、「ん」「っ」「ー」も 1 音。英語は音節（母音のかたまり）の数
- 空白で区切った所ごとに「進んだ音の数 ÷ かかった時間」を出し、区切りごとに合計どうしで割る。息つぎ・間奏は時間に入らない
境目（2026-12-25 ユーザー指定）: 3 未満 = ゆっくり、3 以上 6 未満 = 普通、6 以上 = 早口。画面に出す小数 1 桁の数で決める
"""
import os
import re
import sys

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker")
PARTS = (("pre-chorus", "Bメロ"), ("prechorus", "Bメロ"), ("verse", "Aメロ"), ("chorus", "サビ"), ("bridge", "Cメロ"))
ORDER = ("Aメロ", "Bメロ", "サビ", "Cメロ")
SLOW, FAST = 3.0, 6.0
REST = 3.0         # 1 つの句の中で、次の文字までこれより長く空く所は休みとみなして分ける（秒）
HELD_HEAD = 0.8    # 句の頭の音から次の音までがこれより長いときは、頭の音を外す（時刻が前にずれた頭を数えないため）
TOO_FAST = 13.0    # これより速く出た句は、時刻が 1 か所に固まっている（合わせられていない）ので使わない
# 時刻がおかしい所の見分け方: 1 音 0.065 秒より短い間が 3 割以上ある句は、時刻が合っていない。そういう句の音が 3 割以上ある区切りは、
# 数を出さない（2026-12-25: 掛け声の続く「ライメイ!ブルートレイン」の Cメロだけ 48%、8 曲のほかの区切りは 12% 以下）
CRAMMED, BAD = 0.065, 0.3
LATIN = re.compile(r"[A-Za-z]")
BREAK = re.compile(r"^[\s\u3000!！?？。、,，.．…]+$")


def label(v):
    v = round(v, 1)
    return "ゆっくり" if v < SLOW else "早口" if v >= FAST else "普通"


def part_of(tag):
    t = str(tag or "").lower().replace("_", "-").replace(" ", "-")
    return next((ja for en, ja in PARTS if en in t), None)


def syllables(word):
    """英語 1 語の音節の数。語の終わりの読まない e（fade・rise）と、読まない ed（rocked）は数えない"""
    w = re.sub(r"[^a-z]", "", word.lower())
    n = len(re.findall(r"[aeiouy]+", w))
    if n > 1 and (re.search(r"[^aeiouyl]e$", w) or re.search(r"[aeiouy]le$", w) or re.search(r"[^aeiouytd]ed$", w)):
        n -= 1
    return max(1, n)


def count(text):
    """歌詞 1 行の音の数（歌わせる前に数える。数え方は measure と同じ）"""
    if WORKER not in sys.path:
        sys.path.insert(0, WORKER)
    import align
    return sum(_walk(ph)[1] for ph in _phrases([{"text": t, "t": 0.0} for t in align.split_units(text)]))


def _starts(units):
    return [(i, float(t)) for i, t in _walk(units)[0] if t is not None]


def _walk(units):
    """([(何音目から始まるか, 時刻)], 音の数)。音を持たない文字（「ゃ」、言葉の途中で前の音に含まれる漢字など）は入れない"""
    import align
    import lyricmora
    # 歌声で選ばれた読み（rom）と、調整前の歌い始め（st）があれば使う。ない曲（2026-12-25 より前に時間を合わせた曲）は、
    # 辞書の読みと、歌詞を光らせるための時刻（t）で代わりに測る（1 割ほど速めに出ることがある）
    roms = [u["rom"] for u in units] if all("rom" in u for u in units) else align.romanize_line(units)
    at = lambda u: u.get("st", u.get("t"))
    out, n, k = [], 0, 0
    while k < len(units):
        if LATIN.match(units[k]["text"]):
            out.append((n, at(units[k])))
            n += syllables(units[k]["text"])
            k += 1
            continue
        # 英語でない所をまとめて、つないだ読みを 1 音ずつに分ける（漢字 1 文字ごとに分けると「明日」の「あ・す」がずれるため）
        rom, own = "", []
        while k < len(units) and not LATIN.match(units[k]["text"]):
            u, r = units[k]["text"], roms[k]
            if r == align.WILD:
                import yomi
                r = yomi.to_rom(yomi.char_reading(u) or "") or "a"
            nxt = next((x for x in roms[k + 1:] if x), "")
            if u in "っッ" and not r:   # 「っ」も 1 音。次の子音が重なっていれば、そちらで数える
                r = "" if len(nxt) > 1 and nxt[0] == nxt[1] else "Q"
            if rom.endswith("n") and r[:1] in tuple("aiueoy"):   # 「原因」を「げ・ニ・ン」にしない
                rom += "'"
                own.append(None)
            rom += r
            own += [k] * len(r)
            k += 1
        pos, seen = 0, set()
        for piece in re.split(r"(Q)", rom):
            if not piece:
                continue
            for m in (["Q"] if piece == "Q" else lyricmora.split_mora(piece)):
                while pos < len(rom) and rom[pos] == "'":
                    pos += 1
                o = own[pos] if pos < len(own) else None
                if o is not None and o not in seen and m != "Q":
                    seen.add(o)
                    out.append((n, at(units[o])))
                pos += len(m)
                n += 1
    return out, n


def _phrases(units):
    """行を、空白と「！」「？」などで句に分ける。英語どうしの間の空白では分けない"""
    out, cur = [], []
    for i, u in enumerate(units):
        if BREAK.match(u["text"]):
            a = units[i - 1]["text"] if i else ""
            b = units[i + 1]["text"] if i + 1 < len(units) else ""
            if u["text"].strip(" \u3000") or not (LATIN.match(a) and LATIN.match(b)):
                out.append(cur)
                cur = []
            continue
        cur.append(u)
    return [p for p in out + [cur] if p]


def measure(timing, each=False):
    """lyric_timing → {"parts": [{"name", "speed", "label"}...], "total": {...}}。測れなければ None。
    each: 同じ種類をまとめずに、1 番・2 番…を分けて測る（parts に "no"。1 始まり）"""
    if WORKER not in sys.path:
        sys.path.insert(0, WORKER)
    sums, bad, part, prev_end, seen = {}, {}, None, 0.0, {}
    for ln in timing or []:
        if ln.get("tag"):
            part = part_of(ln["tag"])
            if each:
                seen[part] = seen.get(part, 0) + 1
                part = (part, seen[part])
            continue
        for ph in _phrases(ln.get("units") or []):
            s = _starts(ph)
            if not s:
                continue
            end = s[-1][1]
            gaps = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(s, s[1:])]
            if len(gaps) >= 3:
                x = bad.setdefault(part, [0, 0])
                x[1] += len(gaps)
                if sum(g < CRAMMED for g in gaps) >= BAD * len(gaps):
                    x[0] += len(gaps)
            runs = [[s[0]]]
            for a, b in zip(s, s[1:]):
                if b[1] - a[1] > REST:
                    runs.append([])
                runs[-1].append(b)
            for r in runs:
                while len(r) > 2 and r[0][1] < prev_end + 0.05:   # 前の句に食い込んだ頭
                    r = r[1:]
                if len(r) > 3 and r[1][1] - r[0][1] > HELD_HEAD * (r[1][0] - r[0][0]):
                    r = r[1:]
                n, d = r[-1][0] - r[0][0], r[-1][1] - r[0][1]
                if n < 1 or d <= 0 or n / d > TOO_FAST:
                    continue
                x = sums.setdefault(part, [0, 0.0])
                x[0] += n
                x[1] += d
            prev_end = end
    ng = {k for k, (a, b) in bad.items() if a >= BAD * b}
    good = [v for k, v in sums.items() if k not in ng]
    if not good:
        return None

    def row(name, n, d):
        return {"name": name, "speed": round(n / d, 1), "label": label(n / d)}
    if each:
        return {"parts": [dict({"name": k[0], "speed": None, "label": "測れませんでした"} if k in ng else row(k[0], *sums[k]), no=k[1])
                          for k in sorted({*sums, *ng} - {None}, key=lambda k: (str(k[0]), k[1])) if k[0]]}
    # 測れなかった区切りは speed が None。全体の数にも入れない
    return {"parts": [{"name": k, "speed": None, "label": "測れませんでした"} if k in ng else row(k, *sums[k]) for k in ORDER if k in sums or k in ng],
            "total": row("全体", sum(v[0] for v in good), sum(v[1] for v in good))}


def text(timing):
    """会話の Claude に渡す 1 行の説明。測れなければ空"""
    try:
        r = measure(timing)
    except Exception:  # noqa: BLE001
        return ""
    return "、".join(f"{p['name']} {p['label']}" if p["speed"] is None else f"{p['name']} {p['speed']:.1f}（{p['label']}）" for p in r["parts"] + [r["total"]]) if r else ""
