"""早口・ゆったりの指定を YuE2 に守らせる（2026-12-25 ユーザーの了承「進めて」）

歌う速さは「歌詞の音の数 ÷ 区切りの長さ」でほぼ決まる（試験の 34 曲 272 区切りで調べた。README「早口・ゆったりを守らせる」）。
YuE2 は歌詞の量に関係なく小節の数を決めるので、言葉で頼むだけでは速さが決まらない。そこで、作らせる前に 2 つを決める:
  1. 歌詞の量: 1 行の音の数を、BPM に合わせて決める（AI が歌詞を書くときだけ）
  2. 楽譜の枠: その区切りの「1 秒あたりの歌詞の音の数・音符の数」の範囲。YuE2 が書いた楽譜のうち、枠に合うものの続きだけを書かせる（section_keys.write）
音符・コード・音は書き換えない（採るか捨てるかだけ）。

plan は {区切りの名前: "fast" | "slow"}（例 {"verse": "fast"}。{"verse:1": "fast"} は 1 番目の A メロだけ。引くのは必ず sk.pick）
"""
import collections
import functools
import math
import re

import pitch_range
import section_keys as sk

SUNG = ("verse", "pre-chorus", "chorus", "bridge")
FAST_LYRIC, FAST_NOTE = 6.0, 5.4      # 早口: 1 秒あたりの歌詞の音の数・楽譜の音符の数が、これ以上
SLOW_LYRIC, SLOW_NOTE = 1.7, 1.9      # ゆったり: これ以下
# 早口で、歌詞の音の数に対して要る音符の数の割合。足りないと、余った歌詞が次の区切りへはみ出して遅くなる。
# 残っている曲（楽譜で 1 秒 3.5 音以上の 55 区切り）で 1 秒より長くはみ出したのは、0.8 未満が 34 のうち 24、0.8 以上は 21 のうち 1（2027-01-01）
NOTE_SHARE, SHARE_STEP = .85, .08
NOTE_FULL = .8                        # 音符の数は、全部を 16 分音符で埋めたときのこの割合までしか求めない（息つぎの分）
again = 0                             # 歌の速さで落ちた回数（yue2_job が回ごとに入れる）。同じ条件でやり直さず、回ごとに枠をきつくする
LINE_OVER, LINE_MAX = 1.1, 1.2        # 早口の歌詞 1 行の音の数の上限（目安の何倍まで。全部の行の平均・一番長い行）
JA = {"fast": "早口", "slow": "ゆったり"}
# YuE2 が書く区切りの小節の数（残っている楽譜 390 曲で数えた。2026-12-31）。これより短く（長く）書いた曲は 1 つもない
MIN_BARS = {"verse": 8, "pre-chorus": 4, "chorus": 8, "bridge": 5}
MAX_BARS = {"verse": 21, "pre-chorus": 14, "chorus": 33, "bridge": 18}


def bar_sec(bpm):
    return 240.0 / float(bpm)


def line_target(name, kind, bpm):
    """歌詞 1 行の音の数の目安"""
    if kind == "fast":      # 2 小節で 1 行、1 秒に 7 音
        return round(2 * bar_sec(bpm) * 7.0)
    return max(5, round((2.67 if name == "chorus" else 4) * bar_sec(bpm) * 1.4))   # 1 秒に 1.4 音


def line_count(text):
    import sing_speed
    return sing_speed.count(text)


def blocks(lyrics):
    """歌詞の区切りを順に [(名前, [行ごとの音の数])]"""
    out = []
    for l in (lyrics or "").split("\n"):
        l = l.strip()
        m = re.fullmatch(r"\[([^\]]+)\]", l)
        if m:
            out.append((sk.norm(m.group(1)), []))
        elif l and out:
            out[-1][1].append(line_count(l))
    return out


def asked(lyrics, plan):
    """歌詞の区切りのうち、早口・ゆったりの指定があるものを順に [(区切り, 何番目か, 速さ, 行ごとの音の数, 日本語の名前)]"""
    seen, out = collections.Counter(), []
    for name, ns in blocks(lyrics):
        seen[name] += 1
        kind = sk.pick(plan, name, seen[name])
        if kind and ns:
            out.append((name, seen[name], kind, ns, label(plan, name, seen[name])))
    return out


def label(plan, name, nth):
    """画面に出す区切りの名前。番号で選んだ指定がある種類は「1番のAメロ」"""
    return (f"{nth}番の" if any(pitch_range.split(k)[0] == name and pitch_range.split(k)[1] for k in plan or {}) else "") + sk.NAME_JA.get(name, name)


def set_pace(plan, ops):
    """修正の操作 pace（part・no・tempo_feel）を、早口・ゆったりの計画に当てる。相談の確かめ（app）と曲作り（yue2_job）の両方がこれを使う"""
    plan = dict(plan or {})
    for o in sorted((o for o in ops if o.get("type") == "pace"), key=lambda o: int(o.get("no") or 0) > 0):   # 番号なし（全部の回）を先に当てる
        part, kind, no = o.get("part"), o.get("tempo_feel"), int(o.get("no") or 0)
        for n in [part] if part in SUNG else ["verse"] if kind == "fast" and part != "all" else list(SUNG):
            if not no:
                for k in [k for k in plan if pitch_range.split(k)[0] == n]:
                    plan.pop(k)
            plan.pop(pitch_range.part_key(n, no), None)
            if kind in ("fast", "slow") or no and n in plan:   # 「2番のAメロだけ普通に」は、none のまま残す
                plan[pitch_range.part_key(n, no)] = kind if kind in ("fast", "slow") else "none"
    return plan


def lines_needed(name):
    """早口にする区切りの行の数（2 小節で 1 行）"""
    return (MIN_BARS[name] + 1) // 2


def total_target(name, bpm):
    """早口にする区切り全体の、歌詞の音の数の目安"""
    return lines_needed(name) * line_target(name, "fast", bpm)


def lyric_problems(lyrics, plan, bpm):
    """歌詞の量が目安から外れている区切り（日本語の文）。空なら合格。
    早口は区切り全体の音の数で見る（1 行が目安どおりでも、行の数が少ないと速さに届かない。2026-12-31）"""
    bad, seen = [], set()
    for name, _nth, kind, ns, ja in asked(lyrics, plan):
        t, total, avg = line_target(name, kind, bpm), sum(ns), sum(ns) / len(ns)
        now = f"今は全部で {total} 音: {'・'.join(map(str, ns))}"
        if (ja, tuple(ns)) in seen:
            continue
        seen.add((ja, tuple(ns)))
        if kind == "fast":
            want = total_target(name, bpm)
            if total < .92 * want:
                bad.append(f"{ja}は全部で {want} 音くらいにする（{t} 音の行を {lines_needed(name)} 行に分ける。{now}）。あと {want - total} 音、言葉と行を増やす")
            elif avg > LINE_OVER * t or max(ns) > LINE_MAX * t:   # 1 行に詰めすぎ（2027-01-01: 27 音の約束なのに 32 音で書いた歌詞が、前の境目 1.2 倍・1.5 倍を通っていた）
                over = total > LINE_OVER * want and len(ns) <= lines_needed(name)
                bad.append(f"{ja}は 1 行 {t} 音くらいにする（{now}）。" + (f"全部で {want} 音くらいになるように、言葉を {total - want} 音減らす" if over else f"長い行を分けるか、言葉を減らす（全部で {want} 音より少なくはしない）"))
        elif not .6 * t <= avg <= 1.1 * t:
            bad.append(f"{ja}は 1 行 {t} 音くらいにする（{now}）。{'もっと言葉を詰める' if avg < .6 * t else '言葉を減らす'}")
    return bad


def impossible(lyrics, plan, bpm):
    """何回作り直しても、頼まれた速さにならない区切り（日本語の文）。空なら始めてよい。
    YuE2 が書く一番短い（ゆったりは一番長い）小節の数でも、楽譜の枠（check）の歌詞の量に届かないもの。
    2026-12-31: A メロが 33 音の歌詞で早口の作り直しを始め、96 通り × 3 回が 2 度とも全部外れた（8 小節でも 93 音要る）"""
    short = {}   # {(区切り, 速さ, 限度): [音の数]}
    for name, _nth, kind, ns, ja in asked(lyrics, plan) if bpm else []:
        total = sum(ns)
        lim = math.ceil(FAST_LYRIC * MIN_BARS[name] * bar_sec(bpm)) if kind == "fast" else math.floor(SLOW_LYRIC * MAX_BARS[name] * bar_sec(bpm))
        if total < lim if kind == "fast" else total > lim:
            short.setdefault((ja, kind, lim), []).append(total)
    return [f"{n}を{JA[k]}にするには、1 回分の歌詞を {lim} 音{'以上' if k == 'fast' else '以下'}にする必要があります（今は {'・'.join(str(x) for x in dict.fromkeys(ts))} 音）"
            for (n, k, lim), ts in short.items()]


def ask_text(plan, bpm):
    """歌詞を書く Claude に渡す文"""
    if not plan:
        return ""
    return ("\n\n歌詞の 1 行の音の数（ひらがなで数える。「きょ」は 1 音、「ん」「っ」「ー」も 1 音。英語は音節の数。どの行も、この数の前後 2 音に収める。歌う速さがこれで決まるので、必ず守る）:\n"
            + "\n".join(f"- {pitch_range.part_ja(p)}: 音の数の決まりなし" if k == "none" else f"- {pitch_range.part_ja(p)}（{JA[k]}）: 1 行 {line_target(n, k, bpm)} 音" + (f"を {lines_needed(n)} 行以上（全部で {total_target(n, bpm)} 音くらい）" if k == "fast" else "")
                        for p, k in plan.items() for n in [pitch_range.split(p)[0]])
            + ("\n「1番の」「2番の」は、歌詞の中で、同じ種類の区切りの何番目かを指す。番号のついた区切りだけを、その音の数にする" if sk.numbered(plan) else ""))


def moras_of(lyrics, name, nth):
    """歌詞の、その名前の nth 番目（0 始まり）の区切りの音の数。楽譜の方が多ければ最後のもの"""
    got = [sum(ns) for n, ns in blocks(lyrics) if n == name]
    return got[min(nth, len(got) - 1)] if got else 0


def note_need(kind, moras, sec, bpm):
    """1 秒あたりの音符の数の、下限（早口）か上限（ゆったり）"""
    if kind != "fast":
        return SLOW_NOTE * (1 - .1 * again)
    want = (NOTE_SHARE + SHARE_STEP * again) * (moras or 0) / sec if sec else 0
    return max(FAST_NOTE, min(want, 16 * min(.95, NOTE_FULL + .07 * again) / bar_sec(bpm)) if bpm else want)


def check(kind, moras, notes, sec, bpm=None):
    """楽譜の 1 つの区切りが枠に合うか。(合格か, 中身)"""
    if sec <= 0 or not moras:
        return True, None
    l, n = moras / sec, notes / sec
    info = {"歌詞の音": round(l, 1), "音符": round(n, 1), "要る音符": round(note_need(kind, moras, sec, bpm), 1)}   # 1 秒あたり
    ok = (l >= FAST_LYRIC and n >= note_need(kind, moras, sec, bpm) - 1e-6) if kind == "fast" else (l <= SLOW_LYRIC and n <= note_need(kind, moras, sec, bpm) + 1e-6)
    return ok, info


def bar_limits(name, nth, lyrics, plan, bpm):
    """早口・ゆったりにできる小節の数の (下限, 上限)。決まりがなければ (0, None)"""
    kind, moras = sk.pick(plan, name, nth + 1), moras_of(lyrics, name, nth)
    if not kind or not moras or not bpm:
        return 0, None
    if kind == "fast":
        return 0, max(MIN_BARS[name], math.floor(moras / FAST_LYRIC / bar_sec(bpm) + 1e-6))
    return min(MAX_BARS[name], math.ceil(moras / SLOW_LYRIC / bar_sec(bpm) - 1e-6)), None


NOTE_RE = re.compile(r"\"[^\"]*\"?|(-)|[_^=]*([A-Ga-gz])[,']*(\d*)")
NOTE_SLACK = 4   # 小節ごとの音符の数のでこぼこ（息つぎなど）を、いくつまで許すか


@functools.lru_cache(maxsize=200000)
def _seg_notes(seg, tied):
    """小節 1 つの (長さ, 新しく始まる音の数, 終わりがつなぐ記号か)"""
    u = n = 0
    for m in NOTE_RE.finditer(seg):
        if m.group(1):
            tied = True
        elif m.group(2):
            u += int(m.group(3) or 1)
            n += m.group(2) != "z" and not tied   # つないで（-）のばしている音は数えない
            tied = False
    return u, n, tied


def notes_ok(line, done, had, kind, bpm, last, need=None):
    """歌の行 line（書いている途中）が、早口・ゆったりに要る音符の数を守れる見込みか。done・had: 前の行までの小節の数と音符の数。
    小節ごとに決まった数を置かせるのではなく、頭からの合計で見る。last: ここで区切りが終わる小節の番号（分からなければ None）"""
    per = (need or (FAST_NOTE if kind == "fast" else SLOW_NOTE)) * bar_sec(bpm)   # need: 1 秒あたりに要る音符の数（note_need）
    n, tied = had, False
    for i, seg in enumerate(line.split("|")):
        bar = done + i + 1
        u, k, tied = _seg_notes(seg, tied)
        n += k
        closed = i < line.count("|")
        if not closed and not seg and not (tied and (last is None or bar <= last)):
            break
        if not seg.startswith("Z") and (u > 32 or closed and u != 32):   # 小節の長さ（32 分音符 32 個）ちょうどで閉じる
            return False
        if kind == "fast":
            # 残りを一番細かい音（16 分音符）で埋めたときの数。つなぐ記号（-）のあとは、のばす音（新しい音に数えない）が先に要る。
            # それを見込まないと、- を書かせたあとで、のばす音を書けずに行き止まりになる（2027-01-01）
            most = n + (0 if closed else max(0, 32 - u - tied) // 2)
            if most < math.ceil(per * bar - 1e-6) - (0 if bar == last else NOTE_SLACK):
                return False
            # 今の小節では足りていても、残りの小節を全部 16 分音符で埋めて、最後の小節で要る数に届かないなら、ここで外す。
            # 見ないと、最後の小節に入ってから書けるものがなくなる（2027-01-01。3 回目の条件で 240 通り全部が止まった）
            over = tied and u >= 32   # 小節をまたいでのばす音。次の小節の頭を使うので、新しい音が 1 つ減る
            for to in {bar + 1, last} if last else {bar + 1}:
                if to > bar and (last is None or to <= last) and most + 16 * (to - bar) - over < math.ceil(per * to - 1e-6) - (0 if to == last else NOTE_SLACK):
                    return False
        elif n > per * bar + NOTE_SLACK:
            return False
    return True


def count_notes(line):
    n, tied = 0, False
    for m in NOTE_RE.finditer(line):
        if m.group(1):
            tied = True
        elif m.group(2):
            n += m.group(2) != "z" and not tied
            tied = False
    return n


_LEN = "(?:12|16|24|32|48|1|2|3|4|6|8)"
_ITEM = re.compile(r"\"[A-G][^\"|\n]{0,12}\"|\[K:[^\]\n]{1,6}\]|(?:_{1,2}|\^{1,2}|=)?[A-Ga-g](?:,{1,3}|'{1,3})?(?P<n>" + _LEN + r")?-?|z(?P<z>" + _LEN + r")?")
_PART = re.compile(r"\"(?:[A-G][^\"|\n]{0,12})?|\[(?:K(?::[^\]\n]{0,6})?)?|_{1,2}|\^{1,2}|=|(?:(?:_{1,2}|\^{1,2}|=)?[A-Ga-g](?:,{1,3}|'{1,3})?|z)[1234]")


@functools.lru_cache(maxsize=None)
def chord_ok(name, part=False):
    """abc_tools が読めるコード名か。part: 書きかけ（読める名前の頭）でもよい"""
    import abc_tools
    if abc_tools.CHORD.fullmatch(name):
        return True
    if not part:
        return False
    roots = [a + b for a in "ABCDEFG" for b in ("", "#", "b")]
    return any(x.startswith(name) for r in roots for q in abc_tools.QUALITIES for x in ([r + q] if "/" not in name else [f"{r}{q}/{b}" for b in roots])) or name == ""


@functools.lru_cache(maxsize=200000)
def _seg_units(seg, closed):
    """小節 1 つ（seg。書きかけでもよい）の長さ（32 分音符の数）。読めない形なら None"""
    pos, u, head = 0, 0, False   # head: 直前がコード名（続けて 2 つは書かせない）
    if "   " in seg or '"  ' in seg:   # YuE2 の楽譜の空白は、音符のあとに 2 つ、コード名のあとに 1 つまで。それより続けて許すと、続きに困ったときに空白へ逃げて止まる（2027-01-01）
        return None
    while pos < len(seg):
        if seg[pos] == " ":
            pos += 1
            continue
        if seg[pos] in '"[' and (head or seg[pos] == "["):   # 行の中でキーを変える書き方は使わない
            return None
        if seg[pos] == '"' and u >= 32:   # 一杯になった小節に、コード名だけを書き足させない（続きに困ったときの逃げ道になり、その先が書けない。2027-01-01）
            return None
        m = _ITEM.match(seg, pos)
        k = _PART.match(seg, pos) if not closed else None
        if k and k.end() == len(seg) and (not m or m.end() <= k.end()):   # 最後の、書きかけの所
            if seg[pos] == '"' and not chord_ok(seg[pos + 1:], True):
                return None
            return u + int(seg[-1] if seg[-1].isdigit() else 0)
        if not m or m.end() == pos or seg[pos] == '"' and not chord_ok(m.group(0)[1:-1]):
            return None
        if seg[pos] != '"':
            u += int(m.group("n") or m.group("z") or 1)
        head = seg[pos] == '"'
        pos = m.end()
    return u


def line_ok(line, bars=None, ended=False):
    """楽譜の 1 行（書いている途中でもよい）が、読める形のまま書けているか（4/4 拍子・L:1/32）。ended: 行を書き終えたか。
    bars: 小節の数の決まり（伴奏の行は、上の歌の行と同じ数）。決まりで続きが狭まったときに、「----」のような意味のない記号へ逃げるのを防ぐ（2027-01-01）"""
    segs, n = line.split("|"), 0
    for i, seg in enumerate(segs):
        closed = i < len(segs) - 1
        if not seg:
            if closed:
                return False
            break
        if seg[0] == "Z":   # 小節まるごとの休み
            if not re.fullmatch(r"Z[1-4]?", seg):
                return False
            n += int(seg[1:] or 1)
            if bars is not None and n > bars:
                return False
            continue
        n += 1
        if bars is not None and n > bars or n > 4:
            return False
        u = _seg_units(seg, closed)
        if u is None or u > 32 or closed and u != 32:
            return False
    return not ended or line.endswith("|") and 1 <= n <= 4 and (bars is None or n == bars)


def bars_of(line):
    return sum(int(x[1:] or 1) if x[0] == "Z" else 1 for x in line.split("|") if x)


HEAD_LINE = re.compile(r"V: (?:Vocal|Ins)|M: ?\d+/\d+")
HEAD_PART = re.compile(r"V(?::(?: (?:V(?:o(?:c(?:al?)?)?)?|I(?:ns?)?)?)?)?|M(?:: ?(?:\d+(?:/\d*)?)?)?")


def readable(part):
    """書いている途中の区切り（part は「% verse」から後ろ）の、終わりの 2 行が読める形か（前の行は、書いたときに確かめてある）"""
    ls = part.split("\n")
    for i in range(max(1, len(ls) - 2), len(ls)):
        l, ended = ls[i], i < len(ls) - 1
        if l[:1] in ("V", "M") and not (HEAD_LINE if ended else HEAD_PART).fullmatch(l):   # 見出しの行も、形が崩れたものは書かせない（2027-01-01）
            return False
        if i < 2 or not l and not ended or re.match(r"[VK%M]", l):
            continue
        ins = [x for x in ls[:i] if x.startswith("V: ")][-1:] == ["V: Ins"]
        if not l:
            return False
        above = next((bars_of(x) for x in reversed(ls[1:i]) if x and not re.match(r"[VK%M]", x)), None) if ins else None
        if not line_ok(l, above, ended):
            return False
    return True


def fits(part, lo, hi, nxt, kind=None, bpm=None, need=None):
    """書いている途中の区切り（part は「% verse」から後ろ）が、小節の数の下限 lo・上限 hi を守っているか。
    4 小節のまとまりの切れ目で、上限まで残りが 4 小節なければ次の区切り（nxt のどれか）へ進ませ、下限に足りなければ続けさせる。
    YuE2 は A メロを 8 か 16 小節で書き、どちらになるかはイントロでほぼ決まる。書かせてから捨てると、何百通りでも全滅した（2027-01-01）"""
    lines = part.split("\n")
    voice, bars, edge, notes = None, 0, False, 0
    end = hi if hi is not None and hi % 4 == 0 else hi // 4 * 4 if hi is not None and hi >= 4 else None   # 4 小節のまとまりで書くので、終わりはふつうここ
    for l in lines[1:-1]:
        if l.startswith("%"):
            return bars >= lo and (hi is None or bars <= hi)
        if l.startswith("V: "):
            voice, edge = l[3:].strip(), False
        elif not re.match(r"[A-Za-z]:", l):
            if voice == "Vocal":
                if kind and not notes_ok(l, bars, notes, kind, bpm, end, need):
                    return False
                bars += l.count("|")
                notes += count_notes(l)
            edge = voice == "Ins"
    cur = lines[-1] if len(lines) > 1 else ""
    if hi is not None and bars > hi:
        return False
    if not cur:
        return True
    if edge:
        if cur[0] == "%":
            return bars >= lo and (hi is None or not nxt or any(f"% {n}".startswith(cur) for n in nxt))
        return hi is None or hi - bars >= 4
    if voice == "Vocal" and kind and not re.match(r"[A-Za-z]:", cur) and not notes_ok(cur, bars, notes, kind, bpm, end, need):
        return False
    if voice == "Vocal" and hi is not None and not re.match(r"[A-Za-z]:", cur):
        n = bars + cur.count("|")
        return n < hi or (n == hi and cur.endswith("|"))
    return True


def check_last(abc, lyrics, plan):
    """楽譜の最後の区切りが、早口・ゆったりの枠に合うか"""
    import abc_edit
    secs = abc_edit.sections(abc)
    s, name = secs[-1], sk.norm(secs[-1][1])
    nth = sum(sk.norm(q[1]) == name for q in secs[:-1])
    notes = len(abc_edit.section_notes(abc).get(s[0]) or [])
    bpm = re.search(r"^Q:\s*1/4=(\d+(?:\.\d+)?)", abc, re.M)
    return check(sk.pick(plan, name, nth + 1), moras_of(lyrics, name, nth), notes, float(s[4] - s[3]), float(bpm.group(1)) if bpm else None)


def voice_problems(timing, lyrics, plan):
    """できた歌の速さが、早口・ゆったりの指定に合っていない区切り（日本語の文）。空なら合格。測れない区切りも合格にしない
    （2026-12-31 ユーザー「早口の条件満たせてないのに提供してくるのやめて」。境目は app/sing_speed.py: 6 以上が早口、3 未満がゆっくり）"""
    import sing_speed
    have = collections.Counter(sk.lyric_names(lyrics))
    want = []   # [(測る区切り, 速さ, 日本語の名前)]。番号で選んだ指定がある種類は 1 つずつ、ほかは同じ種類の全部をまとめて測る
    for n in SUNG:
        if any(pitch_range.split(k)[0] == n and pitch_range.split(k)[1] for k in plan or {}):
            want += [((sk.NAME_JA[n], i), sk.pick(plan, n, i), label(plan, n, i)) for i in range(1, have[n] + 1) if sk.pick(plan, n, i)]
        elif have[n] and sk.pick(plan, n, 0):
            want.append((sk.NAME_JA[n], plan[n], sk.NAME_JA[n]))
    if not want:
        return []
    got = {}
    try:
        for each in {isinstance(w[0], tuple) for w in want}:
            got.update({(p["name"], p["no"]) if each else p["name"]: p["speed"] for p in (sing_speed.measure(timing, each) or {"parts": []})["parts"]})
    except Exception:  # noqa: BLE001
        pass
    bad = []
    for at, k, ja in want:
        v = got.get(at)
        if v is None:
            bad.append(f"{ja}の歌の速さを測れず、{JA[k]}になったか確かめられませんでした")
        elif k == "fast" and v < sing_speed.FAST:
            bad.append(f"{ja}が早口になりませんでした（1 秒に {v:.1f} 音で、6 音以上必要です）")
        elif k == "slow" and v >= sing_speed.SLOW:
            bad.append(f"{ja}がゆったりになりませんでした（1 秒に {v:.1f} 音で、3 音未満にする必要があります）")
    return bad
