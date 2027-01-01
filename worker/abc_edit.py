"""YuE2 の楽譜（ABC）を、決まった手順で書き換える

できること:
  - sections(abc)                       : 楽譜の区切り（intro / verse / chorus など）の一覧と、曲の中での開始・終了の秒数
  - transpose(abc, semitones, key)      : 曲全体のキーを変える（メロディ・伴奏・コードをすべて同じだけ移す）
  - shift_melody(abc, idx, steps)       : 指定した区切りの歌のメロディだけを、キーの音階に沿って上げ下げする
                                          （steps=-2 で3度下。コードはそのままなので、和音から外れにくい）
  - set_tempo(abc, bpm)                 : テンポを変える
書き換えたあとは、公式の abc_tools.parse で形が正しいか確かめる（YuE2 が読めない楽譜は送らない）
"""
import re
from fractions import Fraction

NATURAL = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
LETTERS = "CDEFGAB"
MAJOR = [0, 2, 4, 5, 7, 9, 11]
# 調号の数（正: シャープ、負: フラット）
KEYS = {**dict(zip(("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"), range(-7, 8))),
        **dict(zip(("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"), range(-7, 8)))}
# 主音の高さ（0〜11）から、調号の少ない書き方のキー名
MAJOR_NAME = {0: "C", 1: "Db", 2: "D", 3: "Eb", 4: "E", 5: "F", 6: "F#", 7: "G", 8: "Ab", 9: "A", 10: "Bb", 11: "B"}
MINOR_NAME = {0: "Cm", 1: "C#m", 2: "Dm", 3: "Ebm", 4: "Em", 5: "Fm", 6: "F#m", 7: "Gm", 8: "G#m", 9: "Am", 10: "Bbm", 11: "Bm"}
TOKEN = re.compile(r'"(?P<chord>[^"\n]*)"|\[K:(?P<key>[^\]\n]+)\]|'
                   r"(?P<acc>\^\^|__|\^|_|=)?(?P<note>[A-Ga-gz])(?P<oct>[,']*)(?P<dur>[0-9]*)(?P<tie>-?)")
ROOT = re.compile(r"^([A-G](?:bb|##|b|#)?)(.*?)(?:/([A-G](?:bb|##|b|#)?))?$")


def keysig(key):
    n = KEYS[key]
    acc = {l: 0 for l in LETTERS}
    for l in ("FCGDAEB" if n > 0 else "BEADGCF")[:abs(n)]:
        acc[l] = 1 if n > 0 else -1
    return acc


def tonic(key):
    l = key[0]
    alt = {"#": 1, "b": -1}.get(key[1:2], 0)
    return (NATURAL[l] + alt) % 12


def is_minor(key):
    return key.endswith("m")


def spelling(key):
    """そのキーで、高さ（0〜11）をどう書くか（文字, 臨時記号）"""
    sig = keysig(key)
    table = {}
    for l in LETTERS:
        table[(NATURAL[l] + sig[l]) % 12] = (l, sig[l])
    flat = KEYS[key] < 0
    for pc in range(12):
        if pc not in table:
            for l in LETTERS:
                d = (pc - NATURAL[l] + 6) % 12 - 6
                if d == (-1 if flat else 1):
                    table[pc] = (l, d)
                    break
            else:   # シャープ・フラットの多いキーでは、白鍵の音（例: G#マイナーのラ）はナチュラルで書く
                table[pc] = next((l, 0) for l in LETTERS if NATURAL[l] == pc)
    return table


def key_name(tonic_pc, minor):
    return (MINOR_NAME if minor else MAJOR_NAME)[tonic_pc % 12]


def pitch_text(letter, alt, written, state):
    """音を ABC の文字に。小節の中の臨時記号の状態 state（文字ごと）を更新する"""
    out = ""
    if state.get(letter) != alt:
        out = {-2: "__", -1: "_", 0: "=", 1: "^", 2: "^^"}[alt]
        state[letter] = alt
    octave = (written - NATURAL[letter]) // 12 - 5   # 0 なら大文字（C=60 の段）
    if octave >= 1:
        out += letter.lower() + "'" * (octave - 1)
    else:
        out += letter + "," * (-octave)
    return out


def chord_text(chord, semis, key):
    m = ROOT.match(chord)
    if not m:
        return chord
    sp = spelling(key)

    def name(p):
        alt = {"#": 1, "##": 2, "b": -1, "bb": -2}.get(p[1:], 0)
        l, a = sp[(NATURAL[p[0]] + alt + semis) % 12]
        return l + {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[a]

    return name(m.group(1)) + m.group(2) + ("/" + name(m.group(3)) if m.group(3) else "")


def rewrite_bar(body, key_in, key_out, fn, chord_semis):
    """1小節ぶんの文字を書き換える。fn(pitch) が新しい高さを返す（None ならそのまま）"""
    if body.strip() == "Z" or re.fullmatch(r"Z\d*", body.strip()):
        return body
    out, pos = [], 0
    sig_in = keysig(key_in)
    local_in, state = {}, dict(keysig(key_out))
    sp = spelling(key_out)
    for m in TOKEN.finditer(body):
        out.append(body[pos:m.start()]); pos = m.end()
        if m.group("chord") is not None:
            out.append('"' + chord_text(m.group("chord"), chord_semis, key_out) + '"'); continue
        if m.group("key") is not None:
            out.append(m.group(0)); continue
        note = m.group("note")
        if note == "z":
            out.append(m.group(0)); continue
        L = note.upper()
        written = 60 + NATURAL[L] + (12 if note.islower() else 0) + 12 * (m.group("oct").count("'") - m.group("oct").count(","))
        alt = local_in.get(L, sig_in[L])
        if m.group("acc"):
            alt = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}[m.group("acc")]
            local_in[L] = alt
        p = fn(written + alt)
        l2, a2 = sp[p % 12]
        w2 = p - a2
        out.append(pitch_text(l2, a2, w2, state) + m.group("dur") + m.group("tie"))
    out.append(body[pos:])
    return "".join(out)


def _key_of(abc):
    return re.search(r"^K:\s*(\S+)", abc, re.M).group(1)


def _map_music(abc, fn_for, key_out, chord_semis_for):
    """楽譜の各行を書き換える。fn_for(section_index, voice, key) が高さの変換（None なら変えない）。key はその行のキー。
    途中でキーが変わる楽譜（K: の行がある）は、行ごとのキーで読み、key_out と同じだけ動かしたキーで書く"""
    key_in = _key_of(abc)
    delta = tonic(key_out) - tonic(key_in)

    def out_of(k):
        return key_out if k == key_in else k if delta % 12 == 0 else key_name(tonic(k) + delta, is_minor(k))
    lines, sec, voice, cur = [], -1, None, {}
    for line in abc.splitlines():
        if line.startswith("% "):
            sec += 1; lines.append(line); continue
        if line.startswith("K:"):
            k = line[2:].strip()
            if sec >= 0:
                cur[voice] = k
            lines.append("K:" + out_of(k)); continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            lines.append(line); continue
        if sec < 0 or voice is None or re.match(r"^[A-Za-z]:", line):
            lines.append(line); continue
        k = cur.get(voice, key_in)
        fn = fn_for(sec, voice, k)
        cs = chord_semis_for(sec, voice)
        if fn is None and cs == 0 and k == out_of(k):
            lines.append(line); continue
        bars = line.split("|")
        lines.append("|".join(rewrite_bar(b, k, out_of(k), fn or (lambda p: p), cs) if b.strip() else b for b in bars))
    return "\n".join(lines) + ("\n" if abc.endswith("\n") else "")


def transpose(abc, semitones, key=None):
    """曲全体を semitones 半音動かす。key を渡せば、そのキー名で書く（例: 'Ab'）"""
    k = _key_of(abc)
    key = key or key_name(tonic(k) + semitones, is_minor(k))
    return _map_music(abc, lambda s, v, k_: (lambda p: p + semitones), key, lambda s, v: semitones)


def shift_melody(abc, section_indexes, steps, octave=0):
    """指定した区切りの歌（Vocal）だけを、音階に沿って steps 段（と octave オクターブ）動かす"""
    def mover(k):   # k: その行のキー（途中でキーが変わる楽譜があるため）
        t = tonic(k)
        scale = [(t + d + (3 if is_minor(k) else 0)) % 12 for d in MAJOR]   # 平行調も同じ音階
        ladder = [p for p in range(128) if p % 12 in scale]   # 音階の音を低い順に並べたもの

        def move(p):
            extra = 0 if p % 12 in scale else 1   # 音階にない音は、半音下の音階の音として動かし、ずれを戻す
            return ladder[ladder.index(p - extra) + steps] + extra + 12 * octave
        return move

    idx = set(section_indexes)
    return fix_broken_ties(_map_music(abc, lambda s, v, k: mover(k) if (s in idx and v == "Vocal") else None, _key_of(abc), lambda s, v: 0))


def fix_broken_ties(abc):
    """動かした区切りと動かしていない区切りの境目で、タイ（-）の前後の音の高さが変わった所は、タイを外す
    （音をつながず、そこで切るだけ）。公式の確認（abc_tools.parse）の文言で、1 か所ずつ直す。
    2026-11-16: A メロだけ下げると、A メロの最後の音から B メロの最初の音へのタイで楽譜が読めなくなった"""
    import abc_tools
    for _ in range(100):
        try:
            abc_tools.parse(abc)
            return abc
        except abc_tools.AbcError as e:
            m = re.search(r"group \d+, (\w+), bar (\d+): tie (?:changes pitch|enters a rest)", str(e))
            if not m:
                return abc
            new = _drop_tie_before(abc, m.group(1), int(m.group(2)))
            if new == abc:
                return abc
            abc = new
    return abc


def _drop_tie_before(abc, voice, bar_no):
    """声部 voice の bar_no 小節目（1 から数える）に入るタイを外す（その前の小節の最後のタイ。なければ同じ小節の中のタイ）"""
    lines, cur, count, prev = abc.split("\n"), None, 0, None
    for li, line in enumerate(lines):
        v = re.match(r"^V:\s*(\w+)", line)
        if v:
            cur = v.group(1)
            continue
        if cur != voice or "|" not in line or line.startswith(("%", "X:", "T:", "M:", "L:", "Q:", "K:")):
            continue
        bars = line.split("|")
        for bi, b in enumerate(bars):
            if not b.strip():
                continue
            z = re.fullmatch(r"\s*Z(\d*)\s*", b)
            count += int(z.group(1) or "1") if z else 1
            if count >= bar_no:
                if prev is not None and re.search(r"-\s*$", lines[prev[0]].split("|")[prev[1]]):
                    pbars = lines[prev[0]].split("|")
                    pbars[prev[1]] = re.sub(r"-(\s*)$", r"\1", pbars[prev[1]])
                    lines[prev[0]] = "|".join(pbars)
                else:
                    bars[bi] = b.replace("-", "", 1)
                    lines[li] = "|".join(bars)
                return "\n".join(lines)
            prev = (li, bi)
    return abc


def set_tempo(abc, bpm):
    return re.sub(r"^Q:1/4=\d+", f"Q:1/4={int(bpm)}", abc, count=1, flags=re.M)


def sections(abc):
    """[(番号, 名前, 何回目か, 開始秒, 終了秒, 歌の最低音, 最高音)]。秒は楽譜のテンポから計算した値"""
    import abc_tools
    bpm = int(re.search(r"^Q:1/4=(\d+)", abc, re.M).group(1))
    out, count, sec, t0 = [], {}, -1, None
    # 区切りごとに、それより前の部分だけの楽譜を作って長さを測る
    lines = abc.splitlines()
    marks = [i for i, l in enumerate(lines) if l.startswith("% ")]
    head = lines[:marks[0]]
    score = abc_tools.parse(abc)
    vocal = score.voices["Vocal"]
    # 区切りの開始位置（四分音符の数）を、Vocal の小節を数えて求める
    pos, starts, bar_i = Fraction(0), [], 0
    voice = None
    for i, l in enumerate(lines):
        if l.startswith("% "):
            starts.append(pos)
        elif l.startswith("V:"):
            voice = l.split()[1]
        elif voice == "Vocal" and marks and i > marks[0] and not re.match(r"^[A-Za-z]:", l):
            for b in l.split("|"):
                if b.strip():
                    # 「Z2」のような何小節かまとめた休みは、その小節数ぶん進める
                    # （2026-11-16: 1 小節と数えていたため、イントロに Z2 がある曲で、後の区切りの位置が 1 小節ずれた）
                    z = re.fullmatch(r"\s*Z(\d*)\s*", b)
                    for _ in range(int(z.group(1) or "1") if z else 1):
                        pos += vocal.bars[bar_i][1]; bar_i += 1
    starts.append(pos)
    for n, i in enumerate(marks):
        name = lines[i][2:].strip()
        count[name] = count.get(name, 0) + 1
        a, b = starts[n], starts[n + 1]
        ps = [p for (t, p, d) in vocal.notes if a <= t < b]
        out.append((n, name, count[name], float(a) * 60 / bpm, float(b) * 60 / bpm,
                    min(ps) if ps else None, max(ps) if ps else None))
    return out


# ---------------- 参考曲の音域に合わせる ----------------
# 2026-11-16: YuE2 は音域を指定する入力がなく、参考曲（ゴールデンタイムラバー）より 3〜9 半音高い歌を書く。
# そこで YuE2 が書いた楽譜を、区切りの種類ごとに音階に沿って上げ下げして参考曲の高さに近づけ、
# 区切りの歌い出しだけを、近くの主和音の音（ド・ミ・ソ）に直す（ユーザーの指示: 歌い出しはド・ミ・ソが定石）
RANGE_STEPS = range(-7, 3)
START_PENALTY = 0.3   # 同じくらい合うなら、歌い出しを直さずに済む段数を選ぶ（半音に換算した重み）


def triad(key):
    t = tonic(key)
    return {t % 12, (t + (3 if is_minor(key) else 4)) % 12, (t + 7) % 12}


def _vocal_by_section(abc):
    """{区切りの番号: [(位置, 歌う高さ), ...]}（楽譜は歌を 1 オクターブ上に書くので 12 引く）。
    先頭は「歌い出し」の音: 区切りの最初の音へ休みなしで食い込んでくる音（前の区切りの最後の 1 小節以内）があれば、そこから"""
    import abc_tools
    sc = abc_tools.parse(abc)
    notes = sc.voices["Vocal"].notes
    out = {}
    for s in sections(abc):
        a, b = s[3] * sc.bpm / 60, s[4] * sc.bpm / 60
        ks = [k for k, (t, p, d) in enumerate(notes) if a - 1e-6 <= float(t) < b - 1e-6]
        if not ks:
            continue
        k = _phrase_start(notes, ks[0], a)
        out[s[0]] = [(float(notes[j][0]), notes[j][1] - 12) for j in range(k, ks[-1] + 1)]
    return out


PICKUP_Q = 4   # 食い込みとして見る長さ（四分音符いくつ分 = 1 小節）


def _phrase_start(notes, k, sec_start):
    while k > 0:
        t0, p0, d0 = notes[k - 1]
        if float(t0) < sec_start - PICKUP_Q - 1e-6 or float(t0 + d0) < float(notes[k][0]) - 1e-6:
            break
        k -= 1
    return k


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


CHORD_WEIGHT = 0.1   # 和音に合う割合が 10 ポイント下がるのを、中心が 1 半音ずれるのと同じ重さに見る
FLOOR_WEIGHT = 1.0   # 参考曲の最低音より下に出た半音の数


def chord_tones(name):
    m = ROOT.match(name.strip())
    if not m:
        return None
    r = (NATURAL[m.group(1)[0]] + {"#": 1, "##": 2, "b": -1, "bb": -2}.get(m.group(1)[1:], 0)) % 12
    q = m.group(2)
    minor = q.startswith("m") and not q.startswith("maj")
    t = {r, (r + (3 if minor else 4)) % 12, (r + (6 if "dim" in q or "b5" in q else 7)) % 12}
    if "maj7" in q:
        t.add((r + 11) % 12)
    elif "7" in q:
        t.add((r + (9 if "dim7" in q else 10)) % 12)
    if "sus4" in q:
        t = {r, (r + 5) % 12, (r + 7) % 12}
    elif "sus2" in q:
        t = {r, (r + 2) % 12, (r + 7) % 12}
    return t


def chord_fit(abc, section_indexes=None):
    """歌の音のうち、その時に楽譜のコード（歌の段に書かれた和音記号）の音に入っている割合（長さで重み）。0〜100"""
    import abc_tools
    sc = abc_tools.parse(abc)
    unit = Fraction(1, 4) / Fraction(re.search(r"^L:\s*(\d+/\d+)", abc, re.M).group(1))   # 四分音符 1 つが何単位か
    meter = re.search(r"^M:\s*(\d+)/(\d+)", abc, re.M)
    bar_q = Fraction(int(meter.group(1)) * 4, int(meter.group(2))) if meter else Fraction(4)   # 1 小節が四分音符いくつか
    chords, pos, voice, started = [], Fraction(0), None, False
    for line in abc.splitlines():
        if line.startswith("% "):
            started = True
            continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            continue
        if not started or voice != "Vocal" or re.match(r"^[A-Za-z]:", line):
            continue
        for b in line.split("|"):
            z = re.fullmatch(r"\s*Z(\d*)\s*", b)
            if z:
                pos += int(z.group(1) or "1") * bar_q
                continue
            for m in TOKEN.finditer(b):
                if m.group("chord") is not None:
                    t = chord_tones(m.group("chord"))
                    if t:
                        chords.append((pos, t))
                elif m.group("note"):
                    pos += Fraction(int(m.group("dur") or "1")) / unit
    rng = None
    if section_indexes is not None:
        rng = [(s[3] * sc.bpm / 60, s[4] * sc.bpm / 60) for s in sections(abc) if s[0] in set(section_indexes)]
    a = b = 0.0
    k = 0
    for (t, p, d) in sc.voices["Vocal"].notes:
        if rng and not any(x <= float(t) < y for x, y in rng):
            continue
        while k + 1 < len(chords) and chords[k + 1][0] <= t:
            k += 1
        if not chords or chords[k][0] > t:
            continue
        a += float(d) * (p % 12 in chords[k][1])
        b += float(d)
    return 100 * a / b if b else 100.0


def fit_range(abc, targets, floor=None):
    """targets: {区切りの名前（verse など）: 参考曲のその区切りの歌の中心の高さ（MIDI 番号）}、floor: 参考曲の歌の最低音。
    区切りの名前ごとに、同じ段数だけ動かす（くり返しのサビなどで高さがばらばらにならないように）。
    段数は「中心の高さの差＋最低音より下に出た分＋和音に合う割合が下がった分」が一番小さいもの。(楽譜, 報告)"""
    key = _key_of(abc)
    tri = triad(key)
    secs = sections(abc)
    report = []
    for name, target in targets.items():
        idx = [s[0] for s in secs if s[1] == name]
        if not idx:
            continue
        try:
            fit0 = chord_fit(abc, idx)
        except Exception:
            fit0 = None
        best = None
        for st in RANGE_STEPS:
            try:
                a2 = shift_melody(abc, idx, st) if st else abc
                v = _vocal_by_section(a2)
                fit = chord_fit(a2, idx) if fit0 is not None else None
            except Exception:
                continue
            got = [v[i] for i in idx if i in v]
            if not got:
                continue
            cost = sum(abs(_median([p for _, p in ns]) - target) + START_PENALTY * (ns[0][1] % 12 not in tri)
                       + (FLOOR_WEIGHT * max(0, floor - min(p for _, p in ns)) if floor else 0) for ns in got) / len(got)
            if fit is not None:
                cost += CHORD_WEIGHT * max(0.0, fit0 - fit)
            if best is None or cost < best[0]:
                best = (cost, st, a2)
        if best:
            abc = best[2]
            report.append({"区切り": name, "段": best[1]})
    abc, starts = fix_starts(abc, [s[0] for s in secs if s[1] in targets])
    v = _vocal_by_section(abc)
    for r in report:
        ins = [i for i in (s[0] for s in secs if s[1] == r["区切り"]) if i in v]
        r["中心"] = [_median([p for _, p in v[i]]) for i in ins]
        r["参考の中心"] = targets[r["区切り"]]
        r["歌い出し"] = [v[i][0][1] for i in ins]
        r["主和音"] = sorted(tri)
        r["最低音"] = min(min(p for _, p in v[i]) for i in ins)
    return abc, {"区切り": report, "歌い出しを直した所": starts}


def fix_starts(abc, section_indexes):
    """区切りの歌い出しの音（食い込みを含めたフレーズの最初の音）が主和音の音でなければ、いちばん近い主和音の音に直す。
    最初の音と同じ高さで休みなしに続く音（連打・タイ）も一緒に動かす（メロディの形を崩さないため。1 小節まで）。
    同じだけ近い候補が 2 つあれば、その後に来る音に近い方（跳びが小さい方）。リズムと歌詞の割り当ては変えない。(楽譜, 直した所)"""
    import abc_tools
    key = _key_of(abc)
    tri = triad(key)
    sc = abc_tools.parse(abc)
    notes = sc.voices["Vocal"].notes
    v = _vocal_by_section(abc)
    starts = {float(t): k for k, (t, p, d) in enumerate(notes)}
    move = {}   # 直す音の開始位置（四分音符単位）→ 新しい書いた高さ
    changed = []
    for i in section_indexes:
        if i not in v or v[i][0][1] % 12 in tri:
            continue
        k = starts[v[i][0][0]]
        p0 = notes[k][1]
        run = [k]
        while run[-1] + 1 < len(notes):
            t1, p1, d1 = notes[run[-1]]
            t2, p2, d2 = notes[run[-1] + 1]
            if p2 != p0 or float(t1 + d1) < float(t2) - 1e-6 or float(t2 - notes[k][0]) >= PICKUP_Q:
                break
            run.append(run[-1] + 1)
        nxt = notes[run[-1] + 1][1] if run[-1] + 1 < len(notes) else p0
        cands = [q for q in range(p0 - 4, p0 + 5) if q % 12 in tri]
        q = min(cands, key=lambda q: (abs(q - p0), abs(q - nxt)))
        for j in run:
            move[float(notes[j][0])] = q
        changed.append({"区切り番号": i, "元": p0 - 12, "新": q - 12, "動かした音の数": len(run)})
    if not move:
        return abc, changed
    return apply_moves(abc, move), changed


def apply_moves(abc, move):
    """歌（Vocal）の音の高さを書き換える。move: {音の開始位置（四分音符単位）: 新しい書いた高さ}。
    タイで続く音も同じ高さにする。リズムと歌詞の割り当ては変えない"""
    import abc_tools
    key = _key_of(abc)
    unit = Fraction(1, 4) / Fraction(re.search(r"^L:\s*(\d+/\d+)", abc, re.M).group(1))
    meter = re.search(r"^M:\s*(\d+)/(\d+)", abc, re.M)
    bar_q = Fraction(int(meter.group(1)) * 4, int(meter.group(2))) if meter else Fraction(4)
    lines, voice, started, pos = abc.split("\n"), None, False, Fraction(0)
    tie_to = None   # 直した音がタイで続くとき、続きの音も同じ高さにする
    for li, line in enumerate(lines):
        if line.startswith("% "):
            started = True
            continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            continue
        if started and voice == "Vocal" and line.startswith("K:"):   # 途中でキーが変わる楽譜
            key = line[2:].strip()
        if not started or voice != "Vocal" or re.match(r"^[A-Za-z]:", line):
            continue
        bars = line.split("|")
        for bi, b in enumerate(bars):
            z = re.fullmatch(r"\s*Z(\d*)\s*", b)
            if z:
                pos += int(z.group(1) or "1") * bar_q
                continue
            new = []   # この小節の音（休み以外）ごとの、新しい高さ（None は変えない）
            for m in TOKEN.finditer(b):
                if m.group("note") is None:
                    continue
                if m.group("note") != "z":
                    q = move.get(float(pos), tie_to)
                    new.append(q)
                    tie_to = q if (q is not None and m.group("tie")) else None
                pos += Fraction(int(m.group("dur") or "1")) / unit
            if any(q is not None for q in new):
                it = iter(new)

                def fn(p, it=it):
                    q = next(it)
                    return p if q is None else q
                bars[bi] = rewrite_bar(b, key, key, fn, 0)
        lines[li] = "|".join(bars)
    abc = "\n".join(lines)
    abc_tools.parse(abc)   # 読めない楽譜は送らない
    return abc


RANGE_OK = 2   # 区切りの中心が参考曲から何半音以内なら「合った」とするか


def range_report(abc, targets, want=None):
    """YuE2 が書いた楽譜を書き換えずに、区切りの名前ごとの歌の中心と最低音を測る（range_ok・range_score で使う形）。
    2026-12-02: 楽譜の高さをアプリが動かす fit_range の代わりに、測って、合わなければ YuE2 に書き直させる"""
    secs = sections(abc)
    v = _vocal_by_section(abc)
    report = []
    for name, target in targets.items():
        ins = [s[0] for s in secs if s[1] == name and s[0] in v and (want is None or want(s[0]))]   # want: 高さを合わせる区切りか（番号で聞く）
        if not ins:
            continue
        report.append({"区切り": name, "中心": [_median([p for _, p in v[i]]) for i in ins], "参考の中心": target,
                       "最低音": min(min(p for _, p in v[i]) for i in ins)})
    return {"区切り": report}


def range_ok(report, floor=None):
    """fit_range の報告で、全部の区切りの中心が RANGE_OK 半音以内、歌い出しが主和音の音、最低音が参考曲より 2 半音以上下に出ない"""
    for r in report["区切り"]:
        if any(abs(c - r["参考の中心"]) > RANGE_OK for c in r["中心"]):
            return False
        if any(p % 12 not in r.get("主和音", range(12)) for p in r.get("歌い出し", [])):   # 歌い出しの音の決まりは、アプリが楽譜を動かしていたころのもの（range_report の報告にはない）
            return False
        if floor is not None and r["最低音"] < floor - 2:
            return False
    return True


def range_score(report):
    """合わなさの合計（小さいほどよい）。書き直した楽譜のうち一番よいものを選ぶのに使う"""
    return sum(abs(c - r["参考の中心"]) for r in report["区切り"] for c in r["中心"])


def first_notes(abc):
    """{区切りの番号: その区切りの中で最初に歌う音（歌う高さの MIDI 番号）}。前の区切りからの食い込みは含めない"""
    import abc_tools
    sc = abc_tools.parse(abc)
    notes = sc.voices["Vocal"].notes
    out = {}
    for s in sections(abc):
        a, b = s[3] * sc.bpm / 60, s[4] * sc.bpm / 60
        ks = [p for (t, p, d) in notes if a - 1e-6 <= float(t) < b - 1e-6]
        if ks:
            out[s[0]] = ks[0] - 12   # 楽譜は歌を 1 オクターブ上に書く
    return out


def section_notes(abc):
    """{区切りの番号: [(開始位置（四分音符単位）, 歌う高さ), ...]}。その区切りの中で鳴る歌の音を、順番に（タイでつながった音は 1 つ）"""
    import abc_tools
    sc = abc_tools.parse(abc)
    notes = sc.voices["Vocal"].notes
    out = {}
    for s_ in sections(abc):
        a, b = s_[3] * sc.bpm / 60, s_[4] * sc.bpm / 60
        out[s_[0]] = [(float(t), p - 12) for (t, p, d) in notes if a - 1e-6 <= float(t) < b - 1e-6]
    return out


def set_notes(abc, changes):
    """changes: [(区切りの番号, その区切りの中で何番目の音か（0 から。-1 は最後の音）, 新しい歌う高さ（MIDI）)]。
    指定した音だけ高さを変える（ほかの音・リズム・歌詞の割り当ては変えない）。(楽譜, 変えた音の報告)"""
    sn = section_notes(abc)
    move, rep = {}, []
    for i, k, q in changes:
        ns = sn.get(int(i)) or []
        if not ns or not (-len(ns) <= int(k) < len(ns)):
            raise ValueError(f"区切り {i} に {k} 番目の音がありません（{len(ns)} 音）")
        t, p = ns[int(k)]
        move[t] = int(q) + 12   # 楽譜は歌を 1 オクターブ上に書く
        rep.append({"区切り番号": int(i), "音": int(k), "元": p, "新": int(q)})
    return (apply_moves(abc, move) if move else abc), rep


BEAT_Q = Fraction(1)      # 1 拍 = 四分音符 1 つ（4/4 拍子）
OFF_Q = Fraction(1, 2)    # 裏拍 = 拍の頭から 8 分音符 1 つ分あと


def _beat_kind(t):
    """拍の中での位置: "on"（拍の頭）/ "off"（拍のちょうど半分）/ "other"（それ以外の 16 分などのずれ）"""
    r = Fraction(t) % BEAT_Q
    return "on" if r == 0 else "off" if r == OFF_Q else "other"


def first_beats(abc):
    """{区切りの番号: その区切りの最初の歌の音の位置（"on" / "off" / "other"）}"""
    return {i: _beat_kind(Fraction(ns[0][0]).limit_denominator(64)) for i, ns in section_notes(abc).items() if ns}


def set_first_beat(abc, idx, beat):
    """区切り idx の最初の歌の音の入りを、表拍（beat="on": 拍の頭）か裏拍（"off": 拍の半分あと）に動かす。
    動かすのは最初の音の始まりだけ: 前の休みを長く／短くし、その分だけ最初の音の長さを短く／長くする（ほかの音の位置は変えない）。
    すでにその位置なら何もしない。(楽譜, 報告)。動かせないとき（最初の音が短すぎる・前に休みがない など）は ValueError"""
    import abc_tools
    ns = section_notes(abc).get(int(idx)) or []
    if not ns:
        raise ValueError(f"区切り {idx} に歌の音がありません")
    t0 = Fraction(ns[0][0]).limit_denominator(64)
    r = t0 % BEAT_Q
    if beat == "on":
        if r == 0:
            return abc, None
        new_t = t0 - r          # まず前の拍の頭へ（前の休みを短くする）
        try:
            return _move_first(abc, idx, t0, new_t, beat)
        except ValueError:
            # 2026-11-27: 前に休みがない・最初の音が短くて前へ動かせず、修正が 3 回とも失敗した。
            # 裏拍のときと同じく、反対向き（後ろの拍の頭）にも動かしてみる
            return _move_first(abc, idx, t0, new_t + BEAT_Q, beat)
    elif beat == "off":
        if r == OFF_Q:
            return abc, None
        new_t = t0 - r + OFF_Q if r < OFF_Q else t0 - r + BEAT_Q + OFF_Q
        try:
            return _move_first(abc, idx, t0, new_t, beat)
        except ValueError:
            # 最初の音が短くて後ろへずらせないときは、前の休みを使って半拍前の裏拍へ（食い気味に入る）
            return _move_first(abc, idx, t0, new_t - BEAT_Q, beat)
    else:
        raise ValueError("beat は on か off です")
    return _move_first(abc, idx, t0, new_t, beat)


def _rest_tokens(n):
    """長さ n（楽譜の単位）の休みを、楽譜で使える長さの休みの並びで書く（例: 5 → "z4z1"）。
    2026-11-23: ずらした分の休みが「z5」になり、楽譜で使えない長さとしてずらせなかった"""
    import abc_tools
    out = []
    for d in sorted(abc_tools.DURATIONS, reverse=True):
        while n >= d:
            out.append(f"z{d}")
            n -= d
    return "".join(out)


def _move_first(abc, idx, t0, new_t, beat):
    import abc_tools
    unit = Fraction(1, 4) / Fraction(re.search(r"^L:\s*(\d+/\d+)", abc, re.M).group(1))   # 1 単位が四分音符いくつか
    meter = re.search(r"^M:\s*(\d+)/(\d+)", abc, re.M)
    bar_q = Fraction(int(meter.group(1)) * 4, int(meter.group(2))) if meter else Fraction(4)
    lines, voice, started, pos = abc.split("\n"), None, False, Fraction(0)
    prev_rest = None   # 直前の休み（行, 小節, 一致, 開始位置）
    for li, line in enumerate(lines):
        if line.startswith("% "):
            started = True
            continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            continue
        if not started or voice != "Vocal" or re.match(r"^[A-Za-z]:", line):
            continue
        bars = line.split("|")
        for bi, b in enumerate(bars):
            z = re.fullmatch(r"\s*Z(\d*)\s*", b)
            if z:
                pos += int(z.group(1) or "1") * bar_q
                prev_rest = None
                continue
            for m in TOKEN.finditer(b):
                if m.group("note") is None:
                    continue
                dur = Fraction(int(m.group("dur") or "1")) / unit
                if m.group("note") == "z":
                    prev_rest = (bi, m, pos)
                elif pos == t0:
                    shift = new_t - t0           # 負なら前へ、正なら後ろへ
                    d_units = int(m.group("dur") or "1")
                    s_units = int(abs(shift) * unit)   # 動かす長さ（楽譜の単位の数）
                    if shift < 0:
                        # 前へ: 直前の休み（同じ小節の中で、この音の直前に終わるもの）を短くし、音を長くする
                        if not prev_rest or prev_rest[0] != bi or prev_rest[2] + Fraction(int(prev_rest[1].group("dur") or "1")) / unit != pos \
                                or int(prev_rest[1].group("dur") or "1") < s_units:
                            if beat == "off":
                                raise ValueError(f"区切り {idx} の最初の音の前に休みがなく、入りを前へ動かせません")
                            # 表拍に合わせるときは、前に休みがなければ後ろの拍の頭へ動かす
                            shift = shift + BEAT_Q
                            s_units = int(shift * unit)
                        else:
                            rm = prev_rest[1]
                            left = int(rm.group("dur") or "1") - s_units
                            if (d_units + s_units) not in abc_tools.DURATIONS:
                                raise ValueError(f"区切り {idx} の最初の音を、楽譜で使える長さのまま前へ動かせません")
                            new_note = (m.group("acc") or "") + m.group("note") + m.group("oct") + str(d_units + s_units) + m.group("tie")
                            seg = b[:rm.start()] + (_rest_tokens(left) if left else "") + b[rm.end():m.start()] + new_note + b[m.end():]
                            bars[bi] = seg
                            lines[li] = "|".join(bars)
                            out = "\n".join(lines)
                            abc_tools.parse(out)
                            return out, {"区切り番号": int(idx), "入り": beat, "動かした": f"{float(shift):+.2f} 拍"}
                    # 後ろへ: 音の前に休みを入れて、音を短くする
                    # 2026-11-23: 0.125 拍だけずらすと最初の音の長さが 5 になり、楽譜で使えない長さとしてずらせなかった。
                    # 短くした長さが使えない長さなら、後ろの音で吸収するやり方にする
                    if d_units <= s_units or (d_units - s_units) not in abc_tools.DURATIONS or s_units not in abc_tools.DURATIONS:
                        # 2026-11-23: 最初の音が短いと動かせず、「才」が 3 回とも裏拍のままだった。最初の音の長さは変えずに、
                        # 同じ小節の中で後ろに続く音のうち長い音（または休み）で、ずらした分の長さを吸収する（最初の何音かをまとめて後ろへ）
                        later = [x for x in TOKEN.finditer(b, m.end()) if x.group("note") is not None]
                        if any(x.group("tie") for x in later) or m.group("tie"):
                            raise ValueError(f"区切り {idx} の最初の音が短すぎて、入りを後ろへ動かせません")
                        # 1 つの長い音で吸収できなければ、後ろの音を少しずつ短くして合計で吸収する（長い音から、使える長さのまま）
                        new_d = {x.start(): int(x.group("dur") or "1") for x in later}
                        need = s_units
                        for x in sorted(later, key=lambda x: -int(x.group("dur") or "1")):
                            if need <= 0:
                                break
                            d0 = new_d[x.start()]
                            for d1 in sorted((v for v in abc_tools.DURATIONS if v < d0), reverse=True):
                                if d0 - d1 <= need:
                                    new_d[x.start()] = d1
                                    need -= d0 - d1
                                    break
                        if need != 0:
                            raise ValueError(f"区切り {idx} の最初の音が短すぎて、入りを後ろへ動かせません")
                        out_b, pos_b = b[:m.start()] + _rest_tokens(s_units) + " ", m.start()
                        for x in later:
                            out_b += b[pos_b:x.start()] + (x.group("acc") or "") + x.group("note") + x.group("oct") + str(new_d[x.start()])
                            pos_b = x.end()
                        seg = out_b + b[pos_b:]
                        bars[bi] = seg
                        lines[li] = "|".join(bars)
                        out = "\n".join(lines)
                        abc_tools.parse(out)
                        return out, {"区切り番号": int(idx), "入り": beat, "動かした": f"{float(shift):+.2f} 拍（後ろの音で吸収）"}
                    new_note = (m.group("acc") or "") + m.group("note") + m.group("oct") + str(d_units - s_units) + m.group("tie")
                    acc_start = m.start()
                    seg = b[:acc_start] + _rest_tokens(s_units) + " " + new_note + b[m.end():]
                    bars[bi] = seg
                    lines[li] = "|".join(bars)
                    out = "\n".join(lines)
                    abc_tools.parse(out)
                    return out, {"区切り番号": int(idx), "入り": beat, "動かした": f"{float(shift):+.2f} 拍"}
                else:
                    prev_rest = None
                pos += dur
    raise ValueError(f"区切り {idx} の最初の音が楽譜の中で見つかりませんでした")


def silence_sections(abc, idxs):
    """区切り idxs の歌（Vocal）の音を、同じ長さの休みにする（コードと伴奏はそのまま）。
    2026-11-21: 歌詞のないイントロに YuE2 が歌の音を書くと、そこで声を出し、歌い始めがずれた"""
    import abc_tools
    want = set(int(i) for i in idxs)
    if not want:
        return abc
    lines, sec, voice = abc.split("\n"), -1, None
    for li, line in enumerate(lines):
        if line.startswith("% "):
            sec += 1
            continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            continue
        if sec not in want or voice != "Vocal" or re.match(r"^[A-Za-z]:", line) or sec < 0:
            continue
        out, pos = [], 0
        for m in TOKEN.finditer(line):
            out.append(line[pos:m.start()]); pos = m.end()
            if m.group("note") is not None and m.group("note") != "z":
                out.append("z" + (m.group("dur") or ""))   # 音を同じ長さの休みに（タイも外す）
            else:
                out.append(m.group(0))
        out.append(line[pos:])
        lines[li] = "".join(out)
    abc = fix_broken_ties("\n".join(lines))
    abc_tools.parse(abc)
    return abc


def silence_from(abc, idx, k):
    """区切り idx の k 番目の歌の音から、その区切りの終わりまでを休みにする（リズムの長さはそのまま）。
    2026-11-21: 次の区切りの最初の言葉が、この区切りの終わりの音に乗って歌われたので、その音をなくして次の区切りの頭で歌わせる"""
    import abc_tools
    ns = section_notes(abc).get(int(idx)) or []
    starts = {t for t, p in ns[int(k):]}
    if not starts:
        return abc
    unit = Fraction(1, 4) / Fraction(re.search(r"^L:\s*(\d+/\d+)", abc, re.M).group(1))
    meter = re.search(r"^M:\s*(\d+)/(\d+)", abc, re.M)
    bar_q = Fraction(int(meter.group(1)) * 4, int(meter.group(2))) if meter else Fraction(4)
    lines, voice, started, pos, mute_tie = abc.split("\n"), None, False, Fraction(0), False
    for li, line in enumerate(lines):
        if line.startswith("% "):
            started = True
            continue
        if line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else voice
            continue
        if not started or voice != "Vocal" or re.match(r"^[A-Za-z]:", line):
            continue
        bars = line.split("|")
        for bi, b in enumerate(bars):
            z = re.fullmatch(r"\s*Z(\d*)\s*", b)
            if z:
                pos += int(z.group(1) or "1") * bar_q
                continue
            out, p0 = [], 0
            for m in TOKEN.finditer(b):
                out.append(b[p0:m.start()]); p0 = m.end()
                if m.group("note") is not None:
                    dur = Fraction(int(m.group("dur") or "1")) / unit
                    if m.group("note") != "z" and (float(pos) in starts or mute_tie):
                        out.append("z" + (m.group("dur") or ""))
                        mute_tie = bool(m.group("tie"))
                    else:
                        out.append(m.group(0))
                        mute_tie = False
                    pos += dur
                else:
                    out.append(m.group(0))
            out.append(b[p0:])
            bars[bi] = "".join(out)
        lines[li] = "|".join(bars)
    abc = fix_broken_ties("\n".join(lines))
    abc_tools.parse(abc)
    return abc
