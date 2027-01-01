"""歌の高さを参考曲に合わせる決まり（2027-01-01 ユーザー「全然音域違くない？」「直せ」）

前は、区切り全体の「音の数で数えた真ん中の高さ」が参考曲の ±2 半音なら合格にしていた。Deep Night Dive の A メロは、歌っている時間の半分が A#3 以上
（参考曲は 1 割）なのに、真ん中が G#3 と数えられて合格した。目標も、しゃくりで間の高さを拾った F#3（正しくは F3）だった。今は:
  1. 参考曲の歌を、キーの判定と同じ読み方（keyjudge.ear_notes）で音符にし、歌った長さで数える（ref_pitch.py）
  2. 区切り全体（真ん中の高さ・低い音と高い音の割合）と、2 小節ごと（真ん中の高さ）の両方を見る。2 小節ごとの幅は、参考曲自身の 2 小節ごとの値から取る
  3. 楽譜を書かせる途中（Band）・書き終えた楽譜（score_problems）・できた歌声（voice_problems）を、同じ決まりで見る
音符・音は書き換えない（書かせる前の制限と、採るか捨てるかだけ）。

range_target の "hist": {区切り: {"hist": {高さ: 割合}, "lines": [2 小節ごとの真ん中の高さ]}}（高さは実際に歌う MIDI の番号）
"""
import collections
import re

import abc_edit

MID_OK = 2                       # 区切り全体の真ん中の高さのずれの許容（半音。音階の隣の音まで）
WRITE, SCORE, VOICE = .06, .10, .18   # 低い音・高い音の割合のずれの許容: 書かせる途中・書き終えた楽譜・歌声（楽譜と歌声の差は、残っている 4 曲でほとんどが 0.1 以内）
VOICE_LINE = 1                   # 歌声の 1 行ごとの真ん中の高さの、参考曲の幅からはみ出してよい半音の数（音階の隣の音には届かない）
LINE_SEC = 1.0                   # 歌がこれより短い行は見ない（秒）
BLOCK = 2                        # 何小節を 1 行と見るか
GRACE = 12                       # 書かせる途中で、割合を数え始める前に許す長さ（32 分音符の数）
again = 0                        # 歌声の高さで落ちた回数（yue2_job が回ごとに入れる）。同じ条件でやり直さず、書かせる途中の許容を狭くする
SCALE = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
NAME_JA = {"verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ"}


def nn(p):
    return ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[int(round(p)) % 12] + str(int(round(p)) // 12 - 1)


def mid_of(hist):
    """長さで数えた真ん中の高さ"""
    half, c = sum(hist.values()) / 2, 0
    for p in sorted(hist):
        c += hist[p]
        if c >= half - 1e-9:
            return p


def hist_of(notes, a=None, b=None):
    """notes [(開始, 長さ, 高さ)] の、a〜b にある分を {高さ: 長さ} に"""
    h = collections.Counter()
    for t, d, p in notes:
        d = d if a is None else min(t + d, b) - max(t, a)
        if d > 0:
            h[int(p)] += d
    return h


def scale_pcs(key):
    t = abc_edit.tonic(key)
    return {(t + k) % 12 for k in SCALE[abc_edit.is_minor(key)]}


def snap(p, pcs):
    return next(q for d in range(7) for q in (p - d, p + d) if q % 12 in pcs)


def pick(plan, name, nth):
    """区切りごとの指定（キー・早口など）から、name の nth 番目（1 始まり）の分。番号つき（"verse:1"）が、番号なし（"verse"。全部の回）より先。
    番号を見る所は全部これを通す（2027-01-01 ユーザー「特定のセクションだけ」）。"none" は「この回は指定なし」"""
    v = (plan or {}).get(f"{name}:{nth}")
    v = (plan or {}).get(name) if v is None else v
    return None if v == "none" else v


def split(k):
    """"verse:1" → ("verse", 1)、"verse" → ("verse", 0)"""
    n, _, no = str(k).partition(":")
    return n, int(no or 0)


def part_key(name, no=0):
    return f"{name}:{int(no)}" if int(no or 0) > 0 else name


def numbered(plan):
    """番号つきの指定があるか"""
    return any(split(k)[1] for k in plan or {})


def part_names(plan):
    return {split(k)[0] for k in plan or {}}


def part_ja(k, ja=None):
    n, no = split(k)
    return (f"{no}番の" if no else "") + (ja or NAME_JA).get(n, n)


def parts_missing(plan, lyrics, ja=None):
    """番号つきで指定された区切りのうち、歌詞にないもの（日本語の名前）"""
    have = collections.Counter(_norm(t) for t in re.findall(r"(?m)^\s*\[([^\]\n]+)\]\s*$", lyrics or ""))
    return [part_ja(k, ja) for k in plan or {} if split(k)[1] > have[split(k)[0]]]


def clean_only(items):
    """高さを合わせる区切りの一覧 [{"part": 区切り, "no": 何番目か（なければ全部）}]。「全部」が入っていれば None（全部の区切りを合わせる）"""
    out = []
    for x in items or []:
        p, n = _norm(x.get("part") or ""), int(x.get("no") or 0)
        if p == "all":
            return None
        if p in NAME_JA and {"part": p, "no": n} not in out:
            out.append({"part": p, "no": n})
    return out or None


def wants(rng, name, nth):
    """この区切り（同じ種類の中の nth 番目）の高さを参考曲に合わせるか（2027-01-01 ユーザー「特定のセクションの音域だけとか指定できるように」）。
    range_target の "only" がなければ全部の区切りを合わせる。選ばれていない区切りは、書かせる途中・楽譜・歌声のどこでも高さを見ない"""
    only = (rng or {}).get("only")
    return not only or any(x["part"] == _norm(name) and x.get("no", 0) in (0, nth) for x in only)


def nth_of(secs, idx):
    """楽譜の区切りの一覧（abc_edit.sections）で、番号 idx の区切りが同じ種類の何番目か"""
    k = _norm(next(s[1] for s in secs if s[0] == idx))
    return sum(1 for s in secs if _norm(s[1]) == k and s[0] <= idx)


def only_ja(only):
    return "・".join((f"{x['no']}番の" if x.get("no") else "") + NAME_JA[x["part"]] for x in only or [])


def only_missing(only, targets, lyrics=None):
    """選ばれた区切りのうち、参考曲に高さの目標がないもの・歌詞にないもの（日本語の文）"""
    have = collections.Counter(_norm(t) for t in re.findall(r"(?m)^\s*\[([^\]\n]+)\]\s*$", lyrics or ""))
    out = []
    for x in only or []:
        ja = only_ja([x])
        if x["part"] not in (targets or {}):
            out.append(f"参考曲に{NAME_JA[x['part']]}の歌の高さの記録がないので、{ja}は合わせられません")
        elif lyrics is not None and have[x["part"]] < max(1, x.get("no", 0)):
            out.append(f"この曲の歌詞に{ja}がありません")
    return out


def shape(rng, name, key):
    """この区切りの目標。参考曲の音を、この曲のキーの音にそろえて数える。参考曲の音の内訳がなければ None"""
    r = ((rng or {}).get("hist") or {}).get(name)
    if not r or not r.get("hist"):
        return None
    pcs, h = scale_pcs(key), collections.Counter()
    for p, v in r["hist"].items():
        h[snap(int(p), pcs)] += v
    T = sum(h.values())
    h = {p: v / T for p, v in h.items()}
    mid = mid_of(h)
    ls = [snap(int(x), pcs) for x in r.get("lines") or []] or [mid]
    top = max(p for p in h if sum(v for q, v in h.items() if q >= p) >= .05)   # 一番上の 5% は、たまに出るだけの音や楽器の漏れなので幅に入れない
    L, H = mid - 1, mid + 3
    # 画面に出す音の名前は、このキーにある音で書く（F マイナーの曲に「E3 以下」と書かない）
    return {"mid": mid, "L": L, "H": H, "L_ja": nn(next(p for p in range(L, L - 7, -1) if p % 12 in pcs)), "H_ja": nn(next(p for p in range(H, H + 7) if p % 12 in pcs)),
            "low": sum(v for p, v in h.items() if p <= L), "high": sum(v for p, v in h.items() if p >= H),
            "lines": (min(ls + [mid]), max(ls + [mid])), "top": max(top, mid + 5)}


def problems(sh, hist, lines, slack, line_slack=0):
    """歌の高さが参考曲と違う所（日本語の文）。空なら合格。lines: [(行の呼び名, {高さ: 長さ})]"""
    T = sum(hist.values())
    if not T:
        return []
    out, mid = [], mid_of(hist)
    if abs(mid - sh["mid"]) > MID_OK:
        out.append(f"真ん中の高さが {nn(mid)} で、参考曲は {nn(sh['mid'])} です")
    for ja, ref, got in ((f"高い音（{sh['H_ja']} 以上）", sh["high"], sum(v for p, v in hist.items() if p >= sh["H"]) / T),
                         (f"低い音（{sh['L_ja']} 以下）", sh["low"], sum(v for p, v in hist.items() if p <= sh["L"]) / T)):
        if abs(got - ref) > slack:
            out.append(f"{ja}の割合が {got * 100:.0f}% で、参考曲は {ref * 100:.0f}% です")
    lo, hi = sh["lines"]
    for what, h in lines:
        m = mid_of(h)
        if not lo - line_slack <= m <= hi + line_slack:
            out.append(f"{what}の真ん中の高さが {nn(m)} で、参考曲は {nn(lo)}〜{nn(hi)} です")
    return out


def key_at(abc, name=None, nth=1):
    """楽譜の、その区切り（同じ種類の nth 番目）の歌のキー（途中でキーが変わる曲もある）"""
    key, cur, voice, seen = None, None, None, 0
    name = None if name is None else _norm(name)
    for l in abc.split("\n"):
        if l.startswith("% "):
            cur = _norm(l[2:])
            seen += cur == name
        elif l.startswith("V: "):
            voice = l[3:].split()[0]
        elif l.startswith("K:") and (key is None or voice == "Vocal"):
            key = l[2:].strip()
        if name is not None and cur == name and seen == nth and voice == "Vocal" and not re.match(r"[A-Z%]", l[:1] or "%"):
            break
    return key


def score_problems(abc, rng, sec=None):
    """書き終えた楽譜の 1 つの区切り（sec: 番号。なければ最後）が参考曲と違う所。比べられなければ None"""
    import abc_tools
    sc, secs = abc_tools.parse(abc), abc_edit.sections(abc)
    s = secs[-1] if sec is None else next(x for x in secs if x[0] == sec)
    sh = shape(rng, _norm(s[1]), key_at(abc, s[1], nth_of(secs, s[0])) or "C")
    if sh is None:
        return None
    q = [(float(t), float(d), p - 12) for t, p, d in sc.voices["Vocal"].notes]   # 楽譜は歌を 1 オクターブ上に書く
    a, b = float(s[3] * sc.bpm / 60), float(s[4] * sc.bpm / 60)
    lines, t, k = [], a, 1
    while t < b - 1e-6:
        h = hist_of(q, t, min(b, t + 4 * BLOCK))
        if sum(h.values()) * 60 / sc.bpm >= LINE_SEC:
            lines.append((f"{k}〜{k + BLOCK - 1} 小節目", h))
        t, k = t + 4 * BLOCK, k + BLOCK
    return problems(sh, hist_of(q, a, b), lines, SCORE)


def _norm(name):
    return re.sub(r"[\s_]+", "-", re.sub(r"[\s_-]*\d+$", "", str(name).strip().lower())).replace("prechorus", "pre-chorus")


def voice_problems(notes, rng, key, timing=None, abc=None, only=None, keys=None):
    """できた歌声 notes [(開始秒, 長さ, 高さ)] が参考曲と違う区切り（日本語の文）。空なら合格。
    timing: 歌詞の時間合わせ。どの音がどの行かは、楽譜の小節ではなく実際に歌った時刻で決める（行が次の区切りへはみ出すことがある）。
    なければ楽譜の区切りの時刻を使う。only: 見る区切りの番号（楽譜の中の番号）。keys: {区切り: キー}（途中でキーが変わる曲。pick で引く）"""
    parts, cur, nths = [], None, None   # [名前, [(行の言葉, 始まり, 終わり)], 番号]
    if timing and only is None:
        flat = []
        for l in timing:
            if l.get("tag"):
                cur = [_norm(l["tag"].strip("[]")), []]
                parts.append(cur)
            us = [u for u in l.get("units") or [] if u.get("t") is not None and str(u.get("text", "")).strip()]
            if us and cur:
                flat.append([cur, "".join(str(u["text"]) for u in l["units"]).strip(), float(us[0].get("st", us[0]["t"])), float(us[-1]["t"])])
        for x, y in zip(flat, flat[1:] + [None]):
            x[0][1].append((x[1], x[2], min(y[2] if y else 1e9, x[3] + 2.0)))   # 行の終わりの音は、次の行の頭か、最後の文字の 2 秒後まで
    elif abc:
        secs = abc_edit.sections(abc)
        parts = [[_norm(s[1]), [("", float(s[3]), float(s[4]))]] for s in secs if only is None or s[0] in only]
        nths = [nth_of(secs, s[0]) for s in secs if only is None or s[0] in only]
    out, total, seen = [], collections.Counter(p[0] for p in parts if p[1]), collections.Counter()
    for i_, (name, ls) in enumerate(parts):
        if not ls:
            continue
        seen[name] += 1
        nth = nths[i_] if nths else seen[name]
        if not wants(rng, name, nth):
            continue
        own_key = pick(keys, name, nth) or key
        sh = shape(rng, name, own_key)
        if sh is None:
            continue
        ja = (f"{seen[name]}番の" if total[name] > 1 else "") + NAME_JA.get(name, name)
        pcs = scale_pcs(own_key)
        own = [(t, d, snap(int(p), pcs)) for t, d, p in notes]   # 音の変わり目で拾った、キーにない間の高さは隣の音に数える（参考曲と同じ数え方）
        hs = [(w, hist_of(own, a, b)) for w, a, b in ls]
        whole = sum((h for _, h in hs), collections.Counter())
        if sum(whole.values()) < LINE_SEC:
            out.append(f"{ja}の歌の高さを測れず、参考曲と合っているか確かめられませんでした")
            continue
        bad = problems(sh, whole, [(f"「{w[:12]}{'…' if len(w) > 12 else ''}」", h) for w, h in hs if w and sum(h.values()) >= LINE_SEC], VOICE, VOICE_LINE)
        if bad:
            out.append(f"{ja}の歌の高さが、参考曲と合いませんでした（{bad[0]}）")
    return out


def shifted(hist, by):
    """修正の指示で上げ下げした目標（by: 区切り → 半音）"""
    return {n: {"hist": {str(int(p) + by(n)): v for p, v in r["hist"].items()}, "lines": [x + by(n) for x in r.get("lines") or []]} for n, r in (hist or {}).items()}


class Band:
    """楽譜を書かせる途中で、次に歌の音 p を書いてよいか。長さは 32 分音符の数で数える"""
    __slots__ = ("sh", "slack", "tot", "lo", "hi", "pos", "bt", "blo", "bhi", "cur")

    def __init__(self, sh):
        self.sh, self.slack = sh, max(.02, WRITE - .02 * again)
        self.tot = self.lo = self.hi = self.pos = self.bt = self.blo = self.bhi = 0
        self.cur = None

    def copy(self):
        c = Band.__new__(Band)
        for k in Band.__slots__:
            setattr(c, k, getattr(self, k))
        return c

    def allow(self, p):
        s = self.sh
        if p > s["top"]:
            return False
        low, high = p <= s["L"], p >= s["H"]
        g = max(2, GRACE - self.tot / 6)   # 書き始めの余裕は、書き進むほど減らす（残すと、短い区切りで割合が基準を超える）
        if high and self.hi + 2 > (s["high"] + self.slack) * self.tot + g or low and self.lo + 2 > (s["low"] + self.slack) * self.tot + g:
            return False
        need_low = self.lo < (s["low"] - self.slack) * self.tot - g
        need_high = self.hi < (s["high"] - self.slack) * self.tot - g
        if (need_low or need_high) and not (need_low and low or need_high and high):
            return False
        # この 2 小節の真ん中の高さ: 幅の外の音が、半分を超えないようにする（残りの長さが少ないほど、超えてよい分を減らす）
        room = min(8, max(0, 64 - self.pos) // 4)
        a, b = s["lines"]
        return not (p > b and self.bhi + 2 > self.bt - self.bhi + room or p < a and self.blo + 2 > self.bt - self.blo + room)

    def long_ok(self, p, n):
        """音 p を n の長さまで伸ばしてよいか。短い音（4 まで）は、書き始める時に allow で見ている"""
        if n <= 4:
            return True
        s, t = self.sh, self.tot + n
        g = max(2, GRACE - t / 6) + 2
        low, high = p <= s["L"], p >= s["H"]
        a, b = s["lines"]
        room = 4 + min(8, max(0, 64 - self.pos - n) // 4)
        return not (high and self.hi + n > (s["high"] + self.slack) * t + g or low and self.lo + n > (s["low"] + self.slack) * t + g
                    or not low and self.lo < (s["low"] - self.slack) * t - g or not high and self.hi < (s["high"] - self.slack) * t - g
                    or p > b and 2 * (self.bhi + n) > self.bt + n + room or p < a and 2 * (self.blo + n) > self.bt + n + room)

    def add(self, p, n):
        """音 p（休みは None）を n だけ書いた"""
        self.pos += n
        if p is None:
            return
        a, b = self.sh["lines"]
        self.tot += n
        self.bt += n
        self.lo += n * (p <= self.sh["L"])
        self.hi += n * (p >= self.sh["H"])
        self.blo += n * (p < a)
        self.bhi += n * (p > b)

    def bar(self, k):
        """k 小節目を書き終えた（区切りの頭から）"""
        if k % BLOCK == 0:
            self.pos = self.bt = self.blo = self.bhi = 0
