"""YuE2 が楽譜（ABC）を書く途中で、各小節の頭のコードを参考曲のコード進行に差し替える

YuE2 は楽譜をトークン（言葉のかけら）1 つずつ書く。歌のメロディの行（V: Vocal）で小節の頭に来たら、
YuE2 が音を書き始める直前に、決めたコード（例: "Db"）を差し込む。YuE2 が小節の頭で自分のコードを書き始めたら、その場で参考曲のコードに置き換える。
小節の途中のコードは YuE2 に任せる（2026-11-16: 「"」を選ばせない作りにすると、本物の YuE2 では楽譜が崩れた）。
歌のメロディは YuE2 が、差し込まれたコードに合わせて書く。

コード進行は ref_analyze.chord_plan（区切りの種類ごと・キーの何度）。それを指定のキーのコード名に直して使う。
楽譜の区切りの名前（% verse など）から、参考曲の区切りの種類（Aメロ など）を選ぶ。
2026-11-16: 参考曲の雰囲気を言葉（曲調の指示）だけで伝えても、コード進行は YuE2 が自分で選んでいたため。
"""
import re
import abc_tools

NOTE_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
DEG = {"I": 0, "bII": 1, "II": 2, "bIII": 3, "III": 4, "IV": 5, "#IV": 6, "V": 7, "bVI": 8, "VI": 9, "bVII": 10, "VII": 11}
ROOT = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8,
        "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
FLAT_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm"}
# YuE2 の楽譜の区切りの名前 → 参考曲の区切りの種類
SECTION = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "prechorus": "Bメロ", "chorus": "サビ",
           "bridge": "Cメロ", "outro": "アウトロ", "inst": "間奏", "instrumental": "間奏", "interlude": "間奏", "solo": "間奏",
           "break": "間奏", "post-chorus": "サビ", "hook": "サビ"}
NOTE_START = set("ABCDEFGabcdefgz^_=")


def chord_name(degree, ref_minor, key, scale):
    """キーの何度（参考曲のキーから。小文字は短三和音）→ 指定のキーでのコード名"""
    minor_chord = degree[-1].islower() if degree else False
    d = DEG.get(degree.upper().replace("B", "b", 1) if degree.upper().startswith("B") else degree.upper())
    if d is None:
        return None
    tonic = ROOT[key]
    target_minor = scale == "minor"
    # 参考曲と指定の長調・短調が違うときは、平行調でそろえる（参考曲が長調で指定が短調なら、指定の短調の平行長調を基準にする）
    if not ref_minor and target_minor:
        tonic = (tonic + 3) % 12
    elif ref_minor and not target_minor:
        tonic = (tonic + 9) % 12
    names = NOTE_FLAT if (key + ("m" if target_minor else "")) in FLAT_KEYS else NOTE_SHARP
    return names[(tonic + d) % 12] + ("m" if minor_chord else "")


def plan_names(plan, ref_minor, key, scale):
    """{区切りの種類: [コード名, ...]}"""
    out = {}
    for name, seq in plan.items():
        names = [chord_name(d, ref_minor, key, scale) for d in seq]
        names = [n for n in names if n]
        if names:
            out[name] = names
    return out


class ChordForcer:
    """YuE2 が出したトークンを見て、差し込むトークンを決める"""

    def __init__(self, tokenizer, plan, head_text=""):
        self.tok = tokenizer
        self.plan = plan            # {区切りの種類: [コード名, ...]}
        self.voice = None
        self.section = None
        self.bar = 0                # 区切りの中で、歌の行で何小節目か
        self.bar_start = False
        self.line = ""
        self.forced = []            # (区切り, 小節, コード)
        self.in_quote = False       # コード（"..."）の内側
        self._quote_ids = None
        for ch in head_text:
            self._char(ch)

    def quote_ids(self):
        """「"」を含むトークン（YuE2 が自分でコードを書くのに使う）"""
        if self._quote_ids is None:
            n = self.tok._enc.n_vocab
            self._quote_ids = [i for i in range(min(n, 151643)) if '"' in self.tok.decode([i])]
        return self._quote_ids

    def active(self):
        """今の区切りでコードを差し込むか（参考曲に同じ種類の区切りがあるときだけ）"""
        return self.voice == "Vocal" and self.section in self.plan

    def _char(self, ch):
        if ch == "\n":
            self.in_quote = False
            line = self.line.strip()
            m = re.match(r"^%\s*([A-Za-z-]+)", line)
            if m:
                key = m.group(1).lower()
                self.section = SECTION.get(key, SECTION.get(key.rstrip("s"), None))
                self.bar = 0
            v = re.match(r"^V:\s*(\w+)", line)
            if v:
                self.voice = v.group(1)
                self.bar_start = self.voice == "Vocal"
            else:
                self.bar_start = False
            self.line = ""
            return
        self.line += ch
        if self.voice == "Vocal" and ch == "|":
            self.bar_start = True

    def _next_chord(self):
        """この小節に入れるコード（区切りの頭からの小節の位置で選ぶ）。小節の頭は終わりにする"""
        seq = self.plan[self.section]
        c = seq[self.bar % len(seq)]
        self.forced.append((self.section, self.bar, c))
        self.bar += 1
        self.bar_start = False
        return c

    def feed(self, text):
        """YuE2 が出した文字列 text を受け取り、実際に楽譜に入れる文字列を返す（コードを差し込んだもの）"""
        out = ""
        for ch in text:
            if ch == '"':
                # 小節の頭で YuE2 がコードを書き始めたら（「|"」「"E」のまとまりなど）、その場で参考曲のコードを丸ごと書き、
                # YuE2 のコードの名前（このトークンの残り）は捨てる。YuE2 は閉じたコードの後から続けるので、次は音符を書く
                # （2026-11-16: 「"」を選ばせないと、YuE2 が「"」なしでコードの名前 Fm を書き、楽譜が崩れた）
                if self.bar_start and self.active() and not self.in_quote:
                    c = self._next_chord()
                    out += f'"{c}"'
                    for x in f'"{c}"':
                        self._char(x)
                    break
                self.in_quote = not self.in_quote
                out += ch
                self._char(ch)
                continue
            if self.in_quote:
                out += ch
                self._char(ch)
                continue
            if self.bar_start and ch in NOTE_START and not self.line.startswith(("V:", "%")):
                if self.active():
                    out += f'"{self._next_chord()}"'
                else:
                    self.bar += 1
                    self.bar_start = False
            out += ch
            self._char(ch)
        return out


def constrained_abc(pipe, request, head, plan, seed, log=print, mask=False):
    """head（楽譜の冒頭）に続けて YuE2 に楽譜を書かせる。歌の行の各小節の頭にコードを差し込む。(楽譜, かかった秒数, 差し込んだ数)"""
    import time
    import torch
    from yue2.modeling_yue2 import StaticKVCache
    from yue2.protocol import token_prefixes, ABC_END
    from yue2.sampling import distribution
    tok = pipe.tokenizer
    model = pipe._load_model()
    sampling = pipe.generation_config.abc
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    forcer = ChordForcer(tok, plan, head)
    quote = torch.tensor(forcer.quote_ids(), device=device)
    head_ids = tok.encode(head)
    prefix = token_prefixes(request, tok) + head_ids
    extra = 4000   # 差し込むトークンの分
    cfg = model.config
    cache = StaticKVCache(num_layers=cfg.num_hidden_layers, batch_size=1, num_kv_heads=cfg.num_key_value_heads,
                          max_seq_len=len(prefix) + sampling.max_tokens + extra, head_dim=cfg.head_dim, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    with torch.inference_mode():
        logits = model(torch.tensor([prefix], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
        text, history, step = head, [], 0
        while step < sampling.max_tokens:
            if mask and forcer.active() and forcer.bar_start and not forcer.in_quote:   # 小節の頭だけ、YuE2 自身のコードを書かせない（候補を絞り込む前に外す）
                logits = logits.clone()
                logits[..., quote] = -torch.inf
            scores = distribution(logits, sampling, history, step, "abc")
            next_id = torch.multinomial(scores.softmax(-1), 1, generator=gen)
            tid = int(next_id.item())
            step += 1
            if tid == ABC_END:
                break
            s = tok.decode([tid])
            out = forcer.feed(s)
            if not out:   # トークンがまるごと捨てられた（小節の頭の「"」だけ）: 何も渡さず、選び直す（「"」は選ばせない）
                continue
            ids = [tid] if out == s else tok.encode(out)
            for i in ids:
                history.append(i)
                logits = model(torch.tensor([[i]], device=device), past_key_values=cache, use_cache=True,
                               logits_to_keep=1).logits[:, -1, :]
            text += out
    log(f"楽譜にコードを差し込みました: {len(forcer.forced)}小節 / {time.time() - t0:.0f}秒")
    return text, time.time() - t0, len(forcer.forced)


TIED_END = re.compile(r"-(\s*)$")
REST_START = re.compile(r'^\s*(?:"[^"]*"\s*)*z')


def repair_ties(abc):
    """音をつなぐ記号（タイ「-」）の先が休符になっている所は、記号を外す（伸ばした音を小節の終わりで切るだけで、音楽的な害はない）。
    同じ声部（V: Vocal / V: Ins）の小節を、行をまたいで順に見る。(直した楽譜, 直した数)
    2026-11-16: コードを差し込んだ楽譜で、YuE2 がタイの次の小節を休符で始め、楽譜の確認で落ちた"""
    lines = abc.split("\n")
    voice, last = None, {}   # 声部ごとの、最後の小節の場所（行番号, 行の中の小節の番号）
    fixed = 0
    for li, line in enumerate(lines):
        v = re.match(r"^V:\s*(\w+)", line)
        if v:
            voice = v.group(1)
            continue
        if voice is None or not line.strip() or line.startswith(("%", "X:", "T:", "M:", "L:", "Q:", "K:")):
            continue
        bars = line.split("|")
        for bi, bar in enumerate(bars):
            if not bar.strip():
                continue
            if voice in last and REST_START.match(bar):
                pl, pb = last[voice]
                pbars = lines[pl].split("|")
                if TIED_END.search(pbars[pb]):
                    pbars[pb] = TIED_END.sub(r"\1", pbars[pb])
                    lines[pl] = "|".join(pbars)
                    fixed += 1
                    if pl == li:
                        bars = lines[li].split("|")
            last[voice] = (li, bi)
    return "\n".join(lines), fixed


def repair_bars(abc, bar_units=32):
    """歌の行・楽器の行の各小節で、音の長さの合計が 1 小節に合わない所を機械的に直す（L:1/32、4/4 拍子で 1 小節 = 32）。
    足りなければ最後に休符を足し、多すぎれば最後の音から縮める。(直した楽譜, 直した数)
    2026-11-16: コードを差し込むと、YuE2 が音の長さを数え間違えて楽譜が読めないことがあった"""
    import abc_tools
    sizes = sorted(abc_tools.DURATIONS, reverse=True)
    lines, voice, fixed = abc.split("\n"), None, 0

    def rests(n):
        out = ""
        for s in sizes:
            while n >= s:
                out += f"z{s}"
                n -= s
        return out

    for li, line in enumerate(lines):
        v = re.match(r"^V:\s*(\w+)", line)
        if v:
            voice = v.group(1)
            continue
        if voice is None or "|" not in line or line.startswith(("%", "X:", "T:", "M:", "L:", "Q:", "K:")):
            continue
        bars = line.split("|")
        for bi, bar in enumerate(bars):
            body = bar.strip()
            if not body or body.startswith("Z"):
                continue
            toks, total, ok = [], 0, True
            for m in abc_tools.TOKEN.finditer(body):
                toks.append(m)
                if m.group("note") is not None:
                    total += int(m.group("duration") or "1")
            if total == bar_units or total == 0:
                continue
            if total < bar_units:
                bars[bi] = bar.rstrip("-") + rests(bar_units - total)   # タイの先が休符にならないよう、タイも外す
            else:
                # 多すぎる: 後ろの音から、はみ出した分を削る（削った音は休符に置き換えない）
                over, keep = total - bar_units, body
                for m in reversed([t for t in toks if t.group("note") is not None]):
                    u = int(m.group("duration") or "1")
                    cut = min(u, over)
                    rest = u - cut
                    if rest and rest not in abc_tools.DURATIONS:
                        continue
                    new = "" if rest == 0 else m.group(0).replace(m.group("duration") or "", str(rest), 1) if m.group("duration") else m.group(0)
                    keep = keep[:m.start()] + new + keep[m.end():]
                    over -= cut
                    if over == 0:
                        break
                bars[bi] = keep
            fixed += 1
        lines[li] = "|".join(bars)
    return "\n".join(lines), fixed


# ---------------- 書き直す区切りを、基準の区切りと同じ「細かさ」で書かせる ----------------
# 2026-11-22: 「1 番の A メロも 2 番と同じ早口に」と頼んでも、YuE2 は同じ歌詞を 16 小節に広げて長い音で書き（12 回中 10 回）、
# ゆったりした歌になった。YuE2 には小節の数や速さを指定する入力がないため、楽譜を書いている途中に枠をはめる:
# 書き直す区切りの歌の行だけ、(1) 基準の区切りより長い音・長い休み・音をつなぐ記号（タイ）・小節まるごとの休みを書かせない
# （最後の小節は除く）、(2) 基準の区切りと同じ小節の数で区切りを終えさせる。音の高さとリズムの組み立ては YuE2 が選ぶ
BAR_UNITS = 32   # L:1/32・4/4 拍子の 1 小節
NOTE_TOKEN = re.compile(r'"[^"]*"|([_^=]*)([A-Ga-gzZ])([,\']*)(\d*)(/\d*)?(-?)')


def section_shape(abc_text, idx_lines):
    """区切りの歌の行（文字列のリスト）から、枠の数字を取る: {"bars", "note_max", "rest_max"}（最後の小節は除いて数える）"""
    bars_all, notes, rests = [], [], []
    for ln in idx_lines:
        bars_all += [b for b in ln.split("|") if b.strip()]
    for b in bars_all[:-1]:
        for m in NOTE_TOKEN.finditer(b):
            if m.group(2) is None:
                continue
            d = int(m.group(4) or 1)
            if m.group(5):
                d = max(1, d // max(1, int(m.group(5)[1:] or 2)))
            (rests if m.group(2) in "zZ" else notes).append(d)
    return {"bars": len(bars_all), "note_max": max(notes) if notes else 8, "rest_max": max(rests) if rests else 8}


def _chord_prefix(q):
    """q が、楽譜の確認（abc_tools.CHORD）で認められるコード名の書きかけか"""
    m = re.match(r"^[A-G](bb|##|b|#)?", q)
    if not m:
        return q == ""
    rest = q[m.end():]
    if "/" in rest:
        qual, bass = rest.split("/", 1)
        return qual in abc_tools.QUALITIES and bool(re.fullmatch(r"([A-G](bb|##|b|#)?)?", bass))
    return any(x.startswith(rest) for x in abc_tools.QUALITIES)


def _ins_bars(line):
    """伴奏の行の小節の数（「Z4」は 4 小節と数える。YuE2 の楽譜の決まりと同じ数え方）"""
    n = 0
    for bar in line.rstrip("|").split("|") if line.endswith("|") else line.split("|")[:-1]:
        m = re.fullmatch(r"\s*Z([2-4])?\s*", bar)
        n += int(m.group(1) or 1) if m else 1
    return n


class SectionLimiter:
    """YuE2 が出した文字を順に見て、書き直す区切りで枠や楽譜の決まりを外れる文字を見つける。
    楽譜の決まりは abc_tools.parse（アプリが楽譜を使う前の確認）と同じ: 使える長さ・コードの書き方・1 行 4 小節まで・
    歌の行の次に同じ小節の数の伴奏の行・小節の長さぴったり"""

    def __init__(self, head_text, shape, next_mark):
        self.shape, self.next_mark = shape, next_mark
        self.voice, self.line, self.bars, self.ins_done = None, "", 0, False
        self.expect, self.next_head, self.need_ins = None, None, None
        self.n_low = self.n_mid = self.n_high = 0   # 書き直す区切りで書いた歌の音の数（真ん中の高さより低い・近い・高い）
        self._reset_line()
        self.started, self.band = False, None
        for ch in head_text:
            self._char(ch)
        self.started = True
        if shape.get("pitch"):   # 参考曲の音の内訳（pitch_range.shape）
            import pitch_range
            self.band = pitch_range.Band(shape["pitch"])

    def _reset_line(self):
        self.local = {}   # 小節の中の臨時記号（文字 → 半音）
        self.note_letter, self.note_acc, self.note_oct = "", "", 0
        self.units, self.line_bars = 0, 0
        self.bar_n = 0   # この小節に書いた歌の音の数（休みは数えない）
        self.in_quote, self.quote = False, ""
        self.cur_open, self.cur_rest, self.digits, self.acc = False, False, "", ""
        self.zrest = None   # 伴奏の行の「Z」「Z4」（小節まるごとの休み）を書いている途中なら、その数字の文字列

    def _note_pitch(self, extra_oct=0):
        """書いている音の実際の歌の高さ（MIDI）。調号・小節の中の臨時記号・オクターブの記号を数える。楽譜は歌を 1 オクターブ上に書く"""
        import abc_edit
        L = self.note_letter.upper()
        if self.note_acc:
            alt = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}.get(self.note_acc, 0)
        else:
            alt = self.local.get(L, abc_edit.keysig(self.shape.get("key") or "C")[L])
        return 60 + abc_edit.NATURAL[L] + (12 if self.note_letter.islower() else 0) + 12 * (self.note_oct + extra_oct) + alt - 12

    def _pitch_ok(self, p):
        lo, hi = self.shape.get("pitch_lo"), self.shape.get("pitch_hi")
        return (lo is None or p >= lo) and (hi is None or p <= hi)

    def _center_ok(self, p):
        """真ん中の高さ（音の高さの真ん中の値）を、参考曲の真ん中 ±2 半音に収める（判定と同じ基準）。
        2026-11-23: 音域の枠だけでは、YuE2 は歌い出し（レ#）の近くの低い音ばかり使い、真ん中が 3 半音低いまま外れた。
        低い音（真ん中 -2 より下）が、ほかの音より多くならないようにする（高い側も同じ）。音を書き始めた時点で確かめる
        （書き終えた時点で確かめると、もう書いた音は直せず、次の音を全部はじいて行き止まりになった）"""
        c = self.shape.get("center")
        if c is None or not self.started or getattr(self, "relax_center", False) or not self.vocal():
            return True
        if self.band:
            return self.band.allow(p)
        tol = self.shape.get("center_tol", 2)
        total = self.n_low + self.n_mid + self.n_high
        if total < 2:
            return True
        if p < c - tol:
            return self.n_low + 1 <= self.n_mid + self.n_high
        if p > c + tol:
            return self.n_high + 1 <= self.n_mid + self.n_low
        return True

    def _pitch_reachable(self):
        """書いている音が、このあとオクターブの記号を足せば枠に入るか（記号をまだ書いていない音だけ）"""
        if not self.vocal() or self.cur_rest or not self.note_letter:
            return True
        if self._pitch_ok(self._note_pitch()) and self._center_ok(self._note_pitch()):
            return True
        return False   # 書いた時点で枠の中の音だけ（オクターブの記号で後から直す前提にすると、続きが書けずに行き止まりになることがある）

    def copy(self):
        c = SectionLimiter.__new__(SectionLimiter)
        c.__dict__.update(self.__dict__)
        c.band = self.band.copy() if self.band else None
        return c

    def vocal(self):
        return self.voice == "Vocal"

    def _dmax(self):
        v = self.shape.get("rest_max") if self.cur_rest else self.shape.get("note_max")
        return BAR_UNITS * 2 if v is None else v

    def _room_ok(self, d, counts_note):
        """1 小節あたりの音の数の下限（shape["bar_notes"][0]）を、この長さ d の音（または休み）のあとでも満たせるか。
        残りの長さに、足りない数の音（1 つ最短 1）が入るか。最後の小節は見ない（伸ばして終われるように）"""
        bn = self.shape.get("bar_notes")
        if not bn or not self.vocal() or not self.started or self.last_bar():
            return True
        need = bn[0] - (self.bar_n + (1 if counts_note else 0))
        return need <= 0 or BAR_UNITS - (self.units + d) >= need

    def last_bar(self):
        return self.bars >= self.shape["bars"] - 1

    def full(self):
        """これ以上、この小節（行）に音を書けないか"""
        if self.voice == "Ins" and self.started and self.need_ins is not None and self.line_bars >= self.need_ins:
            return True   # 伴奏の行は、歌の行と同じ小節の数まで
        return self.units >= BAR_UNITS or self.line_bars >= 4 or (self.vocal() and self.bars >= self.shape["bars"])

    def _close_note(self):
        if not self.cur_open:
            return True
        self.cur_open = False
        d = int(self.digits or 1)
        self.digits = ""
        if d not in abc_tools.DURATIONS:
            return False
        if not self._room_ok(d, not self.cur_rest):
            return False   # この長さだと、この小節に必要な数の音が入らない（ゆったりしすぎ）
        self.units += d
        if self.units > BAR_UNITS:
            return False
        if self.vocal() and self.started and self.band and (self.cur_rest or self.note_letter):
            self.band.add(None if self.cur_rest else self._note_pitch(), d)
        if self.vocal() and not self.cur_rest:
            self.bar_n += 1
        if self.vocal() and not self.cur_rest and self.note_letter:
            p_ = self._note_pitch()
            if not self._pitch_ok(p_):
                return False
            c = self.shape.get("center")
            if c is not None and self.started:
                # 書き終えた音を、真ん中の高さより低い・近い・高いに分けて数える（はじくかどうかは、書き始めた時点で決める）
                tol = self.shape.get("center_tol", 2)
                if p_ < c - tol:
                    self.n_low += 1
                elif p_ > c + tol:
                    self.n_high += 1
                else:
                    self.n_mid += 1
            if self.note_acc:
                self.local[self.note_letter.upper()] = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}.get(self.note_acc, 0)
        if self.vocal() and not self.last_bar():
            return d <= self._dmax()
        return True

    def _newline(self):
        ok = self._close_note()
        line = self.line.strip()
        is_head = line.startswith(("V:", "%"))
        if self.started:
            if not line:
                ok = False   # 空の行を書かない
            elif line.startswith("V") and line not in ("V: Vocal", "V: Ins"):
                ok = False   # 見出しを書きかけで改行しない
            elif not is_head and (self.in_quote or self.acc or self.zrest is not None or self.units != 0 or not self.line.endswith("|")):
                ok = False   # 音の行は、小節を閉じた所でだけ改行する
            elif not is_head and self.voice == "Ins" and self.need_ins is not None and _ins_bars(line) != self.need_ins:
                ok = False   # 伴奏の行は、直前の歌の行と同じ小節の数
        if line.startswith("%"):
            self.bars, self.ins_done = 0, False
        v = re.match(r"^V:\s*(\w+)", line)
        if v:
            self.voice = v.group(1)
        elif self.voice == "Ins" and self.bars >= self.shape["bars"] and line:
            self.ins_done = True
        if not is_head and self.voice == "Vocal":
            self.need_ins = self.line_bars
        self.expect = "header" if (line.startswith("%") or not is_head) else "music"
        self.next_head = None if is_head else ("V: Ins" if self.voice == "Vocal" else "V: Vocal")
        self.line = ""
        self._reset_line()
        return ok

    def _char(self, ch):
        """1 文字進める。枠や楽譜の決まりを外れたら False"""
        if ch == "\n":
            return self._newline()
        if self.started and self.line == "":
            if ch == "%":
                return False   # 次の区切りの見出しは、こちらで書き足す
            if self.expect == "header" and ch != "V":
                return False
            if self.expect == "music" and ch == "V":
                return False
        self.line += ch
        if self.line.startswith("%"):
            return True
        if self.line.startswith("V"):
            if not self.started:
                return True
            if self.next_head:
                return self.next_head.startswith(self.line)
            return "V: Vocal".startswith(self.line) or "V: Ins".startswith(self.line)
        if self.voice not in ("Vocal", "Ins"):
            return True
        return self._music(ch)

    def _music(self, ch):
        # コード（"Db" など）: 歌の行の小節の頭だけ
        if self.in_quote:
            if ch == '"':
                self.in_quote = False
                return bool(abc_tools.CHORD.fullmatch(self.quote))
            self.quote += ch
            return _chord_prefix(self.quote)   # アプリの楽譜の確認と同じコード名の、書きかけだけ（2026-11-23: 正しくない文字を書かせて閉じられなくなった）
        # 伴奏の行の「Z」「Z4」
        if self.zrest is not None:
            if ch in "234" and self.zrest == "":
                lim_n = self.need_ins if (self.voice == "Ins" and self.need_ins is not None) else 4
                if self.line_bars + int(ch) > min(4, lim_n):
                    return False   # 伴奏の行は、歌の行と同じ小節の数まで
                self.zrest = ch
                return True
            if ch != "|":
                return False
            n = int(self.zrest or 1)
            self.zrest = None
            self.units = BAR_UNITS
            self.line_bars += n - 1
        if ch == '"':
            ok = self._close_note()
            self.in_quote, self.quote = True, ""
            return ok and self.vocal() and self.units == 0 and not self.full() and not self.line[:-1].endswith('"')   # コード名を続けて 2 つ書かせない（コード名だけを並べ続けて、書き終わらないことがあった。2027-01-01）
        if self.cur_open and ch.isdigit():
            if not self.digits and self.vocal() and not self.cur_rest and self.note_letter and not self._pitch_ok(self._note_pitch()):
                return False   # 高さが枠の外のまま、長さを書かない
            self.digits += ch
            if not any(str(x).startswith(self.digits) for x in abc_tools.DURATIONS):
                return False   # 使えない長さ（5 など）
            v = int(self.digits)
            if self.band and self.vocal() and not self.cur_rest and not getattr(self, "relax_center", False) and not self.band.long_ok(self._note_pitch(), v):
                return False   # 伸ばすと、参考曲の低い音・高い音の割合から外れる
            if self.units + v > BAR_UNITS and not any(str(x).startswith(self.digits) and x <= BAR_UNITS - self.units for x in abc_tools.DURATIONS):
                return False
            if self.vocal() and not self.last_bar() and v > self._dmax() \
                    and not any(str(x).startswith(self.digits) and x <= self._dmax() for x in abc_tools.DURATIONS):
                return False
            if not self._room_ok(v, not self.cur_rest) and not any(
                    str(x).startswith(self.digits) and self._room_ok(x, not self.cur_rest) for x in abc_tools.DURATIONS if x != v):
                return False   # この長さ（とその続き）では、この小節に必要な数の音が入らない
            return True
        if self.cur_open and ch in ",'":
            if self.digits or self.cur_rest or len(re.search(r"[,']*$", self.line[:-1]).group(0)) >= 2:
                return False   # オクターブの記号は長さの数字より前・休みには付けない・2 つまで
            self.note_oct += 1 if ch == "'" else -1
            if not self.vocal() or not self.note_letter:
                return True
            return self._pitch_ok(self._note_pitch()) and self._center_ok(self._note_pitch())   # 記号を付けても枠の中のときだけ
        if self.acc:
            if ch in "^_" and self.acc == ch:
                self.acc += ch
                return True
            if ch not in "ABCDEFGabcdefg":
                return False
        was_note = self.cur_open and not self.cur_rest
        ok = self._close_note()
        if ch == "|":
            if self.units != BAR_UNITS:
                return False   # 小節の長さがぴったりになるまで区切らない
            bn = self.shape.get("bar_notes")
            if bn and self.vocal() and self.started and not self.last_bar() and self.bar_n < bn[0]:
                return False   # この小節の音が少なすぎる（ゆったりしすぎ）
            self.units = 0
            self.bar_n = 0
            self.local = {}
            self.line_bars += 1
            if self.vocal():
                self.bars += 1
                if self.started and self.band:
                    self.band.bar(self.bars)
                if self.bars > self.shape["bars"]:
                    return False
            elif self.need_ins is not None and self.line_bars > self.need_ins:
                return False
            return ok and self.line_bars <= 4
        if ch == "-":
            return False   # 書き直す区切りでは、音をつなぐ記号（タイ）を使わない（長くしない・次の区切りや休みにつながって楽譜が壊れるのを防ぐ）
        if ch == "Z":
            if self.vocal() and not self.last_bar():
                return False   # 小節まるごとの休みを書かない
            if self.units != 0 or self.full():
                return False
            self.zrest = ""
            return ok
        if ch in "ABCDEFGabcdefgz":
            if self.full():
                return False   # 小節（行）がいっぱいなら、先に「|」
            if ch == "z" and self.acc:
                return False
            bn = self.shape.get("bar_notes")
            if ch != "z" and bn and self.vocal() and self.started and not self.last_bar() and self.bar_n >= bn[1]:
                return False   # この小節の音が多すぎる（速すぎ）。先に「|」
            self.note_letter, self.note_acc, self.note_oct = ("" if ch == "z" else ch), self.acc, 0
            self.cur_open, self.cur_rest, self.digits, self.acc = True, ch == "z", "", ""
            return ok and self._pitch_reachable() and self._room_ok(1, ch != "z")
        if ch in "^_=":
            if self.full():
                return False
            bn = self.shape.get("bar_notes")
            if bn and self.vocal() and self.started and not self.last_bar() and self.bar_n >= bn[1]:
                return False   # この小節にもう音を書けないのに、臨時記号だけ書かない（行き止まりになる）
            if not self._room_ok(1, True):
                return False
            self.acc = ch
            return ok
        if ch == " ":
            return ok and self.units > 0 and self.units < BAR_UNITS   # 空白は小節の途中だけ（「|」の後ろに空白があると、行の終わりと認められない）
        return False   # 楽譜の記号でない文字

    def allows(self, text, relax=False):
        c = self.copy()
        c.relax_center = relax   # True: 真ん中の高さの枠だけ外して確かめる（続きが書けずに止まるのを防ぐ）
        return all(c._char(ch) for ch in text)

    def feed(self, text):
        for ch in text:
            self._char(ch)

    def forced(self):
        """今、こちらから書き足す文字（なければ None）: 歌の行が決めた小節（または 4 小節）に達したら改行、伴奏の行まで終わったら次の区切りの見出し"""
        if self.vocal() and self.line and not self.line.startswith(("V", "%")) and self.units == 0 and not self.in_quote \
                and self.line.endswith("|") and (self.bars >= self.shape["bars"] or self.line_bars >= 4):
            return "\n"
        if self.ins_done:
            return f"% {self.next_mark}\n" if self.next_mark else None
        return None


def limited_abc(pipe, request, head, shape, next_mark, seed, log=print):
    """head に続けて、書き直す区切りだけを枠の中で YuE2 に書かせる。次の区切りの見出しを書き足したら止める。(楽譜, 秒, 選び直した数)"""
    import time
    import torch
    from yue2.modeling_yue2 import StaticKVCache
    from yue2.protocol import token_prefixes, ABC_END
    from yue2.sampling import distribution
    tok = pipe.tokenizer
    model = pipe._load_model()
    sampling = pipe.generation_config.abc
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    lim = SectionLimiter(head, shape, next_mark)
    prefix = token_prefixes(request, tok) + tok.encode(head)
    cfg = model.config
    cache = StaticKVCache(num_layers=cfg.num_hidden_layers, batch_size=1, num_kv_heads=cfg.num_key_value_heads,
                          max_seq_len=len(prefix) + sampling.max_tokens + 200, head_dim=cfg.head_dim, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, rejected = time.time(), 0
    with torch.inference_mode():
        logits = model(torch.tensor([prefix], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
        text, history, step = head, [], 0
        s_fed = False   # 真ん中の高さの枠を外して選んだ文字は、選んだ所で読み込み済み
        while step < sampling.max_tokens:
            f = lim.forced()
            if f is not None:
                ids, s = tok.encode(f), f
                if f.startswith("%"):
                    text += f
                    break
            else:
                raw = logits.reshape(-1).float().clone()   # 絞り込む前の、YuE2 の全部の候補の点数
                scores = distribution(logits, sampling, history, step, "abc").clone()
                s = None
                for _ in range(50):   # 枠を外れる候補は外して、YuE2 の確率どおりに選び直す
                    # 2026-11-22: YuE2 は候補を上位だけに絞ってから選ぶ。絞った候補を全部外すと、選べるものがなくなり
                    # GPU の計算がエラーで止まった（device-side assert）。残りがなければ、下の「確率の高い順」に切り替える
                    if not torch.isfinite(scores).any():
                        break
                    tid = int(torch.multinomial(scores.softmax(-1), 1, generator=gen).item())
                    if tid == ABC_END:   # 区切りを書き終えるまでは、楽譜を終わらせない（選び直す）
                        scores[..., tid] = -torch.inf
                        rejected += 1
                        continue
                    cand = tok.decode([tid])
                    if lim.allows(cand):
                        s = cand
                        break
                    scores[..., tid] = -torch.inf
                    rejected += 1
                if s is None:
                    # 50 回続けて外れたら、確率の高い順に調べて、枠に合う一番上の候補を使う（止まらないように）。
                    # それでもなければ、真ん中の高さの枠だけ外して探す（ほかの枠と楽譜の決まりは守る。2026-11-23）
                    order = torch.argsort(raw, descending=True)   # 絞り込む前の全部の候補から
                    for relax in (False, True):
                        for t_ in order[:20000].tolist():
                            if t_ == ABC_END:
                                continue
                            cand = tok.decode([t_])
                            if cand and lim.allows(cand, relax):
                                tid, s = t_, cand
                                break
                        if s is not None:
                            if relax:
                                lim.relax_center = True
                                lim.feed(s)
                                lim.relax_center = False
                                s_fed = True
                            break
                if s is None or s == "":
                    log("枠の中で書ける続きが見つからず、途中で止まりました")
                    break
                ids = [tid]
            step += 1
            if not s_fed:
                lim.feed(s)
            s_fed = False
            for i in ids:
                history.append(i)
                logits = model(torch.tensor([[i]], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
            text += s
    log(f"枠の中で書かせました: {shape} / 枠を外れて選び直した数 {rejected} / {time.time() - t0:.0f}秒")
    return text, time.time() - t0, rejected


# ---------------- 新しく作る曲の楽譜を、区切りごとの高さの枠の中で書かせる ----------------
# 2026-12-04 ユーザー「枠をはめる作りも実装して」: YuE2 が楽譜を 1 文字ずつ書く途中で、参考曲がある区切り（A メロ・サビなど）の歌の音が
# 目標の高さから外れる候補を選ばせない（書き終えた楽譜をアプリが直すのではない）。枠は区切りの書き直し（SectionLimiter）と同じ基準:
#   - 音の高さ: 参考曲の最低音 -2 半音 〜 その区切りの真ん中 +5 半音
#   - 真ん中の高さ: その区切りの真ん中 ±2 半音より低い音（高い音）が、ほかの音より多くならない
# リズム・小節の数・メロディーの形は YuE2 が選ぶ。参考曲にない区切り（イントロなど）と伴奏の行には枠をかけない
class TieRules:
    """音をつなぐ記号（-）の決まり: つないだ次は、同じ高さの音でなければならない（休み・別の高さは、読めない楽譜になる）。
    YuE2 が楽譜を書く途中で、決まりを破る候補を選ばせないために使う（2026-12-31: この崩れで、作り直しが 5 回続けて止まった）"""
    ALT = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}

    def __init__(self):
        self.sig, self.pend, self.voice = {}, {}, None
        self._line()

    def _line(self):
        self.line, self.quote, self.local, self.last = "", None, {}, None
        self._note()

    def _note(self):
        self.acc, self.letter, self.marks, self.open = "", "", 0, False

    def copy(self):
        c = TieRules.__new__(TieRules)
        c.__dict__.update(self.__dict__)
        c.sig, c.pend, c.local = dict(self.sig), dict(self.pend), dict(self.local)
        return c

    def _written(self):
        import abc_edit
        return 60 + abc_edit.NATURAL[self.letter.upper()] + (12 if self.letter.islower() else 0) + 12 * self.marks

    def _pitch(self):
        L, w = self.letter.upper(), self._written()
        if self.acc:
            return w + self.ALT.get(self.acc, 0)
        old = self.pend.get(self.voice)
        if old and old[1] == w:
            return old[0]
        return w + self.local.get(L, self.sig.get(self.voice, self.sig.get(None, {})).get(L, 0))

    def _mark_done(self):
        """高さが決まった所（長さ・つなぐ記号・次の音の手前）で確かめる"""
        if not self.open:
            return True
        self.open = False
        p, old = self._pitch(), self.pend.get(self.voice)
        if self.acc:
            self.local[self.letter.upper()] = self.ALT.get(self.acc, 0)
        self.last = (p, self._written())
        self.pend[self.voice] = None
        return not old or old[0] == p

    def feed(self, ch):
        import abc_edit
        if ch == "\n":
            ok, line = self._mark_done(), self.line.strip()
            m = re.match(r"^V:\s*(\w+)", line)
            if m and " clef=" not in line:
                self.voice = m.group(1)
            if line.startswith("K:"):
                try:
                    sig = abc_edit.keysig(line[2:].strip())
                    if self.voice is None:
                        self.sig = {None: sig}
                    else:
                        self.sig[self.voice] = sig
                except Exception:  # noqa: BLE001  読めないキーは、書き終わってから確かめる
                    pass
            self._line()
            return ok
        self.line += ch
        if self.voice is None or self.line[0] in "VKMXTLQ%":
            return True
        if self.quote:
            self.quote += ch
            if ch == self.quote_end:
                if ch == "]" and self.quote.startswith("[K:"):
                    try:
                        self.sig[self.voice], self.local = abc_edit.keysig(self.quote[3:-1].strip()), {}
                    except Exception:  # noqa: BLE001
                        pass
                self.quote = None
            return True
        if ch in '"[':
            ok = self._mark_done()
            self.quote, self.quote_end = ch, '"' if ch == '"' else "]"
            return ok
        if ch in "_^=":
            ok = self._mark_done()
            self.acc = (self.acc if not self.letter else "") + ch
            self.letter = ""
            return ok
        if ch in "ABCDEFGabcdefg":
            ok = self._mark_done()
            self.acc = self.acc if not self.letter else ""
            self.letter, self.marks, self.open = ch, 0, True
            old = self.pend.get(self.voice)
            # 文字だけで外れが決まるのは、音の名前が違うとき（オクターブは、あとの記号で決まる）
            if not old or not ok:
                return ok
            if not self.acc and (old[1] - self._written()) % 12 == 0:   # 臨時記号なしで同じ文字なら、つないだ音の高さを引き継ぐ
                return True
            return (old[0] - self._pitch()) % 12 == 0
        if ch in ",'":
            if not self.open:   # オクターブの記号は、音の文字のすぐあとにだけ書ける（音のない所では高さが決まらず、KeyError: '' で止まっていた。2027-01-01）
                return False
            self.marks += 1 if ch == "'" else -1
            old = self.pend.get(self.voice)
            # つないだ音のオクターブを通り過ぎたら、あとの記号では戻れない
            return not old or (self._pitch() <= old[0] if ch == "'" else self._pitch() >= old[0])
        ok = self._mark_done()
        if ch in "zZ":
            self.last, self.letter, self.acc = None, "", ""
            return ok and not self.pend.get(self.voice)
        if ch == "-":
            if self.last is None:
                return False
            self.pend[self.voice] = self.last
        elif ch == "|":
            self.local, self.last = {}, None
        return ok

    def can_end(self):
        c = self.copy()
        return c._mark_done() and not any(c.pend.values())


class PitchLimiter:
    def __init__(self, head_text, targets, floor, tol=2, rng=None):
        import abc_edit
        self.rng = rng            # 参考曲の音の内訳（pitch_range.shape）。あれば、真ん中だけでなく低い音・高い音の割合と 2 小節ごとの高さも守らせる
        self.band, self.bars, self.cur, self.num, self.tied = None, 0, None, "", False   # cur: 長さを書いている途中の音（(高さ,)。休みは (None,)）
        self.rules = TieRules()
        self.targets, self.floor, self.tol = targets or {}, floor, tol
        m = re.search(r"^K:\s*(\S+)", head_text, re.M)
        self.key = m.group(1) if m else "C"
        self.sig = abc_edit.keysig(self.key)
        self.section, self.voice, self.line = None, None, ""
        self.on, self.nth = True, {}   # on: 今の区切りの高さを参考曲に合わせるか（pitch_range.wants）、nth: 区切りの種類ごとに何番目まで来たか
        self.counts = [0, 0, 0]   # 今の区切りで書いた歌の音（真ん中より低い・近い・高い）
        self.relax = False
        self._reset_note()
        self.local = {}
        for ch in head_text:
            self.feed(ch)

    def _reset_note(self):
        self.in_quote, self.acc, self.letter, self.marks = False, "", "", 0
        self.held = False   # 今の音が、前の音をつないで（-）のばしているだけか

    def copy(self):
        c = PitchLimiter.__new__(PitchLimiter)
        c.__dict__.update(self.__dict__)
        c.counts = list(self.counts)
        c.local = dict(self.local)
        c.nth = dict(self.nth)
        c.rules = self.rules.copy()
        c.band = self.band.copy() if self.band else None
        return c

    def _active(self):
        return self.voice == "Vocal" and self.on and self.section in self.targets and not self.line.startswith(("V", "%", "K", "M"))

    def _pitch(self):
        import abc_edit
        L = self.letter.upper()
        if self.acc:
            alt = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}.get(self.acc, 0)
        else:
            alt = self.local.get(L, self.sig[L])
        return 60 + abc_edit.NATURAL[L] + (12 if self.letter.islower() else 0) + 12 * self.marks + alt - 12   # 楽譜は歌を 1 オクターブ上に書く

    def _ok(self, p):
        if self.held:   # のばしているだけの音は新しい音ではない（高さは TieRules が前の音と同じに限る）。ここで禁じると、書ける続きが 1 つもなくなる（2027-01-01）
            return True
        c = self.targets[self.section]
        if self.floor is not None and p < self.floor - 2:
            return False
        if self.band:
            return p <= self.band.sh["top"] if self.relax else self.band.allow(p)
        if p > c + 5:
            return False
        if self.relax:
            return True
        lo, mid, hi = self.counts
        if lo + mid + hi < 2:
            return True
        if p < c - self.tol:
            return lo + 1 <= mid + hi
        if p > c + self.tol:
            return hi + 1 <= mid + lo
        return True

    def _close(self):
        """書いていた音を確定して数える"""
        if self.letter and self._active():
            p = self._pitch()
            c = self.targets[self.section]
            if not self.held:
                self.counts[0 if p < c - self.tol else 2 if p > c + self.tol else 1] += 1
            self._length()
            self.cur, self.tied = (p,), self.held   # tied: つないでのばしているだけの音（行き止まりにしないよう、長さでは外さない）
            if self.acc:
                self.local[self.letter.upper()] = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}.get(self.acc, 0)
        self.acc, self.letter, self.marks, self.held = "", "", 0, False

    def _length(self):
        """長さまで書き終えた音・休みを、内訳に足す"""
        if self.cur and self.band:
            self.band.add(self.cur[0], int(self.num or 1))
        self.cur, self.num = None, ""

    def _new_section(self):
        import pitch_range
        self.bars = 0
        sh = pitch_range.shape(self.rng, self.section, self.key) if self.on and self.section in self.targets else None
        self.band = pitch_range.Band(sh) if sh else None

    def feed(self, s):
        """文字列を順に読む。枠を外れる文字があれば False（途中まで読んだ状態は壊れるので、確かめるときは allows を使う）"""
        for ch in s:
            if not self.rules.feed(ch):
                return False
            if ch == "\n":
                self._close()
                self._length()
                line = self.line.strip()
                if line.startswith("K:") and self.voice in (None, "Vocal"):   # 区切りの途中でキーが変わったら、そのキーで高さを数える
                    try:
                        import abc_edit
                        self.sig = abc_edit.keysig(line[2:].strip())
                        if self.key != line[2:].strip():
                            self.key = line[2:].strip()
                            if self.band and not self.band.tot:
                                self._new_section()
                    except Exception:  # noqa: BLE001
                        pass
                if line.startswith("%"):
                    self.section = line[1:].strip().split()[0] if line[1:].strip() else None
                    self.counts = [0, 0, 0]
                    import pitch_range
                    self.nth[self.section] = self.nth.get(self.section, 0) + 1
                    self.on = pitch_range.wants(self.rng, self.section or "", self.nth[self.section])
                    self._new_section()
                v = re.match(r"^V:\s*(\w+)", line)
                if v:
                    self.voice = v.group(1)
                self.line = ""
                self.local = {}
                self.in_quote = False
                continue
            self.line += ch
            if not self._active():
                continue
            if self.in_quote:
                if ch == '"':
                    self.in_quote = False
                continue
            if ch.isdigit() and (self.letter or self.cur):
                self._close()
                self.num += ch
                if self.band and self.cur and self.cur[0] is not None and not self.relax and not self.tied and not self.band.long_ok(self.cur[0], int(self.num)):
                    return False
                continue
            if ch == '"':
                self._close()
                self._length()
                self.in_quote = True
            elif ch in "_^=":
                if self.letter:
                    self._close()
                self._length()
                self.acc += ch
            elif ch in "ABCDEFGabcdefg":
                self._close_keep_acc()
                self._length()
                self.letter = ch
                self.held = bool(self.rules.pend.get(self.rules.voice))
                if not self._ok(self._pitch()):
                    return False
            elif ch in ",'":
                if self.letter:
                    self.marks += 1 if ch == "'" else -1
                    if not self._ok(self._pitch()):
                        return False
            else:
                self._close()
                self._length()
                if ch in "zZ":
                    self.cur = (None,)
                elif ch == "|":
                    self.local = {}
                    self.bars += 1
                    if self.band:
                        self.band.bar(self.bars)
        return True

    def _close_keep_acc(self):
        acc = self.acc if not self.letter else ""
        self._close()
        self.acc = acc

    def allows(self, s):
        return self.copy().feed(s)


def goes_on(c, s, lim, ok):
    """この候補を書いたあと、続きに書ける音が 1 つでもあるか。ないのに書かせると、次に進めなくなる（2027-01-01）。
    確かめるのは、次に来るものが決まっている 2 つの場面だけ: 半音の記号（_ ^ =）のあと（音の文字）と、つなぐ記号（-）のあと（同じ高さの音）。
    c は YuE2 の書いた文字、s は決まりの確かめに渡す文字（キーの行を入れたあと）"""
    if not s:
        return True
    if s[-1] in "_^=":
        return any(ok(c + d + x) and lim.allows(s + d + x) for d in (("", s[-1]) if s[-1] != "=" else ("",)) for x in "ABCDEFGabcdefg")
    after = lim.copy()
    after.feed(s)
    r = after.rules
    if not r.pend.get(r.voice) or r.open or r.acc and not r.letter or r.line[:1] in tuple("VKMXTLQ%"):   # つないでいる途中ではないか、のばす音を書き始めたあと
        return True
    if r.quote:   # コード名を書いている途中。音の決まりには関わらないので、コード名の手前で確かめる
        k = len(r.quote)
        if k > min(len(c), len(s)) or not c[:-k]:
            return True
        c, s = c[:-k], s[:-k]
    heads = ["", "|"]   # 同じ小節の続きか、次の小節の頭
    if not r.quote:
        heads += ["|\nV: Vocal\n", "\nV: Vocal\n"]   # 行の終わりなら、次の歌の行の頭
    return any(ok(c + h + a + x + o) and lim.allows(s + h + a + x + o)
               for h in heads for a in ("", "^", "_", "=") for x in "ABCDEFGabcdefg" for o in ("", "'", ","))


def next_allowed(raw, lim, ok, end_id, decode):
    """決まりの中で書ける続きのうち、YuE2 の確率が一番高いもの。なければ「真ん中に寄せる」枠だけを外して探す（音域の枠は守る）。
    くじで選べる候補（上位 30 個まで）が全部外れたときに使う。(番号, 文字, 枠を外したか)。本当に 1 つもなければ (None, None, False)
    ok(文字) は、lim のほかの決まり"""
    import torch
    order = torch.argsort(raw, descending=True)[:20000].tolist()
    first = {}   # 1 文字目が決まりで書けないなら、その文字で始まる続きも全部書けない（候補ごとに確かめると、GPU を何秒も待たせる。2027-01-01）
    for relax in (False, True):
        lim.relax = relax
        try:
            for t_ in order:
                if t_ == end_id:
                    if lim.rules.can_end():
                        return t_, "", relax
                    continue
                s = decode([t_])
                if not s:
                    continue
                if s[0] not in first:
                    first[s[0]] = bool(ok(s[0]))
                if first[s[0]] and ok(s) and lim.allows(s) and goes_on(s, s, lim, ok):
                    return t_, s, relax
        finally:
            lim.relax = False
    return None, None, False


def ranged_abc(pipe, request, head, targets, floor, seed, log=print, rng=None):
    """head に続けて、楽譜全体を YuE2 に書かせる。参考曲がある区切りの歌の音だけ、高さの枠の中で選ばせる。(楽譜, 書いたトークン, 選び直した数)"""
    import time
    import torch
    from yue2.modeling_yue2 import StaticKVCache
    from yue2.protocol import token_prefixes, ABC_END
    from yue2.sampling import distribution
    tok = pipe.tokenizer
    model = pipe._load_model()
    sampling = pipe.generation_config.abc
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    lim = PitchLimiter(head, targets, floor, rng=rng)
    import speed_frame
    grid = "M:4/4\n" in head and "L:1/32\n" in head

    def form_ok(c):   # 音を絞ったときに、意味のない長さや記号へ逃げさせない（section_keys.write と同じ決まり。2027-01-01）
        t = text + c
        i = t.rfind("\n% ", 0, max(0, len(text) - 1)) + 1 if "\n% " in t else -1
        return not grid or i < 0 or speed_frame.readable(t[i:])
    prefix = token_prefixes(request, tok) + tok.encode(head)
    cfg = model.config
    cache = StaticKVCache(num_layers=cfg.num_hidden_layers, batch_size=1, num_kv_heads=cfg.num_key_value_heads,
                          max_seq_len=len(prefix) + sampling.max_tokens + 8, head_dim=cfg.head_dim, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, rejected, relaxed = time.time(), 0, 0
    with torch.inference_mode():
        logits = model(torch.tensor([prefix], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
        text, history, step = head, [], 0
        while step < sampling.max_tokens:
            raw = logits.reshape(-1).float().clone()
            scores = distribution(logits, sampling, history, step, "abc").clone()
            tid, s = None, None
            for _ in range(50):   # 枠を外れる候補は外して、YuE2 の確率どおりに選び直す
                if not torch.isfinite(scores).any():
                    break
                t_ = int(torch.multinomial(scores.softmax(-1), 1, generator=gen).item())
                if t_ == ABC_END and lim.rules.can_end():
                    tid, s = t_, ""
                    break
                if t_ == ABC_END:   # 音をつないだまま終わらせない
                    scores[..., t_] = -torch.inf
                    continue
                cand = tok.decode([t_])
                if form_ok(cand) and lim.allows(cand) and goes_on(cand, cand, lim, form_ok):
                    tid, s = t_, cand
                    break
                scores[..., t_] = -torch.inf
                rejected += 1
            if tid is None:
                # 50 回続けて外れたら、確率の高い順に枠に合う一番上の候補を使う。それもなければ真ん中の枠だけ外す（音域の枠は守る）
                tid, s, relax = next_allowed(raw, lim, form_ok, ABC_END, tok.decode)
                relaxed += int(relax)
                lim.relax = relax
                if tid is None:
                    lim.relax = False
                    log("高さの枠の中で書ける続きが見つからず、楽譜を途中で止めました")
                    break
            step += 1
            if tid == ABC_END:
                break
            lim.feed(s)
            lim.relax = False
            history.append(tid)
            text += s
            logits = model(torch.tensor([[tid]], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    log(f"高さの枠の中で楽譜を書かせました: {time.time() - t0:.0f}秒 / 枠で外した候補 {rejected} / 真ん中の枠を外した所 {relaxed}")
    return text, history, rejected
