"""歌詞の 1 音ずつ（かな 1 音）の時刻を出す（外れ音が歌詞のどの音かを示すため）

アプリの歌詞の位置合わせ（align.align、ctc26）をそのまま使い、そのとき計算した発音の確からしさ（em）を使い回して、
行ごとに、選ばれた読みのローマ字を 1 音ずつに分けて時刻を付ける。
読みが辞書で複数ある漢字の言葉（「道標」の「どうひょう・みちしるべ」など）は、歌声に一番合う読みを選ぶ。
2026-12-05: 落花流水の外れ音 5 か所（「うか」「うの」「うか」「るの」「道標」の「るべ」）が、ユーザーが聞いた文字・行の時刻と合った。
"""
import re

import numpy as np

import align as AL
import yomi


def _kana_table():
    t = {}
    small = "ぁぃぅぇぉっゃゅょゎゕゖ"
    for c in [chr(x) for x in range(0x3041, 0x3097)]:
        if c in small:
            continue
        r = yomi.to_rom(c)
        if r and r not in t:
            t[r] = c
    for a in "kgsztdnhbpmrj":
        for y, s in (("ya", "ゃ"), ("yu", "ゅ"), ("yo", "ょ")):
            base = t.get(a + "i")
            if base:
                t.setdefault(a + y, base + s)
    for k, v in (("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"), ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"),
                 ("ja", "じゃ"), ("ju", "じゅ"), ("jo", "じょ"), ("shi", "し"), ("chi", "ち"), ("tsu", "つ"), ("fu", "ふ"), ("n", "ん")):
        t[k] = v
    return t


KANA = _kana_table()


def split_mora(rom):
    """ローマ字を 1 音ずつに分ける（"michishirube" → mi chi shi ru be）"""
    out, i = [], 0
    while i < len(rom):
        m = re.match(r"(n(?![aiueoy])|[^aiueo']*?y?[aiueo]|[^aiueo']+(?=$)|')", rom[i:])
        if not m or not m.group(0):
            out.append(rom[i])
            i += 1
            continue
        g = m.group(0)
        if g == "'":
            i += 1
            continue
        if len(g) >= 3 and g[0] == g[1] and g[0] not in "aiueo":   # 促音（kka の最初の k）は前の音にまとめる
            out.append(g[0])
            g = g[1:]
        out.append(g)
        i += len(g)
    return out


def align_with_morae(wav_path, lyrics, abc=None, vocals16=None):
    """align.align と同じ結果（res）と、行ごとの 1 音ずつの時刻（mora_lines）を返す。
    mora_lines: [{"text": 行, "t": 行の始まり, "morae": [{"kana", "t", "unit", "word"}...]}]
    vocals16: すでに分けた歌声（16kHz）があれば渡す（もう一度 Demucs で分けずに済む）"""
    cache = {}
    orig = AL.ctc_emissions
    orig_vocals = AL.vocals
    if vocals16 is not None:
        AL.vocals = lambda p: vocals16

    def em_cache(v):
        if "em" not in cache:
            cache["em"] = orig(v)
            cache["n"] = len(v)
        return cache["em"]
    AL.ctc_emissions = em_cache
    try:
        res = AL.align(wav_path, lyrics, abc)
    finally:
        AL.ctc_emissions = orig
        AL.vocals = orig_vocals
    if "em" not in cache:
        return res, []
    em, tok = cache["em"]
    vocab = tok.get_vocab()
    blank = vocab.get("<blank>", 0)
    spf = (cache["n"] / 16000) / em.shape[0]
    lines = [ln for ln in res["lines"] if any(u.get("t") is not None and u["text"].strip() for u in ln["units"])]
    out = []
    for li, ln in enumerate(lines):
        units = ln["units"]
        line = "".join(u["text"] for u in units)
        t0 = min(u["t"] for u in units if u.get("t") is not None and u["text"].strip())
        t1 = (min((u["t"] for u in lines[li + 1]["units"] if u.get("t") is not None and u["text"].strip()), default=t0 + 15)
              if li + 1 < len(lines) else t0 + 15)
        a_, b_ = max(0, int((t0 - 1.0) / spf)), min(em.shape[0], int((t1 + 0.5) / spf))

        def score():
            o = []
            AL.ctc_force_align(em[a_:b_], AL.line_tokens(AL.romanize_line(units), vocab), blank, (), AL.FILLER_PENALTY, score=o)
            return o[0] if o else -1e30
        base = AL._readings(line)
        words = [w for w, r in base]
        for k, (w, rom) in enumerate(base):
            if not yomi.KANJI.search(w) or (line, k) in AL.READ_CHOICE:
                continue
            sg = yomi.segment(w)
            cands = [yomi.to_rom(c.rstrip("っ")) for c in (sg[0][1] if len(sg) == 1 else [])]
            cands = [c for c in cands if c and c != rom]
            if not cands:
                continue
            best_r, best_s = None, score()
            for c in cands:
                AL.READ_CHOICE[(line, k)] = c
                sc = score()
                if sc > best_s + 1.0:
                    best_r, best_s = c, sc
                AL.READ_CHOICE.pop((line, k), None)
            if best_r:
                AL.READ_CHOICE[(line, k)] = best_r
        roms = AL.romanize_line(units)
        a, b = max(0, int((t0 - 0.6) / spf)), min(em.shape[0], int((t1 + 0.2) / spf))
        # 文字の位置 → その文字を含む言葉
        word_of, wid_of, pos = {}, {}, 0
        for wi, w in enumerate(words):
            st = line.find(w, pos)
            if st < 0:
                continue
            for c in range(st, st + len(w)):
                word_of[c] = w
                wid_of[c] = wi
            pos = st + len(w)
        char_pos, p = [], 0
        for u in units:
            char_pos.append(p)
            p += len(u["text"])
        toks, own = [], []
        for ui, rr in enumerate(roms):
            if not rr or rr == AL.WILD:
                continue
            for mi, m in enumerate(split_mora(rr)):
                for c in m:
                    if c in vocab:
                        toks.append(vocab[c])
                        own.append((ui, mi, m))
        for u, r in zip(units, roms):   # 歌の速さの計算（app/sing_speed.py）に使う、選ばれた読み
            u["rom"] = r
        if not toks:
            continue
        first = AL.ctc_force_align(em[a:b], toks, blank)
        seen, mor = set(), []
        for (ui, mi, m), f in zip(own, first):
            if (ui, mi) in seen or f is None:
                continue
            seen.add((ui, mi))
            mor.append(dict(unit=units[ui]["text"], ui=ui, wi=wid_of.get(char_pos[ui], -1 - ui), word=word_of.get(char_pos[ui]), kana=KANA.get(m, m), rom=m, t=round((a + f) * spf, 2)))
        # 歌の速さの計算に使う、文字ごとの歌い始め（"t" は歌詞を光らせるための時刻で、無音の所の文字を動かす調整が入っていて、速めに出る）
        for m in reversed(mor):
            units[m["ui"]]["st"] = float(m["t"])
        out.append(dict(text=line, t=t0, morae=mor, units=[u["text"] for u in units]))
    return res, out


def set_line_heads(mora_lines, loud_db, hop=0.02, back=0.6, drop=12.0):
    """行の始まりの時刻を、歌声の音量が立ち上がった所にそろえる（表示用）。
    位置合わせの時刻から最大 0.6 秒さかのぼり、その行の歌い出しの音量から 12dB 以内の声が続いている所までを行の頭とする
    （2026-12-05: 音の高さの読みの出だしで決めると、分離のわずかな違いで 50.9 秒と 51.0 秒に分かれ、表示が 0:50 と 0:51 で揺れた）"""
    for L_ in mora_lines:
        f0 = int(L_["t"] / hop)
        if f0 >= len(loud_db):
            L_["t_head"] = L_["t"]
            continue
        th = loud_db[f0:f0 + 10].max() - drop
        i = f0
        lo = max(0, f0 - int(back / hop))
        while i > lo:
            if loud_db[i - 1] >= th:
                i -= 1
                continue
            # 0.1 秒までの短い切れ目（子音と母音の間など）は飛び越える
            k = next((k for k in range(2, 7) if i - k >= lo and loud_db[i - k] >= th), None)
            if k is None:
                break
            i -= k
        L_["t_head"] = i * hop
    return mora_lines


PARTICLES = {"は", "が", "を", "に", "へ", "で", "も", "て", "と", "から", "まで", "より", "ば", "けど", "のに", "ね", "よ", "な"}   # 行を分けるときに優先する、言葉の切れ目（助詞など）のあと

AUX = ("しょ", "でしょ", "です", "ます", "ない", "たい", "てる", "ている")   # この前では行を分けない（前の言葉に付く）


def split_phrases(mora_lines, loud_db, voiced, hop=0.02, quiet=5.0, deep=15.0, pause=0.2, min_morae=3, max_morae=20):
    """歌詞の行を、歌い手の息つぎで区切り直す。行の区切りがあてにならないとき
    （聞き取った歌詞は、聞き取りのために音を区切った所で行が分かれていて、歌詞の行と合わない）に使う。
    息つぎ: 前の音との間に、声が鳴っていない（voiced が False。または歌の中ほどの音量より 15dB 以上小さい）、
    かつ中ほどより 5dB 以上小さい所が 0.2 秒以上続く（音量だけで見ると、子音（「指先」の「さ」など）の所でも区切ってしまう）。
    行をまたいで声が続いていればつなぐ。区切った両側に 3 音以上あるときだけ区切る。
    息つぎなしで続けて歌う所は長い 1 行になるので、20 音を超える行は、助詞などのあとを優先して、中の一番声が小さくなる言葉の切れ目で分ける（両側 4 音以上）"""
    v = loud_db[loud_db > -60]
    ref = np.median(v) if len(v) else -30.0
    n = min(len(loud_db), len(voiced))
    br = ((~voiced[:n]) | (loud_db[:n] < ref - deep)) & (loud_db[:n] < ref - quiet)
    flat = [(li, m) for li, L_ in enumerate(mora_lines) for m in L_["morae"]]

    def paused(t0, t1):
        run = best = 0
        for x in br[int(t0 / hop):int(t1 / hop)]:
            run = run + 1 if x else 0
            best = max(best, run)
        if best * hop >= pause:
            return 1
        # 1 秒以上伸ばした音のあとで、声が中ほどより 15dB 以上下がる所も息つぎ（伸ばした音の残響で、声が鳴っていると読まれて短くなる。
        # 2026-12-05: 落花流水の「道しるべ」の「べ」のあと）
        seg = loud_db[int(t0 / hop):int(t1 / hop)]
        return 2 if t1 - t0 >= 1.0 and len(seg) > 0 and float(seg.min()) <= ref - deep else 0

    def word_edge(x, y):   # 言葉の切れ目か（息つぎの所は、言葉の途中でなければ区切る）
        return x[0] != y[0] or x[1].get("wi") != y[1].get("wi")

    def good_edge(x, y):
        """息つぎのない所で長い行を分けるとき、x と y の間で分けてよいか。言葉の切れ目で、かつ、次が漢字・カタカナ・英字で始まる言葉か、
        前が助詞（「て」以外）で次が 2 文字以上の言葉。辞書の区切りは活用した言葉を細かく切る（「心に刻ま／れ／た」「あ／な／た」）ので、
        1 文字のひらがなの前では分けない（2026-12-05: 落花流水で「心に刻まれ／た道しるべ」と分けた）"""
        if not word_edge(x, y):
            return False
        w0, w1 = x[1].get("word") or "", y[1].get("word") or ""
        if re.match(r"[一-鿿々ァ-ヺーA-Za-z]", w1):
            return True
        if w1.startswith(AUX):
            return False
        return w0 in PARTICLES and w0 != "て" and len(w1) >= 2

    groups, cur = [], []
    for k, (li, m) in enumerate(flat):
        kind = paused(cur[-1][1]["t"], m["t"]) if cur and len(cur) >= min_morae and len(flat) - k >= min_morae else 0
        # はっきりした息つぎは言葉の切れ目なら区切る。伸ばした音のあとの下がりは、長い行を分けるときと同じきまりで（「いい」の途中で区切った）
        if kind and (good_edge if kind == 2 else word_edge)(cur[-1], (li, m)):
            groups.append(cur)
            cur = []
        cur.append((li, m))
    if cur:
        groups.append(cur)

    def dip(gp, j):   # j 番目の音の前の、声の一番小さい所
        a, b = int(gp[j - 1][1]["t"] / hop), int(gp[j][1]["t"] / hop)
        return float(loud_db[a:b].min()) if b > a else 0.0

    def cut_long(gp):
        if len(gp) <= max_morae:
            return [gp]
        js = [j for j in range(4, len(gp) - 3) if good_edge(gp[j - 1], gp[j])]
        if not js:
            return [gp]
        # 助詞のあと（「咲くのは／何の」「未来は／輝く」）を優先し、その中で声の一番小さくなる所
        pj = [j for j in js if gp[j - 1][1].get("word") in PARTICLES]
        j = min(pj or js, key=lambda j: dip(gp, j))
        return cut_long(gp[:j]) + cut_long(gp[j:])
    groups = [g for gp in groups for g in cut_long(gp)]
    out = []
    for gp in groups:
        parts = []
        for li in sorted({li for li, m in gp}):
            uis = [m["ui"] for l2, m in gp if l2 == li]
            parts.append("".join(mora_lines[li]["units"][min(uis):max(uis) + 1]).strip())
        out.append(dict(text="".join(p for p in parts if p), t=gp[0][1]["t"], morae=[m for li, m in gp]))
    return out

