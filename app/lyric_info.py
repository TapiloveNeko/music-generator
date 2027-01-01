"""歌詞を数える（2027-01-01 ユーザー「嘘つかせないようにできないの」）

行の数・1 行の音の数・行末の韻・英語の割合は、AI の言い分ではなく、ここで数えた結果を使う。参考曲の歌詞（worker/ref_lyrics.py の聞き取り）も、同じ数え方で測る。
韻の数え方: 行末の 2 つの母音が同じなら韻（「ライフ」と「タイプ」は iu）。英語は、最後の母音から後ろのつづりが同じなら韻（Flame / Name は ame）。
日本語と英語の間の韻と、行の途中の韻は数えない
"""
import functools
import re

import sing_speed

PARTS = {"verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ"}
HEAD = re.compile(r"^\s*\[([^\]\n]+)\]\s*$")
RHYME_MIN = .5      # 韻を踏む行の割合の目安（参考曲がないとき。参考曲があれば、その割合の方）
COPY = 12           # 参考曲と、この音の数（かな）以上続けて同じなら、写したとみなす
ENG_GAP = .3        # 英語の割合の、参考曲との差の目安


def key_of(tag):
    t = tag.strip().lower().replace("_", "-").replace(" ", "-")
    return next((k for k in ("pre-chorus", "chorus", "verse", "bridge") if k in t), None)


def _align():
    sing_speed.syllables("a")
    import sys
    if sing_speed.WORKER not in sys.path:
        sys.path.insert(0, sing_speed.WORKER)
    import align
    return align


@functools.lru_cache(maxsize=4000)
def ending(line):
    """行末の韻の形。日本語は終わりの 2 つの母音、英語は最後の母音から後ろのつづり。読めなければ "" """
    al = _align()
    import yomi
    t = re.sub(r"[（(][^）)]*[）)]", "", line)
    t = re.sub(r"[^\w'’ー]+$", "", t).strip()
    m = re.search(r"([A-Za-z][A-Za-z'’\-]*)$", t)
    if m:
        w = re.sub(r"[^a-z]", "", m.group(1).lower())
        w = {"through": "thru", "you": "yu", "your": "yor", "high": "hai", "night": "nait", "light": "lait", "fight": "fait", "right": "rait", "tonight": "tonait", "sky": "skai", "fly": "flai", "cry": "krai", "die": "dai"}.get(w, w)
        k = re.search(r"([aeiouy]+[^aeiouy]*(?:e|es|ed)?)$", w)
        return "英:" + k.group(1) if k else ""
    tail = re.split(r"[\sA-Za-z]+", t)[-1]
    v = re.findall(r"[aiueo]", yomi.to_rom(al.reading(tail)))
    return "".join(v[-2:]) if v else ""


def english(line):
    """行の音のうち、英語の割合（音の数, 英語の音の数）"""
    n = sing_speed.count(line)
    return n, min(n, sum(sing_speed.syllables(w) for w in re.findall(r"[A-Za-z][A-Za-z'’\-]*", line)))


def blocks(lyrics):
    """[(見出し, [行])]"""
    out = []
    for l in (lyrics or "").split("\n"):
        m = HEAD.match(l)
        if m:
            out.append((m.group(1).strip(), []))
        elif l.strip():
            if not out:
                out.append(("", []))
            out[-1][1].append(l.strip())
    return out


def measure(lines):
    """行の並びを数える"""
    ends = [ending(l) for l in lines]
    ns = [english(l) for l in lines]
    tot = sum(n for n, _ in ns)
    return {"n": [n for n, _ in ns], "ends": ends, "rhymed": [bool(e) and ends.count(e) > 1 and lines.index(lines[i]) == i or bool(e) and any(ends[j] == e and lines[j] != lines[i] for j in range(len(lines))) for i, e in enumerate(ends)],
            "eng": sum(e for _, e in ns) / tot if tot else 0.0}


def rhyme_share(m):
    return sum(m["rhymed"]) / len(m["rhymed"]) if m["rhymed"] else 0.0


def named(lyrics):
    """見出しを日本語の呼び名（1番のAメロ など）にした [(呼び名, 区切りの種類, 見出し, 行)]"""
    bs, total, seen, out = blocks(lyrics), {}, {}, []
    for tag, _ in bs:
        total[key_of(tag)] = total.get(key_of(tag), 0) + 1
    other = {"intro": "イントロ", "outro": "アウトロ", "instrumental": "間奏", "interlude": "間奏", "solo": "間奏"}
    for tag, ls in bs:
        k = key_of(tag)
        seen[k] = seen.get(k, 0) + 1
        ja = PARTS.get(k) or next((v for w, v in other.items() if w in tag.lower()), tag or "歌詞")
        if k and total[k] > 1:
            ja = (f"{seen[k]}回目の" if k == "chorus" else f"{seen[k]}番の") + ja
        out.append((ja, k, tag, ls))
    return out


_P = r"([ABCＡＢＣ]メロ|サビ|間奏|イントロ|アウトロ|[123１２３一二三]番)"
RESHAPE = re.compile(r"(構成|並び|順番)(を|も|は)?[^。、\n]{0,6}(変え|変更)|" + _P + r"(を|は|も)?(もう(一|1|１)(回|度|つ))?(足し|足す|追加|消し|消す|消せ|なくし|なくす|無くし|削っ|削れ|削除|抜い|省い|入れ替え)|曲[^。、\n]{0,4}(長く|短く)|サビ(から始|頭)")


def reshape(said):
    """ユーザーが、区切りの並び・数を変えてと言ったか"""
    return any(RESHAPE.search(t or "") for t in said)


def _kind(tag):
    return key_of(tag) or re.sub(r"[\s\d_-]+", "", tag.lower())


def arrange(lyrics, base, fill=False):
    """歌詞の区切りを、今の曲（base）と同じ順番・同じ数にそろえる。言葉は変えない。(歌詞, 直させたい所の文の一覧)。
    同じ区切りが全部あれば並べ直すだけ。足りなければ文を返す。fill: 足りないサビ・Bメロを、同じ種類の歌詞のくり返しで埋める
    （2027-01-01: AI が 1番のAメロ・2番のAメロ・Bメロ・サビ… の順に書き、Bメロとラスサビが 1 つずつ消えていた）"""
    now, want = blocks(lyrics), blocks(base)
    if not now or not want or [_kind(t) for t, _ in now] == [_kind(t) for t, _ in want]:
        return lyrics, []
    have, out, lack = {}, [], []
    for t, ls in now:
        have.setdefault(_kind(t), []).append(ls)
    used = {}
    for (ja, _, t, ls) in named(base):
        k = _kind(t)
        i = used[k] = used.get(k, -1) + 1
        got = have.get(k) or []
        if i < len(got):
            out.append((t, got[i]))
        elif not ls:          # 歌のない区切り（イントロなど）は、見出しだけ
            out.append((t, []))
        elif got and fill and k in ("chorus", "pre-chorus"):
            out.append((t, got[-1]))
        else:
            lack.append(ja)
    over = [PARTS.get(k, k) for k, v in have.items() if any(v[used.get(k, -1) + 1:])]
    if lack or over:
        return lyrics, ["歌詞の区切りの並びが、今の曲と違います" + (f"。足りない区切り: {'・'.join(lack)}" if lack else "") + (f"。多すぎる区切り: {'・'.join(over)}" if over else "")
                        + "。全部の区切りを、次の見出しと順番のとおりに書く: " + " ".join(f"[{t}]" for t, _ in want)]
    return "\n\n".join("\n".join([f"[{t}]", *ls]) for t, ls in out) + "\n", []


def view(lyrics, base=None, label="歌詞案の全文"):
    """画面に出す歌詞の全文。base: 前の歌詞（なければ、変わった行の印を付けない）"""
    old = {l.strip() for _, ls in blocks(base) for l in ls} if base else None
    parts = []
    for ja, _, _, ls in named(lyrics):
        m = measure(ls)
        info = f"{len(ls)}行・1行の音の数 {'・'.join(map(str, m['n']))}（計{sum(m['n'])}音）・韻を踏む行 {sum(m['rhymed'])}/{len(ls)}・英語 {m['eng'] * 100:.0f}%" if ls else "歌なし"
        parts.append({"ja": ja, "info": info, "lines": [{"text": l, "new": old is not None and l not in old} for l in ls]})
    return {"title": label, "parts": parts, "changed": old is not None}


# ---------------- 参考曲 ----------------
def ref_lines(ana):
    """参考曲の聞き取り（analysis.json の「歌詞」）を [(区切りの名前, 始まり, [行])] に"""
    return [(s["名前"], s["始まり（秒）"], [l["文"] for l in s["行"]]) for s in ((ana or {}).get("歌詞") or {}).get("区切り") or [] if s["行"]]


def ref_measure(ana):
    """{区切りの種類: 数えた結果}（それぞれ最初に出てくる所）"""
    out = {}
    en = {v: k for k, v in PARTS.items()}
    for name, _, ls in ref_lines(ana):
        if en.get(name) and en[name] not in out and len(ls) > 1:
            out[en[name]] = measure(ls)
    return out


def ref_text(ana, words=True):
    """参考曲の歌詞について、AI に渡す文。words=False: 言葉は渡さず、数と行末の韻だけ（写してしまった AI に書き直させるとき）"""
    got = ref_lines(ana)
    if not got:
        return ("\n\n■ 参考曲の歌詞: アプリは聞き取れていない（渡していない）。この参考曲の歌詞の中身・韻の踏み方・言葉づかいについて聞かれたら「歌詞は分からない」と答え、"
                "「歌詞を踏まえた」「韻を参考にした」とは言わない")
    out = ["", "", "■ 参考曲の歌詞（アプリが歌声から聞き取ったもの。聞き間違いが混じる。行の切れ目は、歌の切れ目からの推定）",
           "使い方: 1 行の長さ・韻の置き方・言葉の選び方・英語の混ぜ方・話の進め方を手本にする。言葉をそのまま写さない（長く同じ並びになると、アプリが外す）。歌詞を見せてと言われたら、自分が書いた歌詞を見せ、参考曲の歌詞は写さない"]
    for name, t, ls in got:
        m = measure(ls)
        out.append(f"【{name}】{int(t) // 60}:{int(t) % 60:02d}〜（{len(ls)}行・1行の音の数 {'・'.join(map(str, m['n']))}・韻を踏む行 {sum(m['rhymed'])}/{len(ls)}・英語 {m['eng'] * 100:.0f}%）")
        out += [f"  {l if words else '（言葉は省略）'}（行末の韻: {e or '不明'}）" for l, e in zip(ls, m["ends"])]
    return "\n".join(out)


def copied(lyrics, ana):
    """参考曲の歌詞を長く写した行 [(行, 同じ所)]"""
    al = _align()
    ref = "".join(re.sub(r"[^ぁ-んーa-z]", "", al.reading(l)) for _, _, ls in ref_lines(ana) for l in ls)
    if not ref:
        return []
    out = []
    for l in dict.fromkeys(l for _, ls in blocks(lyrics) for l in ls):
        r = re.sub(r"[^ぁ-んーa-z]", "", al.reading(l))
        if any(r[i:i + COPY] in ref for i in range(len(r) - COPY + 1)):
            out.append(l)
    return out


# ---------------- 決まりとの照らし合わせ ----------------
def japanese_only(rules):
    """「Aメロ・Bメロはすべて日本語」のような指示のある区切りの種類"""
    out = set()
    for l in re.split(r"[\n。]", rules or ""):
        if re.search(r"(すべて|全て|全部|ぜんぶ|完全に)[^、。]{0,6}日本語|日本語(だけ|のみ|オンリー)|英語(は|を)?(使わな|入れな|なし|禁止)", l):
            head = l.split("日本語")[0] if "日本語" in l else l
            names = {k for k, ja in PARTS.items() if ja in head}
            out |= names or (set() if any(ja in l for ja in PARTS.values()) else set(PARTS))
    return out


def with_english(rules):
    """「サビは日本語と英語で韻」のように、英語を入れる指示のある区切りの種類"""
    out = set()
    for l in re.split(r"[\n。]", rules or ""):
        if re.search(r"日英|英語(と|も|で|の|を(入れ|混ぜ|使っ|使う))", l) and not re.search(r"英語(は|を)?(使わな|入れな|なし|禁止)|参考曲", l):
            out |= {k for k, ja in PARTS.items() if ja in l}
    return out


RHYME_NO = re.compile(r"って(言っ|いっ|頼ん|たのん)|言ってな|いってな|頼んでな|踏まな|踏むな|いらな|要らな|不要|やめ|なんで|なぜ|勝手に|気にせ|気にし(な|ず)|気にす(る|ん)な|無視|こだわら|韻(は|を|も)?(なし|無し|なく|無く|抜き|より|じゃなく|ではなく)|踏ん(で|だり)(い)?(なくて|なくても)(いい|よい|OK)")


def rhyme_parts(said):
    """ユーザーが韻を頼んだ区切りの種類。said: ユーザーの発言（古い順）。あとの発言が優先。区切りを言わなければ全部。
    頼まれていない区切りでは韻を求めない（2027-01-01: サビにだけ頼まれたのに、全部の区切りで踏ませていた）"""
    out = set()
    for t in said:
        names = set()
        for c in re.split(r"[。、！？!?\n]", t or ""):
            here = {k for k, ja in PARTS.items() if ja in c}
            names = here or names
            if "韻" in c:
                out = out - (names or set(PARTS)) if RHYME_NO.search(c) else out | (names or set(PARTS))
    return out


def problems(lyrics, base="", rules="", ana=None, said="", rhyme=()):
    """AI が書いた歌詞の、直させたい所（日本語の文）。base: 前の歌詞（同じ区切りは見ない）、rules: 決まっている指示、said: ユーザーの発言（自分で書いた行は見ない）、rhyme: 韻を頼まれた区切り（rhyme_parts）"""
    old = {(k, tuple(ls)) for _, k, _, ls in named(base)}
    said = re.sub(r"\s", "", said)
    jp, ref, out, seen = japanese_only(rules), ref_measure(ana), [], set()
    en = with_english(rules)   # 「サビは日英で」と決まっている区切りには、「全部日本語」を当てない
    jp -= en
    for ja, k, _, ls in named(lyrics):
        if not k or not ls or (k, tuple(ls)) in seen:
            continue
        seen.add((k, tuple(ls)))
        if k in jp:
            eng = [l for l in ls if re.search(r"[A-Za-z]{2,}", l)]
            if eng:
                out.append(f"{ja}は全部日本語の決まりなのに、英語が入っている行があります: {' ／ '.join(eng)}")
        if (k, tuple(ls)) in old or all(re.sub(r"\s", "", l) in said for l in ls):
            continue
        m = measure(ls)
        if k in en and not any(re.search(r"[A-Za-z]{2,}", l) for l in ls):
            out.append(f"{ja}は英語も入れる決まりなのに、英語が 1 語もありません。英語を入れる")
        want = max(.3, min(.8, rhyme_share(ref[k]))) if k in ref else RHYME_MIN
        if k in rhyme and len(ls) > 1 and rhyme_share(m) < want - 1e-6:
            out.append(f"{ja}で韻を踏んでいるのは {len(ls)} 行中 {sum(m['rhymed'])} 行です。{max(2, round(want * len(ls) + .49))} 行以上にする（行末の 2 つの母音をほかの行とそろえる。今の行末: {'・'.join(e or '不明' for e in m['ends'])}）")
        if k in ref and k not in jp and "英語" not in (rules or "") and abs(m["eng"] - ref[k]["eng"]) > ENG_GAP:
            out.append(f"{ja}の英語の割合が {m['eng'] * 100:.0f}% で、参考曲は {ref[k]['eng'] * 100:.0f}% です。近づける")
    for l in copied(lyrics, ana)[:5]:
        out.append(f"参考曲の歌詞と長く同じ所があります。別の言葉に書き直す: {l}")
    return out
