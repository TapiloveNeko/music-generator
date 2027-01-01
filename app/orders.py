"""頼んだことが、YuE2 に渡す英語の指示文（style）に全部入っているかを調べる（AI は使わない。文字と数字だけで調べる）

2026-12-25: 「5分の曲」と頼んだのに、Claude が書いた指示文から長さが抜けたまま曲を作っていた。
  - よく使う指示（長さ・早口・ゆったり・声・楽器）は、書き方を 1 つに決めた英語をアプリが用意し、一字も変えずに入れさせる。違う書き方は書き直し
  - それ以外の指示は、文を「、」「。」で区切って番号を付け、どの英語にしたかを番号ごとに答えさせ、その英語が指示文に本当にあるかを調べる
    （英語の意味が合っているかは、ここでは分からない。画面に日本語と英語を並べて出す）
  - 長さは、指示文に入ったかだけを調べる。今の YuE2 は長さの言葉を守らない（30 回中 0〜1 回。README.md）ので、できた曲の長さでは落とさない。
    YuE2 の更新で守るようになるかもしれないので、伝える所は残す（2026-12-25 ユーザー）
"""
import re

SECTION = r"(?:イントロ|[AＡaBＢbCＣcDＤd]\s*メロ|大サビ|ラスサビ|落ちサビ|サビ|間奏|アウトロ|ソロ|ブリッジ)"
NOT = r"(?:じゃな|ではな|でな|にしな|にはしな|しな|せず|なし|無し|抜き|ぬき|入れな|いれな|使わな|つかわな|いらな|要らな|不要|禁止|以外|やめ)"
FAST, SLOW = "fast-paced singing with dense lyrics", "slow unhurried singing"
MALE, FEMALE = "male vocals", "female vocals"
# 楽器（日本語, 決まった英語）。長い名前を先に調べ、当たった所は次の名前では見ない
INSTRUMENTS = [(r"エレキ(?:ギター)?", "electric guitar"), (r"アコギ|アコースティック・?ギター", "acoustic guitar"), (r"フィンガーベース|指弾きの?ベース", "fingerstyle bass"),
               (r"スラップ(?:ベース)?", "slap bass"), (r"ギター", "guitar"), (r"ベース", "bass"), (r"ドラム", "drums"), (r"ピアノ", "piano"), (r"オルガン", "organ"),
               (r"シンセ(?:サイザー)?", "synthesizer"), (r"ストリングス|弦楽器", "strings"), (r"バイオリン|ヴァイオリン", "violin"), (r"チェロ", "cello"),
               (r"サックス", "saxophone"), (r"トランペット", "trumpet"), (r"ブラス|金管", "brass"), (r"フルート", "flute"), (r"ハーモニカ", "harmonica")]
KEY_BPM = r"(?:キー[はが:：]?)?\s*[A-GＡ-Ｇ]\s*[#♯b♭]?\s*(?:メジャー|マイナー|major|minor|maj|min|m)?|(?:BPM|テンポ)\s*[:：=はが]?\s*\d+|\d+\s*BPM"
KANJI = {c: i for i, c in enumerate("〇一二三四五六七八九")}
TIME_EN = r"\b(?:\d+(?:\.\d+)?|[a-z]+)?[\s-]*(?:minutes?|mins?|seconds?|secs?)\b|\b\d{1,2}:\d{2}\b"


class OrderError(Exception):
    """指示が読み取れない・食い違っている。または、書き直させても指示が抜けたまま（曲は作らない）"""


def norm(t):
    return (t or "").translate(str.maketrans("０１２３４５６７８９：〜～", "0123456789:~~"))


def clauses(text):
    """頼んだ文を「、」「。」・改行で区切る（キーと BPM だけの部分は、楽譜の冒頭で固定するので外す）"""
    out = [c.strip(" 　・-") for c in re.split(r"[、。，,．\n!！]+", norm(text))]
    return [c for c in out if c and not re.fullmatch(r"(?:" + KEY_BPM + r")\s*(?:の曲|で|の)?", c, re.I)]


def length_text(sec):
    """曲の長さの書き方は「song length 5:30」の 1 つだけ（2026-12-25 ユーザー: 「5:00」「5:30」の表記で渡す）"""
    m, s = divmod(int(sec), 60)
    return f"song length {m}:{s:02d}"


def find_length(cl):
    """曲の長さ（秒）。書かれていなければ None。区切りの長さ（「サビまで1分」など）は曲の長さとして読まない"""
    got = []
    for c in cl:
        if re.search(SECTION, c) or re.search(r"歌い出し|秒後|分後|1分(?:間)?に|あたり", c):
            continue
        # 「自分」「気分」「半分」「十分」「三分の二」「3分割」などは長さではない
        ms = list(re.finditer(r"(?<![\d.一-龥々])(\d{1,2}|[一二三四五六七八九])\s*分(?![の]\s*[\d一二三四五六七八九])(?![割音符])\s*(?:(\d{1,2})\s*秒|(半))?|(?<![\d.分])(\d{2,3})\s*秒|(?<!\d)(\d{1,2}):(\d{2})(?!\d)", c))
        if not ms:
            continue
        if len(ms) > 1 or re.search(r"\d\s*[~\-ー]\s*\d|以内|以下|以上|未満|まで|超え|より長|より短|か\d", c):
            raise OrderError(f"曲の長さ「{c}」は、1 つの長さに決められません。「5分の曲」「4分30秒の曲」のように書いてください")
        m = ms[0]
        if m.group(1):
            n = int(m.group(1)) if m.group(1).isdigit() else KANJI[m.group(1)]
            s = n * 60 + (int(m.group(2)) if m.group(2) else 30 if m.group(3) else 0)
        else:
            s = int(m.group(4)) if m.group(4) else int(m.group(5)) * 60 + int(m.group(6))
        got.append(s)
    if len(set(got)) > 1:
        raise OrderError("曲の長さが 2 つ以上書かれています。1 つにしてください")
    if got and not 60 <= got[0] <= 600:
        raise OrderError("曲の長さは 1 分から 10 分までで書いてください")
    return got[0] if got else None


# ---------- 「1番のAメロ」「2番と3番のサビ」の読み取り（音域・キー・速さで共通。2027-01-01） ----------
PART = [(r"イントロ", "intro"), (r"[AＡaａ]\s*メロ", "verse"), (r"[BＢbｂ]\s*メロ", "pre-chorus"), (r"サビ", "chorus"),
        (r"(?:[CＣcｃDＤdｄ]\s*メロ|ブリッジ)", "bridge"), (r"(?:間奏|(?:ギター)?ソロ)", "interlude"), (r"(?:アウトロ|エンディング)", "outro")]
SUNG = ("verse", "pre-chorus", "chorus", "bridge")
_N = r"[1-9一二三四五六七八九]"
_NO = r"(?:" + _N + r"(?:\s*[・,、と]\s*" + _N + r")*\s*(?:番目|番|回目|つ目|度目))"
NOS = r"(?:(?:" + _NO + r"(?:\s*(?:と|や|・|、|,|＆|&)?\s*" + _NO + r")*|最初|最後)\s*の?\s*)"
ITEM = r"(?:(?:" + NOS + r"|大|ラス|落ち)?(?:" + "|".join(p for p, _ in PART) + r"))"
SEP = r"(?:\s*(?:と|や|も|・|、|,|，|/|／|＆|&|\+|＋)\s*)"
LIST = ITEM + r"(?:" + SEP + ITEM + r")*"
ONLY_WORD = r"(?:だけ|のみ)"


def places(text):
    """区切りの並び（LIST に合う文）を [(区切り, 何番目か)] に（0 は全部の回）。
    「1番のAメロとBメロ」は、Bメロも 1 番。番号が先に付くのは「と・や・・」でつながった所までで、「、」「も」の後ろには付けない"""
    text = norm(text)
    out, before, end = [], [], 0
    for m in re.finditer(ITEM, text):
        t = m.group(0)
        if re.search(r"大サビ|ラスサビ|落ちサビ|最後", t):
            raise OrderError(f"「{t}」は、「3回目のサビ」のように何回目かで書いてください")
        part = next(p for r_, p in PART if re.search(r_, t))
        nos = numbers(t) or ([1] if "最初" in t else [])
        if not nos and before and re.fullmatch(r"\s*(?:と|や|・|/|／|＆|&|\+|＋)\s*", text[end:m.start()]) and part not in [p for p, _ in out]:
            nos = before
        before, end = nos, m.end()
        out += [(part, n) for n in nos or [0] if (part, n) not in out]
    return out


def joined(text):
    """「、」で切れた区切りの並び（「1番のAメロ、2番のAメロを早口で」）を、後ろの文とつないだ clauses"""
    out, hold = [], ""
    for c in clauses(text):
        if re.fullmatch(r"(?:" + LIST + r"|" + NOS + r")\s*(?:" + ONLY_WORD + r"|は|を|も|の)*", c):
            hold += c + ("、" if re.search(r"(?:メロ|サビ|ブリッジ|間奏|ソロ|ロ|グ|番|目)$", c) else "")
            continue
        out.append(hold + c)
        hold = ""
    return out + ([hold] if hold else [])


def numbers(text):
    return [int(n) if n.isdigit() else KANJI[n] for x in re.findall(_NO, text) for n in re.findall(_N, x)]


SUBJECT = re.compile(r"[\s・\-]*(" + LIST + r")\s*(?:[（(][^）)]*[）)])?\s*:")   # 箇条書きの頭の「・1番のAメロ: 」
SAME = re.compile(r"(" + LIST + r"|" + NOS + r")\s*(?:と同じ(?:くらい|ぐらい)?[のに]?|に(?:合わせ|あわせ)(?:た|て|る)?|みたいな|のような)\s*[（(]?\s*$")


def where(text, subject=()):
    """text の中で、最後に書かれた区切りの並び。なければ None。「サビ以外」は、ほかの歌のある区切り。
    subject: 箇条書きの頭に書かれた区切り。中で「1番も」とだけ書かれていれば、その区切りの 1 番。
    「1番は2番と同じ早口」は、比べる相手も早口なので、両方"""
    same = SAME.search(text)
    if same:
        mine = where(text[:same.start()], subject) or list(subject)
        ref = where(same.group(1), mine)   # 「1番のAメロも2番と同じ」の 2 番は、Aメロの 2 番
        mine = mine or [(p, 0) for p, _ in ref]
        return list(dict.fromkeys(mine + ref))
    ms = list(re.finditer(LIST, text))
    if not ms:
        if re.search(_NO, text) and subject:
            return [(p, n) for p in dict.fromkeys(p for p, _ in subject) for n in numbers(text)]
        if re.search(_NO, text):
            raise OrderError(f"「{re.findall(_NO, text)[-1]}」だけでは、どの区切りか決められません。「1番のAメロ」のように書いてください")
        return None
    got = places(ms[-1].group(0))
    if re.match(r"\s*の?\s*(?:以外|ほか|他)", text[ms[-1].end():]):
        if any(n for _, n in got):
            raise OrderError("「以外」ではなく、変える区切りの方を書いてください（例:「2番のAメロだけ早口」）")
        got = [(p, 0) for p in SUNG if p not in [q for q, _ in got]]
    return got


ORDINAL = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
def place_en(part, no):
    return f"in the {ORDINAL[no]} {part}" if no else "in the bridge" if part == "bridge" else f"in the {part}" + ("s" if part == "verse" else "es")


ONLY = re.compile(r"(" + LIST + r")\s*(?:の\s*" + r"(?:音域|音程|歌の高さ|声の高さ|高さ)" + r")?\s*" + ONLY_WORD + r"([^、,]*)")
_PITCH = r"(?:音域|音程|歌の高さ|声の高さ|高さ)"


def speeds(text):
    """早口・ゆったりの指示 {(区切り, 何番目か) か None（場所が書かれていない）か "last"（ラスサビ。言葉だけで伝える）: FAST | SLOW}"""
    out = {}
    rows = []   # [(文, 箇条書きの頭の区切り)]
    for line in norm(text).split("\n"):
        top = SUBJECT.match(line)
        top = None if top and re.search(r"大サビ|ラスサビ|落ちサビ|最後", top.group(1)) else top
        rows += [(c, places(top.group(1)) if top else ()) for c in joined(line[top.end():] if top else line)]
    for c, subject in rows:
        done = 0
        for m in re.finditer(r"早口|ゆったり|ゆっくり", c):
            en, rest = FAST if m.group(0) == "早口" else SLOW, c[m.end():]
            if re.match(r".{0,4}" + NOT + r"|(?:すぎ|過ぎ)", rest):
                continue
            # ゆったりは、歌い方の話だけ（「ゆったりした雰囲気」「ゆっくり始まる」などは、下の番号ごとの確認で見る）
            if en == SLOW and not re.match(r"(?:と|に|め|めに|した|とした|な)?\s*(?:$|歌|唄|うた|ボーカル|ヴォーカル|した?歌|で$|、" + (r"|で(?!き)" if re.search(LIST, c[done:m.start()]) else "") + r")", rest):
                continue
            head, done = c[done:m.start()], m.end()
            last = re.findall(LIST, head)
            at = ["last"] if last and re.fullmatch(r"大サビ|ラスサビ|落ちサビ|最後のサビ", last[-1]) else where(head, subject) or list(subject) or [None]
            if any(isinstance(w, tuple) and w[0] not in SUNG for w in at):
                raise OrderError("早口・ゆったりにする区切りは、Aメロ・Bメロ・サビ・Cメロから選んでください")
            for w in at:
                if out.get(w, en) != en:
                    raise OrderError("同じ所に「早口」と「ゆったり」の両方が書かれています。どちらかにするか、「Aメロは早口、サビはゆったり」のように分けて書いてください")
                out[w] = en
    return out


def speed_plan(speed):
    """{区切り: "fast" | "slow"}（worker/speed_frame.py の枠をかける区切り。"verse:1" は 1 番目だけ）。場所が書かれていなければ、早口は A メロ、ゆったりは歌のある区切り全部。
    （早口の市販曲も、全部の区切りが早口ではない。README「歌の早口度合い」）"""
    out = {n: "slow" for n in SUNG} if speed.get(None) == SLOW else {"verse": "fast"} if speed.get(None) == FAST else {}
    for w, en in sorted(((w, en) for w, en in speed.items() if isinstance(w, tuple)), key=lambda x: x[0][1] > 0):
        if not w[1] or out.get(w[0]) != ("fast" if en == FAST else "slow"):
            out[w[0] + (f":{w[1]}" if w[1] else "")] = "fast" if en == FAST else "slow"
    return out   # 「ラスサビだけ」は、何回目か決まらないので、枠はかけずに言葉だけで伝える


def read(text, full=None):
    """頼んだ文から、決まった英語で入れる指示を読み取る。full: キーと BPM を取り除く前の文。{"clauses": [...], "length": 秒か None, "fixed": [(日本語, 英語)]}"""
    cl = clauses(text)
    fixed = []

    def add(ja, en):
        if en not in [e for _, e in fixed]:
            fixed.append((ja, en))
    sec = find_length(cl)
    if sec:
        add(f"長さ {sec // 60}分" + (f"{sec % 60}秒" if sec % 60 else ""), length_text(sec))
    # キーの言葉を取り除いた文では「1番のサビだけA♭メジャーで早口」の場所も消えるので、速さと音域は元の文（full）から読む
    speed = speeds(full or text)
    for w, en in speed.items():
        add("早口" if en == FAST else "ゆったり", (en + " " + ("" if w is None else "in the final chorus" if w == "last" else place_en(*w))).strip())
    for c in cl:
        for m in re.finditer(r"(男女|男性|女性|男声|女声|男の人|女の人)[^、]{0,4}?(?:ボーカル|ヴォーカル|歌|声|ツイン|デュエット)|(男声|女声)", c):
            if re.match(r".{0,4}" + NOT, c[m.end():]):
                continue
            g = m.group(1) or m.group(2)
            if g.startswith("男"):
                add("男性の声", MALE)
            if g.startswith("女") or g == "男女":
                add("女性の声", FEMALE)
        left = c
        for p, en in INSTRUMENTS:
            for m in re.finditer(p, left):
                if not re.match(r"(?:[とや・&＆][^とや・&＆]{1,10}?)*?[^とや・&＆]{0,6}?" + NOT, c[m.end():]):
                    add(re.sub(r"\s", "", m.group(0)), en)
            left = re.sub(p, lambda m: "□" * len(m.group(0)), left)
    return {"clauses": cl, "length": sec, "fixed": fixed, "speed": speed_plan(speed), "range_only": range_only(full or text)}


def range_only(text):
    """「1番のAメロだけ参考曲の音域に合わせて」のように、歌の高さを合わせる区切りを選んだ指示。[{"part", "no"}]（no 0 は全部の回）。なければ None"""
    out = []
    for s in re.split(r"[。\n!！]", norm(text)):
        if not re.search(_PITCH, s) or not re.search(r"参考|合わせ|あわせ|同じ|そろえ|揃え", s):
            continue
        for m in ONLY.finditer(s):
            rest = m.group(2).strip()
            if rest and not re.search(_PITCH + r"|参考|合わせ|あわせ|同じ|そろえ|揃え", rest):
                continue   # 「Aメロだけ早口で」など、高さの話ではない
            if re.search(r"(?:合わせ|あわせ|そろえ|揃え)(?:なく|ない|ず)", s[m.start():]):
                raise OrderError("音域を合わせない区切りではなく、合わせる区切りの方を書いてください（例:「AメロとBメロだけ参考曲の音域に合わせて」）")
            for part, no in places(m.group(1)):
                if part not in SUNG:
                    raise OrderError("歌の高さを参考曲に合わせる区切りは、Aメロ・Bメロ・サビ・Cメロから選んでください")
                if {"part": part, "no": no} not in out:
                    out.append({"part": part, "no": no})
    return out or None


def has(style, phrase):
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(phrase) + r"(?![A-Za-z0-9])", style, re.I) is not None


def ask_text(o):
    """Claude に渡す文（決まった英語と、番号を付けた指示）"""
    t = ""
    if o["fixed"]:
        t += "\n\n必ず入れる英語（曲調の指示 style に、この英語を一字も変えずに入れる。言い換え・省略は不可）:\n" + "\n".join(f"- {ja}: {en}" for ja, en in o["fixed"])
    if o["clauses"]:
        t += ("\n\nユーザーの指示の一覧（1 つも落とさない。orders に、番号ごとに、style に書いた英語の語句を style の文字のまま全部入れる。"
              "1 つの番号に指示が 2 つ以上あれば、全部の英語を並べる。歌詞の内容についての指示だけ、in_lyrics を true にして english は空にする）:\n"
              + "\n".join(f"{i}. {c}" for i, c in enumerate(o["clauses"], 1)))
    return t


SCHEMA = {"type": "array", "items": {"type": "object", "properties": {
    "no": {"type": "integer"}, "english": {"type": "array", "items": {"type": "string"}}, "in_lyrics": {"type": "boolean"}},
    "required": ["no", "english", "in_lyrics"], "additionalProperties": False}}


def problems(o, style, answers):
    """抜け・食い違いの一覧（日本語）。空なら合格"""
    bad = []
    for ja, en in o["fixed"]:
        if not has(style, en):
            bad.append(f"「{ja}」が入っていません（必要な英語: {en}）")
    rest = style
    if o["length"]:
        rest = re.sub(re.escape(length_text(o["length"])), " ", rest, flags=re.I)
    t = re.search(TIME_EN, rest, re.I)
    if t:
        bad.append(f"頼んでいない長さ「{t.group(0).strip()}」が入っています")
    ens = [e for _, e in o["fixed"]]
    if MALE in ens and FEMALE not in ens and re.search(r"\bfemale\b", style, re.I):
        bad.append("頼んだのは男性の声だけなのに、女性の声（female）が入っています")
    if FEMALE in ens and MALE not in ens and re.search(r"\bmale\b", style, re.I):
        bad.append("頼んだのは女性の声だけなのに、男性の声（male）が入っています")
    by = {}
    for a in answers or []:
        by.setdefault(a.get("no"), []).append(a)
    for i, c in enumerate(o["clauses"], 1):
        en = [e.strip() for a in by.get(i, []) for e in a.get("english") or [] if e.strip()]
        if not en:
            if not any(a.get("in_lyrics") for a in by.get(i, [])):
                bad.append(f"「{c}」が入っていません")
            continue
        for e in en:
            if not has(style, e):
                bad.append(f"「{c}」の英語「{e}」が、指示文にありません")
    return bad


def table(o, answers):
    """画面に出す、日本語と英語の対応"""
    by = {}
    for a in answers or []:
        by.setdefault(a.get("no"), []).append(a)
    rows = []
    for i, c in enumerate(o["clauses"], 1):
        en = [e.strip() for a in by.get(i, []) for e in a.get("english") or [] if e.strip()]
        rows.append({"ja": c, "en": ", ".join(en) if en else "（歌詞に反映）"})
    return rows
