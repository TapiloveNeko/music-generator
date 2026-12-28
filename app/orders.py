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
SECTION_EN = [(r"[AＡa]\s*メロ", "in the verses"), (r"[BＢb]\s*メロ", "in the pre-choruses"), (r"大サビ|ラスサビ|落ちサビ", "in the final chorus"),
              (r"サビ", "in the choruses"), (r"[CＣcDＤd]\s*メロ|ブリッジ", "in the bridge")]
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


def speed_plan(speed):
    """{区切り: "fast" | "slow"}（worker/speed_frame.py の枠をかける区切り）。場所が書かれていなければ、早口は A メロ、ゆったりは歌のある区切り全部。
    （早口の市販曲も、全部の区切りが早口ではない。README「歌の早口度合い」）"""
    where = {"in the verses": "verse", "in the pre-choruses": "pre-chorus", "in the choruses": "chorus", "in the bridge": "bridge"}
    out = {}
    if "in the final chorus" in speed:   # 「ラスサビ」は「サビ」としても読まれるので外す
        speed = {k: v for k, v in speed.items() if k != "in the choruses"}
    if speed.get("") == SLOW:
        out = {n: "slow" for n in where.values()}
    elif speed.get("") == FAST:
        out = {"verse": "fast"}
    for w, en in speed.items():
        if w in where:   # 「ラスサビだけ」は、サビを 1 つだけ変えられないので、枠はかけずに言葉だけで伝える
            out[where[w]] = "fast" if en == FAST else "slow"
    return out


def read(text):
    """頼んだ文から、決まった英語で入れる指示を読み取る。{"clauses": [...], "length": 秒か None, "fixed": [(日本語, 英語)]}"""
    cl = clauses(text)
    fixed = []

    def add(ja, en):
        if en not in [e for _, e in fixed]:
            fixed.append((ja, en))
    sec = find_length(cl)
    if sec:
        add(f"長さ {sec // 60}分" + (f"{sec % 60}秒" if sec % 60 else ""), length_text(sec))
    speed = {}   # どこを → 早口か、ゆったりか
    for c in cl:
        for word, en, ja in ((r"早口", FAST, "早口"), (r"ゆったり|ゆっくり", SLOW, "ゆったり")):
            for m in re.finditer(word, c):
                rest = c[m.end():]
                if re.match(r".{0,4}" + NOT, rest):
                    continue
                # ゆったりは、歌い方の話だけ（「ゆったりした雰囲気」「ゆっくり始まる」などは、下の番号ごとの確認で見る）
                if en == SLOW and not re.match(r"(?:と|に|め|めに|した|とした|な)?\s*(?:$|歌|唄|うた|ボーカル|ヴォーカル|した?歌|で$)", rest):
                    continue
                wh = [e for p, e in SECTION_EN if re.search(p, c[:m.start()])]
                for w in wh or [""]:
                    if speed.get(w, en) != en:
                        raise OrderError("同じ所に「早口」と「ゆったり」の両方が書かれています。どちらかにするか、「Aメロは早口、サビはゆったり」のように分けて書いてください")
                    speed[w] = en
                    add(ja, (en + " " + w).strip())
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
    return {"clauses": cl, "length": sec, "fixed": fixed, "speed": speed_plan(speed)}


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
