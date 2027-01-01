"""頼んだ文から、区切りごとのキー（例「AメロはFマイナー、Bメロとサビは G#マイナー」「1番のサビだけA♭メジャー、ほかはFマイナー」）を読み取る（AI は使わない）

読み取れない・決められないときは KeyPlanError（曲を作る前に、入力欄の下に赤字で出す）。
"""
import re

import orders
import pitch_range

ORDER = [n for _, n in orders.PART]
NAME_JA = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "interlude": "間奏", "outro": "アウトロ"}
LIST = orders.LIST   # 「1番のAメロ」「2番と3番のサビ」も読む（音域・速さと同じ読み方）
BEFORE = re.compile(r"(" + LIST + r")\s*(?P<p>(?:だけ|のみ|から|の時|のとき|では|には|は|が|を|も|で|に|の|:|：|=|＝|→|\s|キー)*)[（(「]?\s*$")
AFTER = re.compile(r"^\s*の\s*(" + LIST + r")")
REST = re.compile(r"(?:(?:それ以外|その他|そのほか|ほか|他|残り|以外|基本|メイン|全体|元のキー|もとのキー)(?:の\s*(?:区切り|部分|ところ|所|キー))?\s*(?:は全部|は|が|も|の|:|：)*\s*)?$")
EXAMPLE = "「AメロはFマイナー、BメロとサビはG#マイナー」のように、区切りごとに書いてください"

LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
JP_LETTER = {"ハ": "C", "ニ": "D", "ホ": "E", "ヘ": "F", "ト": "G", "イ": "A", "ロ": "B"}
SHARP = ("#", "♯", "sharp", "シャープ", "嬰")
FLAT = ("b", "♭", "flat", "フラット", "変")
ACC = r"(#|♯|b|♭|(?i:sharp|flat)|シャープ|フラット)?"
KEY_PATTERNS = [
    # G major / Gメジャー / E minor / Eマイナー / F#m / E♭m / Bb maj
    re.compile(r"(?<![A-Za-z])([A-G])\s*" + ACC + r"\s*((?i:major|minor|maj|min)(?![A-Za-z])|メジャー|マイナー|m(?![A-Za-z]))"),
    # ト長調 / 嬰ヘ短調 / 変ロ長調
    re.compile(r"(嬰|変)?([ハニホヘトイロ])(長調|短調)"),
]


class KeyPlanError(ValueError):
    pass


def find_keys(text):
    """文の中のキー [(始まり, 終わり, (主音の番号, "major" | "minor"))]"""
    out = []
    for m in KEY_PATTERNS[0].finditer(text):
        letter, acc, sc = m.group(1), m.group(2) or "", m.group(3).lower()
        shift = 1 if acc.lower() in SHARP else -1 if acc.lower() in FLAT else 0
        out.append((*m.span(), ((LETTER[letter] + shift) % 12, "minor" if sc in ("minor", "min", "マイナー", "m") else "major")))
    for m in KEY_PATTERNS[1].finditer(text):
        shift = 1 if m.group(1) == "嬰" else -1 if m.group(1) == "変" else 0
        out.append((*m.span(), ((LETTER[JP_LETTER[m.group(2)]] + shift) % 12, "major" if m.group(3) == "長調" else "minor")))
    return out


def asked(text):
    """相談の発言で「サビだけA♭メジャーにして」のように頼まれた、区切りごとのキー {区切り: 楽譜に書くキーの名前}。
    「サビがA♭メジャーになってる」のような、頼みごとではない文は読まない。決められなければ空"""
    import abc_edit
    out = {}
    for s in re.split(r"[。\n!！?？]", text or ""):
        found = [k for k in find_keys(s) if re.match(r"\s*(?:に(?!な(?:っ|る))|で|へ|、|,|$)", s[k[1]:])]
        try:
            plan = read(s, found, partial=True)["plan"] or {}
        except KeyPlanError:
            continue
        out.update({n: abc_edit.key_name(t, sc == "minor") for n, (t, sc) in plan.items()})
    return out


def _names(text):
    """区切りの並び → plan の名前（番号つきは "chorus:2"）"""
    try:
        return [pitch_range.part_key(p, no) for p, no in orders.places(text)]
    except orders.OrderError as e:
        raise KeyPlanError(str(e)) from None


def read(text, found, partial=False):
    """found: [(始まり, 終わり, キー)]（文の中のキー。書かれた順）。partial: ほかの区切りのキーが書かれていなくてもよい（相談。元の曲のキーがある）。
    {"main": 楽譜の頭のキー, "plan": {区切り: キー} か None, "spans": 文から取り除く範囲} を返す"""
    if not found:
        return {"main": None, "plan": None, "spans": []}
    found, text = sorted(found), orders.norm(text)   # 全角の数字を半角に（長さは変わらない）
    items, prev = [], 0
    for i, (a, b, key) in enumerate(found):
        m = BEFORE.search(text[prev:a])
        names, start = [], a
        if m:
            if "から" in m.group("p"):
                raise KeyPlanError(f"「{m.group(0).strip()}」では、どの区切りまでそのキーか決められません。{EXAMPLE}")
            names, start = _names(m.group(1)), prev + m.start()
        else:
            m = AFTER.match(text[b:found[i + 1][0] if i + 1 < len(found) else len(text)])
            if m:   # 「Fマイナーのサビ」
                names, b = _names(m.group(1)), b + m.end()
        items.append([names, key, start, b])
        prev = b
    # 「サビで F マイナーから G#マイナーに」: 前のキーが元のキーで、区切りは後のキーに付く
    for x, y in zip(items, items[1:]):
        if re.fullmatch(r"\s*(?:から|→|->|⇒)\s*", text[x[3]:y[2]]) and x[0] and not y[0]:
            x[0], y[0] = [], x[0]
    base = list(dict.fromkeys(k for n, k, _, _ in items if not n))
    if len(base) > 1:
        raise KeyPlanError("キーが 2 つ以上書かれていますが、どの区切りがどのキーか分かりません。" + EXAMPLE)
    plan = {}
    for names, key, _, _ in items:
        for n in names:
            if plan.get(n, key) != key:
                raise KeyPlanError(f"{pitch_range.part_ja(n, NAME_JA)}のキーが 2 つ書かれています。1 つにしてください")
            plan[n] = key
    spans = []
    for i, (names, _, a, b) in enumerate(items):
        if not names:   # 「ほかは F マイナー」の「ほかは」も取り除く
            a = REST.search(text[:a]).start()
        if i:           # 「F マイナーから G#マイナーに」の「から」も取り除く
            q = re.search(r"(?:から|→|->|⇒)\s*$", text[items[i - 1][3]:a])
            a = items[i - 1][3] + q.start() if q else a
        t = re.match(r"\s*(?:に|へ|で)?\s*転調(?:(?:する|して|した|させる|させて|させた|し)(?:ください|ほしい|欲しい)?)?", text[b:])
        spans.append((a, b + (t.end() if t else 0)))
    if not plan:
        return {"main": base[0], "plan": None, "spans": spans}
    if partial:
        return {"main": base[0] if base else None, "plan": plan, "spans": spans}
    lone = [n for n in plan if pitch_range.split(n)[1] and pitch_range.split(n)[0] not in plan]
    if lone and not base:   # 「1番のサビはA♭メジャー」だけでは、2番のサビのキーが決まらない
        raise KeyPlanError(f"{'・'.join(pitch_range.part_ja(n, NAME_JA) for n in lone)}のキーだけが書かれています。ほかの区切りのキーも書いてください（例:「1番のサビはA♭メジャー、ほかはFマイナー」）")
    if base:   # 「ほかは F マイナー」: 書いていない区切りは全部そのキー
        plan = {**{n: base[0] for n in ORDER}, **plan}
        plan = {n: k for n, k in plan.items() if not pitch_range.split(n)[1] or k != plan[pitch_range.split(n)[0]]}
        main = base[0]
    else:
        main = next(plan[n] for n in ORDER if n in plan)
    if len(set(plan.values())) == 1:
        if base or {"verse", "chorus"} <= set(plan):   # 全部同じキーなら、ふつうの指定
            return {"main": main, "plan": None, "spans": spans}
        raise KeyPlanError(f"{'・'.join(NAME_JA[n] for n in ORDER if n in plan)}のキーだけが書かれています。ほかの区切りのキーも書いてください（例:「サビはG#マイナー、ほかはFマイナー」）")
    return {"main": main, "plan": plan, "spans": spans}


def text_of(plan, main, name):
    """画面に出す書き方。name: キー → 名前。例「Fマイナー（Bメロ・サビ: A♭マイナー）」"""
    if not plan:
        return name(main)
    by = {}
    for n in sorted(plan, key=lambda k: (ORDER.index(pitch_range.split(k)[0]), pitch_range.split(k)[1])):
        if plan[n] != (plan.get(pitch_range.split(n)[0], main) if pitch_range.split(n)[1] else main):
            by.setdefault(plan[n], []).append(pitch_range.part_ja(n, NAME_JA))
    return name(main) + "（" + "、".join("・".join(v) + ": " + name(k) for k, v in by.items()) + "）"


def missing(plan, main, lyrics):
    """元のキーから変える区切りのうち、歌詞に見出しがないもの（日本語の名前）"""
    import section_keys
    have = set(section_keys.lyric_names(lyrics))
    return [NAME_JA[n] for n in ("verse", "pre-chorus", "chorus", "bridge") if (plan or {}).get(n, main) != main and n not in have] + pitch_range.parts_missing(plan, lyrics, NAME_JA)
