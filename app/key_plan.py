"""頼んだ文から、区切りごとのキー（例「AメロはFマイナー、Bメロとサビは G#マイナー」）を読み取る（AI は使わない）

読み取れない・決められないときは KeyPlanError（曲を作る前に、入力欄の下に赤字で出す）。
"""
import re

SECS = [(r"イントロ", "intro"), (r"[AＡaａ]\s*メロ", "verse"), (r"[BＢbｂ]\s*メロ", "pre-chorus"), (r"サビ", "chorus"),
        (r"(?:[CＣcｃDＤdｄ]\s*メロ|ブリッジ)", "bridge"), (r"(?:間奏|(?:ギター)?ソロ)", "interlude"), (r"(?:アウトロ|エンディング)", "outro")]
ORDER = [n for _, n in SECS]
NAME_JA = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "interlude": "間奏", "outro": "アウトロ"}
ONE_ONLY = r"(?:(?:\d+|[一二三四五最])\s*(?:番|回目|つ目|後|初)\s*の?\s*|大|ラス|落ち)"
SEC = r"(?:" + ONE_ONLY + r")?(?:" + "|".join(p for p, _ in SECS) + r")"
LIST = SEC + r"(?:\s*(?:と|や|・|、|,|，|/|／|＆|&|\+|＋)\s*" + SEC + r")*"
BEFORE = re.compile(r"(" + LIST + r")\s*(?P<p>(?:だけ|のみ|から|の時|のとき|では|には|は|が|を|も|で|に|の|:|：|=|＝|→|\s|キー)*)[（(「]?\s*$")
AFTER = re.compile(r"^\s*の\s*(" + LIST + r")")
REST = re.compile(r"(?:(?:それ以外|その他|そのほか|ほか|他|残り|以外|基本|メイン|全体|元のキー|もとのキー)(?:の\s*(?:区切り|部分|ところ|所|キー))?\s*(?:は全部|は|が|も|の|:|：)*\s*)?$")
EXAMPLE = "「AメロはFマイナー、BメロとサビはG#マイナー」のように、区切りごとに書いてください"


class KeyPlanError(ValueError):
    pass


def _names(text):
    m = re.search(ONE_ONLY + r"(?:" + "|".join(p for p, _ in SECS) + r")", text)
    if m:
        raise KeyPlanError(f"「{m.group(0)}」だけのキーは指定できません。Aメロ・Bメロ・サビなど、同じ名前の区切りは全部同じキーになります")
    return [n for p, n in SECS if re.search(p, text)]


def read(text, found):
    """found: [(始まり, 終わり, キー)]（文の中のキー。書かれた順）。
    {"main": 楽譜の頭のキー, "plan": {区切り: キー} か None, "spans": 文から取り除く範囲} を返す"""
    if not found:
        return {"main": None, "plan": None, "spans": []}
    found = sorted(found)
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
                raise KeyPlanError(f"{NAME_JA[n]}のキーが 2 つ書かれています。1 つにしてください")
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
    if base:   # 「ほかは F マイナー」: 書いていない区切りは全部そのキー
        plan = {n: plan.get(n, base[0]) for n in ORDER}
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
    for n in ORDER:
        if n in plan and plan[n] != main:
            by.setdefault(plan[n], []).append(NAME_JA[n])
    return name(main) + "（" + "、".join("・".join(v) + ": " + name(k) for k, v in by.items()) + "）"


def missing(plan, main, lyrics):
    """元のキーから変える区切りのうち、歌詞に見出しがないもの（日本語の名前）"""
    import section_keys
    have = set(section_keys.lyric_names(lyrics))
    return [NAME_JA[n] for n in ("verse", "pre-chorus", "chorus", "bridge") if (plan or {}).get(n, main) != main and n not in have]
