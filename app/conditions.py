"""相談で決まった条件を、AI ではなくアプリが持つ（2027-01-01 ユーザー「なんで勝手に外されたの？」「絶対に守るように」）

前は、AI が返事のたびに決まった条件を全部書き写す決まりだった。AI（Gemini）が書き落とすと、メロディー・キー・タイトルなどの条件が提案から消え、
そのまま作り直せる状態になっていた。今は:
  - 直前の提案（直す操作 ops・内容 details・指示の要約 instructions）を「決まっている条件」として、番号を付けて AI に見せる
  - AI が書くのは、新しく足すもの・変えるものだけ。書かれなかった条件は、アプリがそのまま残す
  - 外す・変えるには、根拠になるユーザーの発言をそのまま写させる（released）。その文が本当に発言にあるかをここで照合し、なければ外さない
歌・BGM の両方の相談で使う（claude_bridge.chat / bgm_chat）
"""
import json
import re

# 内容（details）の言葉と、その内容を実行する操作。食い違い（内容だけ外して操作が残る）を見つけるのに使う
WORDS = (("tempo", r"テンポ|BPM"), ("key", r"キー(?!ワード|ボード)"), ("title", r"タイトル"), ("pace", r"早口|ゆったり"))
_SEC_KEY = re.compile(r"(?:[A-DＡ-Ｄ]メロ|サビ|イントロ|間奏|アウトロ).{0,20}(?:キー|メジャー|マイナー|転調)|(?:キー|メジャー|マイナー).{0,12}(?:[A-DＡ-Ｄ]メロ|サビ)")   # 区切りごとのキー（section_key）の話
WHOLE = ("rewrite", "notes", "entry", "melody")   # メロディーを全部作り直す（new_melody）と一緒には使えない操作
RELEASED = {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "ops": {"type": "array", "items": {"type": "string"}}, "quote": {"type": "string"}},
    "required": ["id", "ops", "quote"], "additionalProperties": False}}

RULES = """

■ 決まっている条件はアプリが持っている（下の「決まっている条件」。番号つき）:
- あなたが書かなくても、アプリが全部そのまま残す。ops・details には、今回の発言で新しく足すもの・変えるものだけを書く（残る条件は書き写さない）。
- 条件を外す・変えるのは、ユーザーがそう言ったときだけ。そのときは released に 1 件ずつ書く:
  {"id": "K3", "ops": ["tempo"], "quote": "テンポはやっぱり130で"}
  - id: 外す・変える条件の番号（K…）。その条件を変えるなら、新しい内容を details に、新しい操作を ops に書く
  - ops: その条件を実行している操作の種類（「使っている操作」の type）。操作を外す・中身を変えるなら必ず書く。操作は変わらないなら空の配列
  - quote: 根拠になるユーザーの発言の一部を、一字一句そのまま写す。アプリが発言と照合し、見つからなければ外さない。自分の言葉で書かない
- 歌詞を直してと言われたときは、released はいらない。新しい歌詞の全文を lyrics の操作に書く。歌詞の直しだけを頼まれたなら、ops は lyrics だけでよい
- 番号のない操作（曲調の全文など）を変えるときは、id は空の文字列にして、ops と quote を書く
- ユーザーが触れていない条件には手を付けない。歌詞の直しを頼まれただけなら、メロディー・キー・テンポ・曲調・タイトルはそのまま残る
- instructions_ja も、今回足す・変わる指示だけでよい（前からの指示はアプリが残す）
"""


def norm(t):
    return re.sub(r"[\s、。・,.!！?？「」『』（）()〜~ー\-]", "", str(t or "")).lower()


def _grams(t):
    return {t[i:i + 2] for i in range(len(t) - 1)}


def sim(a, b):
    """2 つの文の近さ（0〜1）。数字が違えば別の内容とみなす"""
    a, b = norm(re.sub(r"（[^）]*）", "", str(a))), norm(re.sub(r"（[^）]*）", "", str(b)))
    if a == b:
        return 1.0
    na, nb = re.findall(r"\d+", a), re.findall(r"\d+", b)
    if na and nb and set(na) != set(nb):
        return 0.0
    A, B = _grams(a), _grams(b)
    return 2 * len(A & B) / (len(A) + len(B)) if A and B else 0.0


def body(it):
    """details の 1 行の中身"""
    return it.get("text") or (f"{it.get('before')} → {it.get('after')}" if it.get("before") or it.get("after") else "")


def about(text):
    """内容の 1 行（区切りの名前も含む）が、どの操作の話か"""
    if _SEC_KEY.search(text):
        return {"section_key"} | {w for w, pat in WORDS if w != "key" and re.search(pat, text)}
    return {w for w, pat in WORDS if re.search(pat, text)}


def rows(details):
    """details を [(見出し, 区切りの名前, 行)] に。区切りの名前は、その区切りの最初の行にだけ書いてある"""
    out = []
    for g in details or []:
        sec = ""
        for it in g.get("items") or []:
            sec = it.get("section") or sec
            if body(it) and not it.get("removed"):
                out.append((g.get("title") or "", sec, dict(it, section="")))
    return out


def build(rs):
    """rows の逆。同じ見出し・同じ区切りをまとめる"""
    groups = {}
    for title, sec, it in rs:
        groups.setdefault(title, {}).setdefault(sec, []).append(it)
    return [{"title": t, "items": [dict(it, section=sec if k == 0 else "") for sec, its in secs.items() for k, it in enumerate(its)]} for t, secs in groups.items()]


def op_key(o):
    """同じ所への同じ種類の操作か"""
    return (o.get("type"), o.get("part") or ("only" if o.get("only") else ""), int(o.get("no") or 0), tuple(sorted(o.get("sections") or [])),
            tuple(sorted((c.get("section", -1), c.get("index", -1)) for c in o.get("changes") or [])))


def same_op(a, b):
    c = lambda o: json.dumps({k: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v for k, v in o.items() if v not in ("", [], None)}, sort_keys=True, ensure_ascii=False)
    return c(a) == c(b)


def whole_melody(ops):
    return any(o.get("type") == "new_melody" and not o.get("sections") for o in ops)


def fold(props):
    """この曲の相談で出た提案を、1 つの「決まっている条件」にまとめる。(条件, 戻した条件の数)
    props: 古い順の [{"ops", "details", "instructions", "kept"}]。kept は、この仕組みで作った提案（条件がそろっている）の印。
    この仕組みより前の提案は、AI が書き落とした条件が抜けているので、それより前の提案にあったものを戻す"""
    props = [p for p in props or [] if p.get("ops")]
    if not props:
        return None, 0
    start = max([i for i, p in enumerate(props) if p.get("kept")], default=0)
    cur = {k: props[start].get(k) for k in ("ops", "details", "instructions")}
    back = 0
    for p in props[start + 1:]:
        keys = {op_key(o) for o in p["ops"]}
        full = whole_melody(p["ops"])
        lost = [o for o in cur["ops"] if op_key(o) not in keys and not (full and o.get("type") in WHOLE) and not (o.get("type") == "new_melody" and any(q.get("type") in WHOLE for q in p["ops"]))]
        new = rows(p.get("details"))
        gone = [r for r in rows(cur["details"]) if not any(sim(body(r[2]), body(n[2])) >= .55 for n in new) and not _lyric_row(r)]
        back += len(gone)
        cur = {"ops": lost + list(p["ops"]), "details": build(gone + new), "instructions": merge_lines(cur["instructions"], p.get("instructions"), [])}
    return cur, back


def _lyric_row(r):
    """歌詞の行そのものを写した内容（前 → 後）か。歌詞は全文を別に出すので、条件としては持たない"""
    return "歌詞" in r[0] and bool(r[2].get("before") and r[2].get("after"))


def numbered(cond):
    return [(f"K{i + 1}", *r) for i, r in enumerate(r for r in rows(cond["details"]) if not _lyric_row(r))]


def text(cond):
    """AI に見せる「決まっている条件」"""
    if not cond:
        return "\n\n決まっている条件: まだない（この曲では、まだ提案を出していない）"
    ops = [o for o in cond["ops"] if o.get("type") != "lyrics"]
    ly = next((o["lyrics"] for o in cond["ops"] if o.get("type") == "lyrics" and o.get("lyrics")), "")
    return ("\n\n決まっている条件（アプリが残す。外す・変えるときだけ released に書く）:\n" + "\n".join(f"{i}【{t}】{s + '｜' if s else ''}{body(it)}" for i, t, s, it in numbered(cond))
            + "\n使っている操作: " + json.dumps(ops, ensure_ascii=False)
            + (f"\n今の歌詞案の全文（あなたが前に書いたもの。操作の種類は lyrics）:\n{ly}" if ly else ""))


def merge_lines(old, new, gone):
    """指示の要約（1 行 1 つ）。前の行は、新しい行に言い換えられたか、外したもの（gone）でない限り残す"""
    ls = lambda t: [l.strip() for l in str(t or "").split("\n") if l.strip()]
    n = ls(new)
    keep = [l for l in ls(old) if not any(sim(l, x) >= .55 for x in n) and not any(sim(l, g) >= .35 for g in gone)]
    return "\n".join(keep + n)


LYRIC_ASK = re.compile(r"歌詞|韻|言葉|ことば|フレーズ|セリフ|作詞|日本語|英語|(Aメロ|Bメロ|Cメロ|サビ).{0,12}(行|文字|ダサ|ださ)|小学")
LYRIC_KEEP = re.compile(r"歌詞は?(そのまま|変えな|変えるな|いじる?な|このまま|触る?な|今のまま|OK|おっけ|オッケ|いい感じ|それでいい)")

LYRIC_SHOW = re.compile(r"(見せ|みせ|見た|みた|提示|表示|出せ|出して|教えて|確認)")
LYRIC_EDIT = re.compile(r"直し|直せ|直す|変え|変わ|変更|書き|書い|作り|作っ|増や|減ら|足し|踏|合わせ|修正|に(して|しろ)|ダサ|ださ|もっと")


def asks_lyrics(said):
    """歌詞を直してと言われたか。「歌詞の全文を見せて」だけの所は数えない（2027-01-01: 見せてと言っただけで、AI が歌詞を書き換えていた）"""
    if any(LYRIC_KEEP.search(t) for t in said):
        return False
    return any(LYRIC_ASK.search(c) and (LYRIC_EDIT.search(c) or not LYRIC_SHOW.search(c)) for t in said for c in re.split(r"[。、！？!?\n]|あと|それと", t))


def apply(cond, out, said, lyrics_free=False):
    """AI の返事 out に、決まっている条件を合わせる。(合わせた返事, 誤りの文の一覧)。said: 提案のあとのユーザーの発言。
    誤りがあっても、合わせた返事は「根拠のない変更を外した」使える形になっている。lyrics_free: 歌詞の量などでアプリが歌詞の書き直しを頼んだ"""
    if not cond:
        return dict(out, released=[]), []
    bad, ok, quoted = [], {}, set()
    # 歌詞を直してと言われたか。これは AI の書く根拠によらず、アプリがユーザーの発言から決める（2027-01-01: 根拠の書き方が合わず、書き直した歌詞まで外していた）
    lyrics_free = lyrics_free or asks_lyrics(said)
    said_ = [norm(s) for s in said]
    ks = {k[0]: k for k in numbered(cond)}
    for r in out.get("released") or []:
        q = norm(r.get("quote"))
        if len(q) < 2 or not any(q in s for s in said_):
            bad.append(f"released の {r.get('id')} の quote「{r.get('quote')}」は、ユーザーの新しい発言にありません。発言をそのまま写すか、外すのをやめる")
            continue
        quoted |= set(r.get("ops") or [])
        if r.get("id") in ks:
            ok[r["id"]] = r["quote"]
            left = [w for w in sorted(about(ks[r["id"]][2] + body(ks[r["id"]][3]))) if w not in (r.get("ops") or []) and any(o.get("type") == w for o in cond["ops"])]
            if left:
                bad.append(f"{r['id']} を外しましたが、それを実行する操作（{'・'.join(left)}）が残っています。操作も外す・変えるなら released の ops に書く")
        elif not r.get("ops"):   # 番号のない条件（歌詞など）は、操作の種類だけで足りる
            bad.append(f"released の {r.get('id')} という番号の条件はありません")
    new = {op_key(o): o for o in out.get("ops") or []}
    ops = []
    for o in cond["ops"]:
        k, t = op_key(o), o.get("type")
        n = new.pop(k, None)
        free = t in quoted or t == "lyrics" and lyrics_free
        if n is not None and not same_op(n, o) and not free:
            bad.append(f"操作 {t} の中身を、決まっている条件から変えていますが、根拠になるユーザーの発言が released にありません。変えないなら ops に書かない。変えるなら、その条件の番号・操作の種類・発言を released に書く")
            n = None
        if n is not None:
            ops.append(n)
        elif not free or t == "lyrics":   # 歌詞の操作は、外すと元の歌詞に戻ってしまうので、書き直したものが来るまで前の案を残す
            ops.append(o)
    added = list(new.values())
    if whole_melody(ops) and any(o.get("type") in WHOLE for o in added) or whole_melody(added) and any(o.get("type") in WHOLE for o in ops):
        bad.append("メロディーを全部作り直す操作（new_melody）と、一部だけを直す操作（rewrite・notes・entry・melody）が両方あります。どちらかをやめるなら、根拠の発言と操作の種類を released に書く")
        added = [o for o in added if o.get("type") not in WHOLE and not (o.get("type") == "new_melody" and not o.get("sections"))]
    kept = [k for k in ks.values() if k[0] not in ok]
    for w, _pat in WORDS[:3]:   # 「テンポは据え置き」と決まっているのに、テンポを変える操作を新しく足した
        k = next((k for k in kept if w in about(k[2] + body(k[3]))), None)
        if k and w not in quoted and any(o.get("type") == w for o in added):
            bad.append(f"操作 {w} は、決まっている条件 {k[0]}「{body(k[3])}」と食い違います。根拠になるユーザーの発言があるなら released に書き、なければ ops から外す")
            added = [o for o in added if o.get("type") != w]
    fresh = [r for r in rows(out.get("details")) if not _lyric_row(r) and not any(sim(body(r[2]), body(k[3])) >= .7 for k in kept)]
    rs = [(k[1], k[2], dict(k[3], new=False)) for k in kept] + [(t, s, dict(it, new=True)) for t, s, it in fresh]
    gone = [{"title": ks[i][1], "section": ks[i][2], "text": body(ks[i][3]), "quote": q} for i, q in ok.items()]
    return dict(out, ops=ops + added, details=build(rs), released=gone, instructions_ja=merge_lines(cond["instructions"], out.get("instructions_ja"), [g["text"] for g in gone])), bad
