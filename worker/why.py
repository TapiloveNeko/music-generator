"""曲ができなかった理由を、記録（log.txt）から日本語にする（2026-12-31 ユーザー「理由明示しろ」）。
Kaggle・Modal の結果のまとめ（modal_yue2.merge）と、アプリ（app/server.py）の両方が使う"""
import re

ERR = re.compile(r"^(?:[\w]+\.)*\w*(?:Error|Exception|Mismatch|Failed|Interrupt)\b(?::\s*(.*))?$", re.M)


SCORE_ERRORS = [   # abc_tools.py の誤りの文 → 日本語（上から順に見る）
    (r"tie changes|tie enters", "音をつなぐ記号の先が、別の高さか休みになっていた"),
    (r"unresolved tie", "音をつなぐ記号のまま、続きの音がなく終わっていた"),
    (r"different measure counts|expected 1–4 measures", "歌と伴奏の小節の数が合っていなかった"),
    (r"expected V:|missing music line|Dangling", "歌か伴奏の行が抜けていた"),
    (r"grids differ|timelines differ", "歌と伴奏で、拍子かキーの変わる所が合っていなかった"),
    (r"!= meter|exceeds meter|after the measure end", "小節の長さが拍子と合っていなかった"),
    (r"unsupported duration", "使えない長さの音があった"),
    (r"plain barline|empty measure", "小節の区切りの書き方が崩れていた"),
    (r"unsupported token|octave marks|cannot have", "使えない記号があった"),
    (r"Unsupported key", "使えないキーが書かれていた"),
    (r"outside MIDI", "出せない高さの音があった"),
    (r"belong in Vocal", "伴奏の行にコードが書かれていた"),
    (r"Unsupported meter|Unsupported L:|duplicate", "拍子か見出しの書き方が崩れていた"),
    (r"Incomplete|Expected|Missing header|Preserve", "楽譜の頭の部分が崩れていた"),
]


def score_error(t):
    """読めない楽譜の、どこが崩れていたか"""
    m = re.search(r"unsupported chord '?([^'\s]+)", t)
    if m:
        return f"使えないコード {m.group(1)} が書かれていた"
    return next((ja for pat, ja in SCORE_ERRORS if re.search(pat, t)), t[:160])


def repeats(name, text):
    """やり直しても同じになりやすい失敗（プログラムのエラー・メモリ不足）か。楽譜や歌の出来で落ちた回は、乱数で変わるので入れない"""
    return plain(name, text).startswith(("処理の途中でエラー", "GPUのメモリ"))


class Repeat:
    """同じエラーが 2 回続いたかを数える（2027-01-01 ユーザー「どっちもその方向で実装して」。KeyError で 4 案 × 3 回とも落ち、30 分を無駄にした）。
    1 回目でやめないのは、特定の楽譜が出た時だけ起きるエラーなら、次の回で通ることがあるため"""
    def __init__(self):
        self.last = None

    def hit(self, e):
        """e: 起きた例外。エラー以外の理由で落ちた回・合格した回は None"""
        import traceback
        sig = None
        if e is not None and repeats(type(e).__name__, str(e)):
            tb = traceback.extract_tb(e.__traceback__)
            sig = (type(e).__name__, tb[-1].filename, tb[-1].lineno) if tb else (type(e).__name__,)   # 文は数字などが変わるので、種類と場所で比べる
        same, self.last = sig is not None and sig == self.last, sig
        return same


STOP_LINE = "同じエラーが2回続いたため、ここでやめました"
SKIP_LINE = "ほかの案で同じエラーが2回続いたため、作りませんでした"


def plain(name, text):
    """例外の名前と文 → 画面に出す理由"""
    t = (text or "").strip()
    both = f"{name} {t}"
    if "AbcError" in both or re.search(r"tie (?:enters|changes)|unresolved tie|measure duration|exceeds meter|meter duration|voices have different", t):
        return f"YuE2 の書いた楽譜が、読めない形になりました（{score_error(t)}）"
    if "OutOfMemory" in both or "out of memory" in both:
        return "GPUのメモリが足りなくなりました"
    if re.fullmatch(r"\w*(Mismatch|Failed)", name.split(".")[-1]) and re.search(r"[ぁ-ん]", t):
        return t[:300]   # アプリが書いた日本語の理由
    return f"処理の途中でエラーが出ました（{(name.split('.')[-1] + ': ' + t)[:200].rstrip(': ')}）"


def crash_reason(log):
    """記録の文から、止まった理由。はっきりしたエラーがなければ、記録の終わりの行をそのまま添える"""
    lines = [l.strip() for l in (log or "").splitlines() if l.strip()]
    for l in reversed(lines):
        m = ERR.match(l)
        if m:
            return plain(l.split(":", 1)[0], m.group(1))
    tail = [l for l in lines if not l.startswith(("【経過】", "終了コード", "====="))][-2:]
    if not tail:
        return "作曲を動かしている側から、記録が届かないまま止まりました"
    return "エラーの表示がないまま処理が止まりました（記録の最後: " + " / ".join(x[:120] for x in tail) + "）"
