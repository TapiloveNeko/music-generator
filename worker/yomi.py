"""歌詞の読み（自作）。JMdict（人の手で作られた日本語の辞書。EDRDG, CC BY-SA 4.0）から作った yomi_jmdict.tsv.gz で
漢字を含む言葉の読みを引き、かなはローマ字の表で直す。
2026-11-15: 文を区切る道具（MeCab・Sudachi・OpenJTalk・Juman++・pykakasi など）と、日本語入力用の Mozc の辞書のデータは、
どれも読みの誤りがあった（「嘲笑う」を「あざけわらう」、「ロープ際」を「さい」、「拳」を「けん」など）。
JMdict は、よく使われる読みに印が付いていて、今回の歌詞の言葉はすべて正しい読みが選べた。
辞書には元の形しかないので、活用した形（「嘲笑っ」など）は、辞書を作るときに足してある（worker の外の build.py）。
"""
import gzip
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DICT_FILE = os.path.join(HERE, "yomi_jmdict.tsv.gz")
KANJI = re.compile(r"[\u3400-\u9fff\uf900-\ufaff々〆ヶ\U00020000-\U0002ffff]")
MAX_WORD = 12

_dict = None
TIES = {}   # 言葉 → 先頭の読みと点数が並んだ、ほかの読み（segment が入れる）


def load():
    """{表記: [(読み（ひらがな）, 使われにくさ, 載っている順, 後ろに付く時だけの読み=1/0), ...]}（使われやすい順）"""
    global _dict
    if _dict is None:
        d = {}
        with gzip.open(DICT_FILE, "rt", encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                surf, rest = line.rstrip("\n").split("\t", 1)
                d[surf] = [(y, int(a), int(b), int(c)) for y, a, b, c in (x.rsplit(",", 3) for x in rest.split(" "))]
        _dict = d
    return _dict


# ---------------- かな → ローマ字（ヘボン式。発音合わせの AI の音の表記に合わせる） ----------------
_BASE = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko", "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so", "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to", "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho", "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo", "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n", "ゔ": "vu",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa",
}
_YOON = {"ゃ": "a", "ゅ": "u", "ょ": "o"}
_SMALL_V = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o"}
SMALL = "ゃゅょぁぃぅぇぉゎ"


def to_hira(s):
    """カタカナをひらがなに（ほかの文字はそのまま）"""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def mora_rom(kana):
    """1 拍（「き」「きゃ」「ふぁ」など）のローマ字"""
    k = to_hira(kana)
    if len(k) == 2 and k[1] in _YOON:   # きゃ → kya、しゃ → sha、ちゃ → cha、じゃ → ja
        head = _BASE.get(k[0], "")
        v = _YOON[k[1]]
        if head in ("shi", "chi", "ji"):
            return head[:-1] + v
        return head[:-1] + "y" + v if head else v
    if len(k) == 2 and k[1] in _SMALL_V:   # ふぁ → fa、てぃ → ti、うぇ → we
        head = _BASE.get(k[0], "")
        return (head[:-1] if head else "") + _SMALL_V[k[1]]
    return _BASE.get(k, "")


def to_rom(kana):
    """かなの並びをローマ字に。小さい「っ」は次の子音を重ね、「ー」は前の母音を伸ばす（ローマ字の母音を重ねる）"""
    k = to_hira(kana)
    out, i = "", 0
    while i < len(k):
        c = k[i]
        if c == "っ":
            j = i + 1
            nxt = mora_rom(k[j:j + 2] if j + 1 < len(k) and k[j + 1] in SMALL else k[j:j + 1]) if j < len(k) else ""
            out += nxt[0] if nxt and nxt[0] not in "aiueon" else ""
            i += 1
            continue
        if c == "ー":
            v = next((x for x in reversed(out) if x in "aiueo"), "")
            out += v
            i += 1
            continue
        if i + 1 < len(k) and k[i + 1] in SMALL and c not in SMALL:
            out += mora_rom(k[i:i + 2])
            i += 2
            continue
        out += mora_rom(c)
        i += 1
    return out


# ---------------- 言葉の区切り ----------------
def segment(text):
    """日本語の文字の並び（英語・空白を含まない）を、辞書の言葉で区切って読みを決める。
    区切りは、辞書の言葉をできるだけ長く使う（区切りの数が一番少ない。同じなら、よく使われる読みの言葉を選ぶ）。
    読みは、辞書でよく使われる読み。ただし、ほかの言葉（漢字・カタカナの言葉）のすぐ後ろでは、後ろに付く時の読み
    （「ロープ際」の「ぎわ」）があればそれを使う。それ以外の所では、後ろに付く時の読みは使わない。
    [(言葉, [読みの候補（ひらがな）...])]。候補の先頭が選んだ読み。辞書にない漢字は候補なし（読めない言葉）"""
    d = load()
    n = len(text)
    INF = (1, 0)
    best = [(0, 0)] + [INF] * n
    back = [None] * (n + 1)
    for i in range(n):
        if best[i] == INF:
            continue
        p, r = best[i]
        # 辞書にない字（小さい「ゃ」と「ー」は前の字と一緒、カタカナの続きは 1 語）
        e = i + 1
        if re.match(r"[ァ-ヺー]", text[i]):
            while e < n and re.match(r"[ァ-ヺー]", text[e]):
                e += 1
        else:
            while e < n and (text[e] in SMALL or text[e] == "ー"):
                e += 1
        cand = (0, r + 100 + (500 if KANJI.search(text[i:e]) else 0))
        if cand < best[e]:
            best[e], back[e] = cand, i
        for j in range(i + 1, min(n, i + MAX_WORD) + 1):
            es = d.get(text[i:j])
            if es:
                # 区切りの数が同じなら、漢字の多い長い言葉を優先し、そのうえで使われやすい読みの言葉
                # （2026-11-15: 「後悔も」を「後」+「悔も」、「本当の」を「本」+「当の」と区切っていた）
                # （区切り 1 つにつき 100、言葉の使われにくさをそのまま足す。2026-11-15: 「誰が」を古い言い回しの「たが」、
                #   「音さえ」を「音叉（おんさ）」と区切っていた。区切りの数を最優先にすると、まれな長い言葉が選ばれる）
                nk = len(KANJI.findall(text[i:j]))
                cand = (0, r + 100 - 1000 * nk * nk + min(a for _, a, _, _ in es))
                if cand < best[j]:
                    best[j], back[j] = cand, i
    segs, j = [], n
    while j > 0:
        i = back[j]
        segs.append(text[i:j])
        j = i
    segs.reverse()
    out = []
    for k, w in enumerate(segs):
        es = d.get(w)
        if es:
            # 後ろに付く時の濁った読みは、カタカナ語のすぐ後ろだけ（漢字どうしの組み合わせ「窓際」「共倒れ」は辞書に 1 語で載っている。
            # 2026-11-15: 「何度倒れても」の「倒れ」を「だおれ」と読んでいた）
            after_word = k > 0 and re.search(r"[ァ-ヺー]$", segs[k - 1])
            suf = [y for y, a, b, c in es if c]
            plain = [y for y, a, b, c in es if not c]
            cs = (suf + plain) if (after_word and suf) else (plain + suf)
            out.append((w, list(dict.fromkeys(cs))))
            # 先頭と使われやすさの点数が並んだ読み。辞書だけでは決められないので、歌声で選ぶ（align.choose_readings_by_audio）
            top = [a for y, a, b, c in es if y == cs[0]]
            TIES[w] = [y for y, a, b, c in es if not c and top and a == top[0] and y != cs[0]]
        elif KANJI.search(w):
            out.append((w, []))
        else:
            out.append((w, [to_hira(w)]))
    return out


def char_reading(ch):
    """漢字 1 字の、よく使われる読み（読みを字に分けるときの長さの目安）"""
    d = load()
    return next((y for y, a, b, c in d.get(ch, []) if not c), "")
