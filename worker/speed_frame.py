"""早口・ゆったりの指定を YuE2 に守らせる（2026-12-25 ユーザーの了承「進めて」）

歌う速さは「歌詞の音の数 ÷ 区切りの長さ」でほぼ決まる（試験の 34 曲 272 区切りで調べた。README「早口・ゆったりを守らせる」）。
YuE2 は歌詞の量に関係なく小節の数を決めるので、言葉で頼むだけでは速さが決まらない。そこで、作らせる前に 2 つを決める:
  1. 歌詞の量: 1 行の音の数を、BPM に合わせて決める（AI が歌詞を書くときだけ）
  2. 楽譜の枠: その区切りの「1 秒あたりの歌詞の音の数・音符の数」の範囲。YuE2 が書いた楽譜のうち、枠に合うものの続きだけを書かせる（section_keys.write）
音符・コード・音は書き換えない（採るか捨てるかだけ）。

plan は {区切りの名前: "fast" | "slow"}（例 {"verse": "fast"}）
"""
import re

import section_keys as sk

SUNG = ("verse", "pre-chorus", "chorus", "bridge")
FAST_LYRIC, FAST_NOTE = 6.0, 5.4      # 早口: 1 秒あたりの歌詞の音の数・楽譜の音符の数が、これ以上
SLOW_LYRIC, SLOW_NOTE = 1.7, 1.9      # ゆったり: これ以下
JA = {"fast": "早口", "slow": "ゆったり"}


def bar_sec(bpm):
    return 240.0 / float(bpm)


def line_target(name, kind, bpm):
    """歌詞 1 行の音の数の目安"""
    if kind == "fast":      # 2 小節で 1 行、1 秒に 7 音
        return round(2 * bar_sec(bpm) * 7.0)
    return max(5, round((2.67 if name == "chorus" else 4) * bar_sec(bpm) * 1.4))   # 1 秒に 1.4 音


def line_count(text):
    import sing_speed
    return sing_speed.count(text)


def blocks(lyrics):
    """歌詞の区切りを順に [(名前, [行ごとの音の数])]"""
    out = []
    for l in (lyrics or "").split("\n"):
        l = l.strip()
        m = re.fullmatch(r"\[([^\]]+)\]", l)
        if m:
            out.append((sk.norm(m.group(1)), []))
        elif l and out:
            out[-1][1].append(line_count(l))
    return out


def lyric_problems(lyrics, plan, bpm):
    """歌詞の量が目安から外れている区切り（日本語の文）。空なら合格"""
    bad, seen = [], set()
    for name, ns in blocks(lyrics):
        kind = plan.get(name)
        if not kind or not ns:
            continue
        t, avg = line_target(name, kind, bpm), sum(ns) / len(ns)
        lo, hi = (.92 * t, 1.2 * t) if kind == "fast" else (.6 * t, 1.1 * t)
        if not lo <= avg <= hi and (name, round(avg)) not in seen:
            seen.add((name, round(avg)))
            bad.append(f"{sk.NAME_JA[name]}は 1 行 {t} 音くらいにする（今は平均 {avg:.0f} 音: {'・'.join(map(str, ns))}）。{'もっと言葉を詰める' if avg < lo else '言葉を減らす'}")
    return bad


def ask_text(plan, bpm):
    """歌詞を書く Claude に渡す文"""
    if not plan:
        return ""
    return ("\n\n歌詞の 1 行の音の数（ひらがなで数える。「きょ」は 1 音、「ん」「っ」「ー」も 1 音。英語は音節の数。どの行も、この数の前後 2 音に収める。歌う速さがこれで決まるので、必ず守る）:\n"
            + "\n".join(f"- {sk.NAME_JA[n]}（{JA[k]}）: 1 行 {line_target(n, k, bpm)} 音" for n, k in plan.items()))


def moras_of(lyrics, name, nth):
    """歌詞の、その名前の nth 番目（0 始まり）の区切りの音の数。楽譜の方が多ければ最後のもの"""
    got = [sum(ns) for n, ns in blocks(lyrics) if n == name]
    return got[min(nth, len(got) - 1)] if got else 0


def check(kind, moras, notes, sec):
    """楽譜の 1 つの区切りが枠に合うか。(合格か, 中身)"""
    if sec <= 0 or not moras:
        return True, None
    l, n = moras / sec, notes / sec
    info = {"歌詞の音": round(l, 1), "音符": round(n, 1)}   # 1 秒あたり
    ok = (l >= FAST_LYRIC and n >= FAST_NOTE) if kind == "fast" else (l <= SLOW_LYRIC and n <= SLOW_NOTE)
    return ok, info


def check_last(abc, lyrics, plan):
    """楽譜の最後の区切りが、早口・ゆったりの枠に合うか"""
    import abc_edit
    secs = abc_edit.sections(abc)
    s, name = secs[-1], sk.norm(secs[-1][1])
    nth = sum(sk.norm(q[1]) == name for q in secs[:-1])
    notes = len(abc_edit.section_notes(abc).get(s[0]) or [])
    return check(plan[name], moras_of(lyrics, name, nth), notes, float(s[4] - s[3]))


def fail_hint(kind, why):
    """枠に合う楽譜が書けなかったときに、画面に足す文"""
    if not kind or not why.get(JA[kind] + "の枠に合わない"):
        return ""
    return f"（{JA[kind]}の速さになる楽譜がありませんでした。歌詞の言葉を{'増やす' if kind == 'fast' else '減らす'}と合いやすくなります）"
