"""区切りごとにキーを変える（例: A メロは F マイナー、B メロとサビは G#マイナー）

やり方（README「区切りごとの転調の試験」。2026-12-25 ユーザーの了承）:
  1. YuE2 が楽譜を書いている途中、キーが変わる区切りの頭に K: の行を入れて、続きを書かせる
  2. 区切りごとに ROWS 通り同時に書かせ、キーがはっきりした案のうち最初のものを選んで、その続きを書かせる（だめなら ROUNDS 回まで）
  3. 歌わせたあと、歌声の高さを区切りごとに測って、指定のキーかを確かめる（外れたら楽譜から作り直す）
音符・コード・音は一切書き換えない（採るか捨てるかだけ）。

plan は {区切りの名前: キー}（例 {"verse": "Fm", "chorus": "G#m"}）。書いていない区切りは、直前の区切りのキーのまま。
キーの名前は app/server.py の ABC_MAJOR・ABC_MINOR のもの（YuE2 は K:Abm を読めず、K:G#m なら読む）
"""
import collections
import re

import abc_edit
import abc_tools

ROWS, ROUNDS = 24, 4
MAX_SECTIONS = 30
SUNG = ("verse", "pre-chorus", "chorus", "bridge")   # キーを確かめる区切り（歌のある所）
STRICT = ("verse", "chorus")                          # 落ち着く音まで確かめる区切り。ほかは次の区切りへのつなぎなので、音階と新しい音だけを見る
NAME_JA = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "interlude": "間奏", "outro": "アウトロ"}
ALIAS = {"instrumental": "interlude", "inst": "interlude", "solo": "interlude", "guitar-solo": "interlude", "prechorus": "pre-chorus"}
MAJ, MIN = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)


def norm(name):
    n = re.sub(r"[\s_]+", "-", re.sub(r"[\s_-]*\d+$", "", str(name).strip().lower()))
    return ALIAS.get(n, n)


def scale_of(key):
    t = abc_edit.tonic(key)
    return frozenset((t + k) % 12 for k in (MIN if abc_edit.is_minor(key) else MAJ))


def key_ja(key):
    """画面に出すキーの名前（判定の表示と同じく ♭ で書く）"""
    return ("C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B")[abc_edit.tonic(key)] + ("マイナー" if abc_edit.is_minor(key) else "メジャー")


def lyric_names(lyrics):
    """歌詞の見出しの並び"""
    return [norm(x) for x in re.findall(r"^\s*\[([^\]\n]+)\]\s*$", lyrics or "", re.M)]


def must_follow(plan, lyrics):
    """{区切り: 次に必ず来る区切り}。キーを指定した区切りを、YuE2 が楽譜で飛ばさないようにする
    （2026-12-25 の試験で、歌詞に B メロがあるのに楽譜に B メロがない曲が 10 曲中 3 曲あった）"""
    L, nxt = lyric_names(lyrics), collections.defaultdict(set)
    for a, b in zip(L, L[1:]):
        nxt[a].add(b)
    return {a: next(iter(b)) for a, b in nxt.items() if len(b) == 1 and next(iter(b)) in plan and next(iter(b)) in SUNG}


# ---------------- 落ち着く音（keyjudge._mode_margin の歌声の式と同じ） ----------------
def merge(notes):
    al = []
    for s, d, p in sorted(notes):
        if al and al[-1][2] == p and s - (al[-1][0] + al[-1][1]) < .06:
            al[-1] = (al[-1][0], s + d - al[-1][0], p)
        else:
            al.append((s, d, p))
    return [(s, d, p, d >= .8 or i + 1 == len(al) or al[i + 1][0] - (s + d) >= .3) for i, (s, d, p) in enumerate(al)]


def center(al, a, b, key):
    """(指定のキーらしさ, 最後の音, 音階に合う割合, 音ごとの長さの割合)。同じ 7 音を使う長調・短調のうち、指定の側に落ち着いていれば正。歌がほとんどなければ None"""
    q = [x for x in al if a <= x[0] < b]
    T = sum(x[1] for x in q)
    if T < 2:
        return None
    h = collections.Counter()
    for _, d, p, _ in q:
        h[p % 12] += d / T
    E = [x for x in q if x[3]]
    D = sum(x[1] for x in E) or 1
    t = abc_edit.tonic(key)
    rel = (t + (3 if abc_edit.is_minor(key) else 9)) % 12
    f = lambda r: h[r] + h[(r + 7) % 12] + sum(x[1] for x in E if x[2] % 12 == r) / D
    return round(f(t) - f(rel), 2), (E or q)[-1][2] % 12, round(sum(v for k, v in h.items() if k in scale_of(key)), 2), h


def score_notes(abc):
    """楽譜の歌を [(開始秒, 長さ, 高さ)] に"""
    sc = abc_tools.parse(abc)
    return [(float(t) * 60 / sc.bpm, float(d) * 60 / sc.bpm, p) for t, p, d in sc.voices["Vocal"].notes]


# ---------------- 楽譜の案を採るか捨てるか ----------------
def check(name, abc, plan, main, rng=None):
    """最後の区切りが指定のキーか。(合格か, 点数, 中身)"""
    try:
        abc_tools.parse(abc)
        secs = abc_edit.sections(abc)
    except Exception as e:
        return False, -9, "読めない " + str(e)[:60]
    s, n = secs[-1], norm(name)
    if rng and n in rng["targets"]:   # 参考曲の高さ（range_report と同じ基準）も一緒に確かめる
        v = abc_edit._vocal_by_section(abc).get(s[0])
        if v:
            ps = sorted(p for _, p in v)
            rep = {"区切り": [{"中心": [abc_edit._median(ps)], "参考の中心": rng["targets"][n], "最低音": ps[0]}]}
            if not abc_edit.range_ok(rep, rng.get("floor")):
                return False, -7, "参考曲の高さと違う"
    key = plan.get(n)
    if key is None or n not in SUNG:
        return True, 0, None
    r = center(merge(score_notes(abc)), float(s[3]), float(s[4]), key)
    if r is None:
        return False, -8, "歌がほとんどない"
    m, last, sc, h = r
    t = abc_edit.tonic(key)
    new = scale_of(key) - scale_of(main)            # 元のキーにない音
    info = dict(キーらしさ=m, 音階=sc, 最後の音=last)
    if n in STRICT or (not new and abc_edit.tonic(main) != t):   # 使う音が元のキーと同じ（平行調）なら、つなぎの区切りも落ち着く音で見分ける
        return m >= .6 and last == t and sc >= .97, m + (last == t) * .5 + sc, info
    share = sum(h[k] for k in new)
    info["新しい音"] = round(share, 2)
    return sc >= .97 and share >= .04 * len(new) - 1e-9 and m > -.2, m + sc + min(share, .2), info


def add_key(text, cand, plan):
    """text に cand を足す時、声の行（V: Vocal / V: Ins）が書き終わる所なら、K: の行を続けて入れる。(足す文字, 入れたか)"""
    new = text + cand
    m = next((q for q in re.finditer(r"^V: (Vocal|Ins)\n", new, re.M) if q.end() > len(text)), None)
    if m is None:
        return cand, False
    secs = re.findall(r"^% (.+)$", new[:m.end()], re.M)
    want = plan.get(norm(secs[-1])) if secs else None
    cur, voice = re.search(r"^K:(\S+)", new, re.M).group(1), None
    for l in new[:m.start()].split("\n"):
        if l.startswith("V: ") and " clef=" not in l:
            voice = l[3:]
        elif l.startswith("K:") and voice == m.group(1):
            cur = l[2:].strip()
    if want is None or want == cur:
        return cand, False
    return new[len(text):m.end()] + f"K:{want}\n", True


class KeyScoreMismatch(Exception):
    """指定のキーの楽譜を YuE2 が書けなかった（音にしない）"""


def write(pipe, request, head, plan, main, lyrics, seed, rng=None, rows=ROWS, rounds=ROUNDS, log=print, first="intro", speed=None):
    """楽譜を YuE2 に書かせる。(楽譜, 区切りごとの記録)
    speed: {区切り: "fast" | "slow"}。早口・ゆったりの枠（speed_frame.py）に合う案だけを採る"""
    import speed_frame
    import torch
    from yue2.modeling_yue2 import StaticKVCache
    from yue2.protocol import token_prefixes, ABC_END
    from yue2.sampling import distribution
    tok, model, sp = pipe.tokenizer, pipe._load_model(), pipe.generation_config.abc
    dev, dt, cfg = next(model.parameters()).device, next(model.parameters()).dtype, model.config
    gen = torch.Generator(device=dev).manual_seed(seed)
    base, follow = token_prefixes(request, tok), must_follow(dict(speed or {}, **plan), lyrics)
    text, hist, name, info = head, [], first, []
    while name is not None:
        if len(info) >= MAX_SECTIONS:
            raise KeyScoreMismatch("楽譜の区切りが多すぎて、曲が終わりませんでした")
        start = text + "% " + name + "\n"
        pre, pick, used, why = base + tok.encode(start), None, 0, collections.Counter()
        for _ in range(rounds):
            B, room = rows, 1500
            cache = StaticKVCache(num_layers=cfg.num_hidden_layers, batch_size=B, num_kv_heads=cfg.num_key_value_heads,
                                  max_seq_len=len(pre) + room + 8, head_dim=cfg.head_dim, dtype=dt, device=dev)
            with torch.inference_mode():
                logits = model(torch.tensor([pre] * B, device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
                R = [dict(t=start, q=[], h=list(hist[-100:]), new=[], done=None) for _ in range(B)]
                for _step in range(room):
                    S = torch.cat([distribution(logits[i:i + 1], sp, r["h"][-100:], 999, "abc") for i, r in enumerate(R)])
                    ids = torch.multinomial(S.softmax(-1), 1, generator=gen).reshape(-1).tolist()
                    feed = []
                    for i, r in enumerate(R):
                        if r["done"]:
                            feed.append(0)
                            continue
                        if r["q"]:
                            x = r["q"].pop(0)
                            r["h"].append(x); r["new"].append(x); feed.append(x)
                            continue
                        t, s, ins = ids[i], None, False
                        while t != ABC_END:
                            c = tok.decode([t])
                            s, ins = add_key(r["t"], c, plan)
                            if ins or not re.search(r"(?:^|\n)K", (r["t"] + c)[max(0, len(r["t"]) - 1):]):
                                break
                            S[i, t] = -torch.inf   # YuE2 が自分で書く K: は使わない
                            if not torch.isfinite(S[i]).any():
                                t = None
                                break
                            t = int(torch.multinomial(S[i].softmax(-1), 1, generator=gen).item())
                        if t is None:
                            r["done"] = "bad"; feed.append(0)
                            continue
                        if t == ABC_END:
                            r["done"], r["next"] = "end", None
                            feed.append(0)
                            continue
                        q = tok.encode(s) if ins else [t]
                        r["t"] += s
                        m = re.search(r"\n% ([a-z\-]+)\n", r["t"][len(start) - 1:])
                        r["q"] = q[1:]; r["h"].append(q[0]); r["new"].append(q[0]); feed.append(q[0])
                        if m:
                            r["done"], r["next"] = "next", m.group(1)
                            r["t"] = r["t"][:len(start) - 1 + m.start() + 1]
                    if all(r["done"] for r in R):
                        break
                    logits = model(torch.tensor([[x] for x in feed], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
            del cache
            used += B
            for r in R:
                if r["done"] not in ("next", "end") or len(r["t"]) <= len(start) + 20:
                    why["書き終わらない"] += 1
                    continue
                want = follow.get(norm(name))
                if want and norm(r["next"] or "") not in (want, "interlude"):
                    why[NAME_JA.get(want, want) + "を飛ばした"] += 1
                    continue
                abc_ = r["t"] if r["t"].endswith("\n") else r["t"] + "\n"
                ok, _pt, x = check(name, abc_, plan, main, rng)
                if ok and (speed or {}).get(norm(name)):   # 早口・ゆったりの枠
                    ok, sp_ = speed_frame.check_last(abc_, lyrics, speed)
                    x = dict(x or {}, 速さ=sp_) if ok else speed_frame.JA[speed[norm(name)]] + "の枠に合わない"
                if ok:   # 合格した案のうち最初のもの（点数の高さでは選ばない）
                    pick = (r, x)
                    break
                why[x if isinstance(x, str) else "キーがはっきりしない"] += 1
            if pick:
                break
        info.append({"区切り": name, "書かせた数": used, "結果": pick[1] if pick else None, "外れた理由": dict(why)})
        log("区切りごとのキー:", info[-1])
        if not pick:
            hint = speed_frame.fail_hint((speed or {}).get(norm(name)), why)
            raise KeyScoreMismatch(f"{NAME_JA.get(norm(name), name)}の楽譜を {used} 通り書かせましたが、指定に合うものがありませんでした{hint}")
        r = pick[0]
        text = r["t"] if r["t"].endswith("\n") else r["t"] + "\n"
        hist += r["new"]
        name = r["next"]
    return text, info


# ---------------- 出来上がった歌声の判定 ----------------
def _share(notes, a, b, scales):
    q = [(min(t + d, b) - max(t, a), p) for t, d, p in notes if min(t + d, b) - max(t, a) > .05]
    T = sum(d for d, _ in q)
    return None if T < 2 else [round(sum(d for d, p in q if p % 12 in s) / T, 3) for s in scales]


def judge_voice(abc, notes, plan, main, lyrics=None):
    """歌声の高さ notes [(開始秒, 長さ, 高さ)] を区切りごとに測る。(合格か, [区切りごとの結果])
    ・使う音: 指定のキーの音階に、ほかの指定のキーよりよく合う（元のキーから変えた区切りは 90% 以上も必要）
    ・落ち着く音: A メロ・サビは、同じ 7 音の長調・短調のうち指定の側に落ち着く"""
    secs = [s for s in abc_edit.sections(abc) if norm(s[1]) in SUNG and norm(s[1]) in plan]
    al, rows = merge(notes), []
    total = collections.Counter(norm(s[1]) for s in secs)
    for s in secs:
        n, a, b = norm(s[1]), float(s[3]), float(s[4])
        key, own = plan[n], scale_of(plan[n])
        others = sorted({scale_of(k) for k in list(plan.values()) + [main]} - {own}, key=sorted)
        v, c = _share(notes, a, b, [own] + others), center(al, a, b, key)
        same = any(scale_of(k) == own and abc_edit.tonic(k) != abc_edit.tonic(key) for k in list(plan.values()) + [main])
        ok = v is not None and c is not None and all(v[0] > o for o in v[1:]) and v[0] >= (.9 if key != main else .85 if not others else 0) \
            and (c[0] > 0 or (n not in STRICT and not same))
        rows.append({"区切り": (f"{s[2]}番の" if total[n] > 1 else "") + NAME_JA[n], "キー": key_ja(key), "合った": bool(ok),
                     "音階": v and v[0], "落ち着き": c and c[0]})
    names = {norm(s[1]) for s in abc_edit.sections(abc)}
    for n in SUNG:   # 歌詞にあるのに、楽譜にない区切り
        if n in plan and n in lyric_names(lyrics) and n not in names:
            rows.append({"区切り": NAME_JA[n], "キー": key_ja(plan[n]), "合った": False, "音階": None, "落ち着き": None})
    return bool(rows) and all(r["合った"] for r in rows), rows


def transpose_plan(plan, semitones):
    return {n: abc_edit.key_name(abc_edit.tonic(k) + semitones, abc_edit.is_minor(k)) for n, k in plan.items()}
