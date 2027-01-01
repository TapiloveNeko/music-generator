"""区切りごとにキーを変える（例: A メロは F マイナー、B メロとサビは G#マイナー）

やり方（README「区切りごとの転調の試験」。2026-12-25 ユーザーの了承）:
  1. YuE2 が楽譜を書いている途中、キーが変わる区切りの頭に K: の行を入れて、続きを書かせる
  2. 区切りごとに ROWS 通り同時に書かせ、キーがはっきりした案のうち最初のものを選んで、その続きを書かせる（だめなら ROUNDS 回まで）
  3. 歌わせたあと、歌声の高さを区切りごとに測って、指定のキーかを確かめる（外れたら楽譜から作り直す）
音符・コード・音は一切書き換えない（採るか捨てるかだけ）。

plan は {区切りの名前: キー}（例 {"verse": "Fm", "chorus": "G#m", "chorus:3": "Am"}。「:3」は 3 番目だけ。引くのは必ず pick）。書いていない区切りは、直前の区切りのキーのまま。
キーの名前は app/server.py の ABC_MAJOR・ABC_MINOR のもの（YuE2 は K:Abm を読めず、K:G#m なら読む）
"""
import collections
import re

import abc_edit
import abc_tools
import pitch_range
from pitch_range import numbered, part_names, pick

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
    return {a: next(iter(b)) for a, b in nxt.items() if len(b) == 1 and next(iter(b)) in part_names(plan) and next(iter(b)) in SUNG}


def nth_here(text, name):
    """楽譜 text に、name の区切りがいくつあるか"""
    return sum(norm(x) == norm(name) for x in re.findall(r"^% (.+)$", text, re.M))


def next_sung(text, lyrics):
    """ここまでの楽譜 text の次に来るはずの、歌詞の区切り。最後まで来ていれば None。
    番号で選んだ区切り（「2番のBメロだけ」）があるときに使う。YuE2 が途中の区切りを飛ばすと、楽譜の 2 番目と歌詞の 2 番目がずれて、
    別の区切りに指定が当たる（残っている 54 曲のうち 6 曲で並びが違った。2027-01-01）"""
    L = [n for n in lyric_names(lyrics) if n in SUNG]
    done = sum(norm(x) in SUNG for x in re.findall(r"^% (.+)$", text, re.M))
    return L[done] if done < len(L) else None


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


TONE_MIN = {"verse": .15, "chorus": .65}   # 書いている途中で守らせる「指定のキーらしさ」（check の合格の線より少し上）
_TONE = re.compile(r"\"[^\"]*\"?|(?P<bar>\|)|(?P<rest>[zZ])(?P<r>\d*)|(?P<acc>_{1,2}|\^{1,2}|=)?(?P<p>[A-Ga-g])(?P<o>[,']*)(?P<n>\d*)(?P<tie>-?)")


def tone(part, key, bpm, closing):
    """書いている途中の区切り（part は「% verse」から後ろ）の歌の (指定のキーらしさ（center と同じ式。まだ短くて測れなければ None）, 長さの差, 終わりの音の差, 書いた長さ（32 分音符の数）)。
    差は、指定の側の音の長さの合計 − 同じ 7 音を使う長調・短調の側の合計（秒）。
    closing: いま書いている音を、区切りの終わりの音として数えるか"""
    t0, letters = abc_edit.tonic(key), "CDEFGAB"
    ivs, i0 = (MIN if abc_edit.is_minor(key) else MAJ), letters.index(key[0])
    base = {letters[(i0 + i) % 7]: (t0 + v) % 12 for i, v in enumerate(ivs)}   # 調号
    nat = dict(zip(letters, (0, 2, 4, 5, 7, 9, 11)))
    notes, u, voice, acc, tied, unit = [], 0, None, {}, False, 60 / bpm / 8   # L:1/32
    for l in part.split("\n")[1:]:
        if l.startswith("V: "):
            voice = l[3:]
        elif voice == "Vocal" and not re.match(r"[A-Z]:|%", l):
            for m in _TONE.finditer(l):
                if m["bar"]:
                    acc = {}
                elif m["rest"]:
                    u += int(m["r"] or 1) * (32 if m["rest"] == "Z" else 1)
                    tied = False
                elif m["p"]:
                    L, up = m["p"].upper(), 12 * (m["p"].islower() + m["o"].count("'") - m["o"].count(","))
                    if m["acc"]:
                        acc[(L, up)] = (nat[L] + {"_": -1, "^": 1, "=": 0}[m["acc"][0]] * len(m["acc"])) if m["acc"] != "=" else nat[L]
                    d = nat[L] + (base[L] - nat[L] + 6) % 12 - 6
                    pitch = 60 + up + acc.get((L, up), d)
                    n = int(m["n"] or 1)
                    if tied and notes:
                        notes[-1] = (notes[-1][0], notes[-1][1] + n * unit, notes[-1][2])
                    else:
                        notes.append((u * unit, n * unit, pitch))
                    u += n
                    tied = bool(m["tie"])
    if not notes:
        return None, 0, 0, u
    end = u * unit
    al = merge(notes)
    if not closing and end - (al[-1][0] + al[-1][1]) < .3 and al[-1][1] < .8:   # いま書いている音は、まだ終わりの音に数えない
        al[-1] = al[-1][:3] + (False,)
    r, rel = center(al, 0, end + 1, key), (t0 + (3 if abc_edit.is_minor(key) else 9)) % 12
    side = lambda p, a, b: (p % 12 in a) - (p % 12 in b)
    return r and r[0], sum(d * side(p, (t0, (t0 + 7) % 12), (rel, (rel + 7) % 12)) for _, d, p, _e in al), sum((1 if closing and i + 1 == len(al) else d) * side(p, (t0,), (rel,)) for i, (_, d, p, e) in enumerate(al) if e), u


def tone_ok(part, cand, key, bpm, least, end=None):
    """cand を足しても、指定のキーに落ち着いたままか。線 least を下回っている間は、さらに離れていく続きだけを使わせない。
    2027-01-01: 参考曲の高さ（A メロは F#3 の前後）に寄せると、YuE2 は G#3 のまわりに集めて A♭ メジャーに落ち着く。書かせてから捨てると、ほとんど全滅した"""
    if not re.search(r"[A-Ga-gz\d'=^_-]", cand) or "V:" in cand and not re.search(r"V: Vocal\n.*[A-Ga-g]", cand) or "%" in cand:
        return True
    voc = [l for l in re.sub(r"(?s)V: Ins\n.*?(?=V: Vocal|\Z)", "", part + cand).split("\n") if not re.match(r"[A-Z]:|%", l)]
    bar = sum(l.count("|") for l in voc) + 1
    closing = bar == end if end else bar % 4 == 0   # 終わりの小節（決まっていなければ、4 小節のまとまりの終わり）
    m, a, b, u = tone(part + cand, key, bpm, closing)
    if m is None or m >= least:
        return True
    _, a0, b0, _u = tone(part, key, bpm, closing)
    # 終わりの小節でも、あとに音を書く余地（16 分音符 1 つ）があれば、いまの音は終わりの音ではない。途中の音まで終わりの音として止めると、
    # 一度主音を書いたあと、ほかの音を 1 つも書けずに行き止まりになる（2027-01-01）
    return a >= a0 - 1e-9 and (b >= b0 - 1e-9 or closing and 0 < u % 32 <= 30)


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
        return False, -9, "読めない " + str(e)[:160]
    s, n = secs[-1], norm(name)
    if rng and n in rng["targets"] and pitch_range.wants(rng, n, pitch_range.nth_of(secs, s[0])):   # 参考曲の高さ（range_report と同じ基準）も一緒に確かめる
        v = abc_edit._vocal_by_section(abc).get(s[0])
        far = pitch_range.score_problems(abc, rng, s[0]) if v else None   # 参考曲の音の内訳があれば、割合と 2 小節ごとの高さまで見る
        if far:
            return False, -7, "参考曲の高さと違う"
        if v:
            ps = sorted(p for _, p in v)
            rep = {"区切り": [{"中心": [abc_edit._median(ps)], "参考の中心": rng["targets"][n], "最低音": ps[0]}]}
            if far is not None:   # 真ん中の高さは上で見た。ここでは一番低い音だけ
                rep["区切り"][0]["中心"] = []
            if not abc_edit.range_ok(rep, rng.get("floor")):
                return False, -7, "参考曲の高さと違う"
    key = pick(plan, n, pitch_range.nth_of(secs, s[0]))
    if key is None or n not in SUNG:
        return True, 0, None
    r = center(merge(score_notes(abc)), float(s[3]), float(s[4]), key)
    if r is None:
        return False, -8, "歌がほとんどない"
    m, last, sc, h = r
    t = abc_edit.tonic(key)
    new = scale_of(key) - scale_of(main)            # 元のキーにない音
    info = dict(キーらしさ=m, 音階=sc, 最後の音=last)
    if n in STRICT and set(plan.values()) == {main}:
        # 曲全体が 1 つのキーのとき、A メロは指定の側に落ち着いていればよい（サビは下のとおりはっきりさせる）。
        # 残っている F マイナーの曲 10 曲では、この決まりで、A♭ メジャーに聞こえて落ちた 4 曲が全部外れる（2027-01-01）
        # マイナーキーで使う導音（F マイナーのミ）は、外れに数えない
        sc = round(sum(v for k, v in h.items() if k in scale_of(key) or abc_edit.is_minor(key) and k == (t - 1) % 12), 2)
        info["音階"] = sc
        if n == "verse":
            return m > 0 and sc >= .95, m + sc, info
        return m >= .6 and last == t and sc >= .95, m + (last == t) * .5 + sc, info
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
    want = pick(plan, norm(secs[-1]), sum(norm(x) == norm(secs[-1]) for x in secs)) if secs else None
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


def fit_rows(cfg, seq, dtype):
    """GPU の空きメモリに入る、同時に書かせる数（1 以上）"""
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory >= 22 * 1024 ** 3:
        return ROWS   # Modal の GPU では、これまでどおり 24 通り
    torch.cuda.empty_cache()
    one = cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * seq * torch.finfo(dtype).bits / 8
    free, total = torch.cuda.mem_get_info()
    # YuE2 は、使ってよい量を自分で制限している（T4 の 14.56GB のうち 12.56GB。2027-01-01 の記録）。空きがあっても、それを超えると止まる
    share = getattr(torch.cuda, "get_per_process_memory_fraction", lambda: .86)()
    free = min(free, total * share - torch.cuda.memory_allocated())
    return max(1, min(ROWS, int(free * .6 / one)))


READ_CHUNK = 512


def read_once(model, cfg, pre, B, room, dt, dev):
    """ここまでの楽譜 pre を 1 通り分だけ読み込ませ、その記憶を B 通りに写す。(次の候補, 記憶)
    2027-01-01: B 通り分を一度に読み込ませていた。要るメモリが「B × 楽譜の長さの 2 乗」で増えるので、Kaggle の T4（15GB）では曲の途中で足りなくなった"""
    from yue2.modeling_yue2 import StaticKVCache
    kv = dict(num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim, dtype=dt, device=dev)
    import torch
    one = StaticKVCache(batch_size=1, max_seq_len=len(pre), **kv)
    for a in range(0, len(pre), READ_CHUNK):
        logits = model(torch.tensor([pre[a:a + READ_CHUNK]], device=dev), past_key_values=one, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    cache = StaticKVCache(batch_size=B, max_seq_len=len(pre) + room, **kv)
    for big, small in ((cache.key_cache, one.key_cache), (cache.value_cache, one.value_cache)):
        for x, y in zip(big, small):
            x[:, :, :len(pre)] = y
    cache._seen_tokens = len(pre)
    return logits.repeat(B, 1), cache


def set_keys(plan, ops, main):
    """修正の操作 section_key（区切りごとのキー。part・no・key）を、区切りごとのキーの計画に当てる。全部が元のキー main なら None。
    相談の確かめ（app）と曲作り（yue2_job）の両方がこれを使う"""
    main = op_key(main) or main
    new = dict(plan or {n: main for n in NAME_JA})
    for o in sorted((o for o in ops if o.get("type") == "section_key"), key=lambda o: (o.get("part") != "all", int(o.get("no") or 0) > 0)):   # 広い指定から先に当てる
        key = op_key(o.get("key")) or main   # "none" は、元のキーに戻す
        for n in list(NAME_JA) if o.get("part") == "all" else [o.get("part")]:
            no = 0 if o.get("part") == "all" else int(o.get("no") or 0)
            if not no:
                for k in [k for k in new if pitch_range.split(k)[0] == n]:
                    new.pop(k)
            new[pitch_range.part_key(n, no)] = key
    new = {k: v for k, v in new.items() if not pitch_range.split(k)[1] or v != new.get(pitch_range.split(k)[0], main)}
    return new if set(new.values()) - {main} else None


def op_key(text):
    """「Ab major」「F minor」「G#m」→ 楽譜に書くキーの名前。読めなければ None"""
    m = re.fullmatch(r"\s*([A-G])\s*([#♯b♭]?)\s*(major|minor|maj|min|m|メジャー|マイナー)?\s*", str(text or ""))
    if not m:
        return None
    pc = abc_edit.tonic(m.group(1) + {"♯": "#", "♭": "b"}.get(m.group(2), m.group(2)))
    return abc_edit.key_name(pc, m.group(3) in ("minor", "min", "m", "マイナー"))


def same_key_plan(key, scale):
    """歌のある区切りを全部、指定のキーで書かせる計画。ふつうに書かせた曲が別のキーに聞こえて落ちたあと、次の回で使う（2026-12-31）"""
    return {n: key + ("m" if scale == "minor" else "") for n in SUNG}


def _nn(p):
    return ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[int(round(p)) % 12] + str(int(round(p)) // 12 - 1)


def stop_reason(text, start, lim, no_key, key_ok, decode, raw, end_id):
    """続きが 1 つも書けずに止まった案の原因。どの決まりを外せば続きが書けたかを、実際に 1 つずつ外して確かめる。(原因, 場所)"""
    import abc_chords
    free = lim.copy()
    free.targets = {}
    part = text[start:]
    voice = "Vocal" if part.rfind("V: Vocal") >= part.rfind("V: Ins") else "Ins"
    bar = sum(l.count("|") for v in re.split(r"(?m)^(?=V: )", part) if v.startswith("V: " + voice) for l in v.split("\n")[1:]) + 1
    where = f"{'歌' if voice == 'Vocal' else '伴奏'}の {bar} 小節目"
    if abc_chords.next_allowed(raw, free, no_key, end_id, decode)[0] is not None:
        return "参考曲の歌の高さの制限で、次に書ける音がなくなった", where
    if key_ok and abc_chords.next_allowed(raw, lim.copy(), lambda c: True, end_id, decode)[0] is not None:
        return "キーか小節の数の決まりで、次に書けるものがなくなった", where
    return "前の音をのばす記号のあとに、同じ高さの音を続けられなかった", where


def fail_text(name, used, why, plan, rng, speed, notes=None, nth=1):
    """どの案も採れなかったときに画面に出す文。一番多かった原因を 1 行だけ、です・ます調で書く（2027-01-01 ユーザー「長文を誰が読む」「簡潔に書け」）。
    原因ごとの数と実際の値は、記録に残す（write の log）"""
    import speed_frame
    import why as why_mod
    n, notes = norm(name), notes or {}
    ja, kind, key = NAME_JA.get(n, name), pick(speed, n, nth), pick(plan, n, nth)
    if n in SUNG and (numbered(plan) or numbered(speed) or any(x.get("no") for x in (rng or {}).get("only") or [])):
        ja = f"{nth}番の{ja}"
    groups = collections.Counter()
    for k, v in why.items():
        groups["読めない" if k.startswith("読めない") else k] += v
    if not groups:
        return f"{ja}の楽譜を書けませんでした"
    k = groups.most_common(1)[0][0]
    q = notes.get(k) or []
    goal = ((rng or {}).get("targets") or {}).get(n)
    if k == "参考曲の高さと違う":
        said = collections.Counter(x[2] for x in q if len(x) > 2 and x[2])
        if said:
            return f"{ja}の歌の高さが、参考曲と合いませんでした（{said.most_common(1)[0][0]}）"
        far = max((x[0] for x in q), key=lambda c: abs(c - goal), default=None) if goal is not None else None
        return f"{ja}の歌の高さが、参考曲と合いませんでした" + (f"（参考曲は {_nn(goal)} の前後、できたのは {_nn(far)} の前後）" if far is not None and abs(far - goal) > abc_edit.RANGE_OK else "（低すぎる音がありました）" if q else "")
    if k.endswith("の枠に合わない"):
        ns = [x[2] for x in q if x[0] == "速さ"]
        lim = next((x[3] for x in q if x[0] == "速さ"), 0)
        off = [x for x in ns if (x < lim) == (kind == "fast")]
        return f"{ja}が{speed_frame.JA[kind]}になりませんでした" + (f"（音符が 1 秒に {(max if kind == 'fast' else min)(off):.1f} 個で、{lim:g} 個{'以上' if kind == 'fast' else '以下'}必要です）" if off else "")
    if k == "キーがはっきりしない":
        return f"{ja}のメロディーのキーが、{key_ja(key) if key else '指定どおり'}になりませんでした"
    if k == "読めない":
        t = next(x for x in why if x.startswith("読めない"))
        return f"{ja}の楽譜が、読めない形になりました（{why_mod.score_error(t)}）"
    if k == "書き終わらない":
        return f"{ja}の楽譜が長くなりすぎて、書き終わりませんでした"
    if k == "中身がない":
        return f"{ja}の楽譜に、中身がありませんでした"
    if k.endswith("を飛ばした"):
        return f"{ja}の次に来るはずの{k[:-len('を飛ばした')]}が、楽譜にありませんでした"
    return f"{ja}の楽譜が途中で止まりました（{k}ためです）"


def write(pipe, request, head, plan, main, lyrics, seed, rng=None, rows=ROWS, rounds=ROUNDS, log=print, first="intro", speed=None):
    """楽譜を YuE2 に書かせる。(楽譜, 区切りごとの記録)
    speed: {区切り: "fast" | "slow"}。早口・ゆったりの枠（speed_frame.py）に合う案だけを採る"""
    import abc_chords
    import speed_frame
    import torch
    from yue2.protocol import token_prefixes, ABC_END
    from yue2.sampling import distribution
    tok, model, sp = pipe.tokenizer, pipe._load_model(), pipe.generation_config.abc
    dev, dt, cfg = next(model.parameters()).device, next(model.parameters()).dtype, model.config
    gen = torch.Generator(device=dev).manual_seed(seed)
    base, follow = token_prefixes(request, tok), must_follow(dict(speed or {}, **plan), lyrics)
    text, hist, name, info, stopped = head, [], first, [], ""
    strict = numbered(plan) or numbered(speed) or any(x.get("no") for x in (rng or {}).get("only") or [])   # 番号で選んだ区切りがある
    bpm = (re.search(r"^Q:\s*1/4=(\d+(?:\.\d+)?)", head, re.M) or [0, 0])[1]
    grid = "M:4/4\n" in head and "L:1/32\n" in head
    cap = rows   # 同時に書かせる数の上限（メモリが足りなければ減らす）
    pool = [(text, hist)]   # 今の区切りの前までの楽譜の候補（どれも合格した案）。1 つに決めると、その続きが何百通り書かせても外れることがある（2027-01-01）
    while name is not None:
        if len(info) >= MAX_SECTIONS:
            raise KeyScoreMismatch("楽譜の区切りが多すぎて、曲が終わりませんでした")
        notes = collections.defaultdict(list)   # 原因ごとの実際の値（失敗の文に出す）
        good, used, why = [], 0, collections.Counter()
        nxt = [follow[norm(name)], "interlude"] if norm(name) in follow else sorted(set(lyric_names(lyrics)) | {"interlude", "outro"})
        for turn in range(rows * rounds + 8):   # 合わせて rows × rounds 通りまで（+8 はメモリ不足でやり直す分）
            if used >= rows * rounds:
                break
            start0, hist = pool[turn % len(pool)]   # 回ごとに、別の前半から書かせる
            start = start0 + "% " + name + "\n"
            pre = base + tok.encode(start)
            lim0 = abc_chords.PitchLimiter(start, (rng or {}).get("targets"), (rng or {}).get("floor"), rng=rng)
            nth = sum(norm(x) == norm(name) for x in re.findall(r"^% (.+)$", start0, re.M))
            lo, hi = speed_frame.bar_limits(norm(name), nth, lyrics, speed, float(bpm))
            kind_ = pitch_range.pick(speed, norm(name), nth + 1)
            key_ = pitch_range.pick(plan, norm(name), nth + 1)
            after = next_sung(start, lyrics) if strict else None
            if after:
                nxt = [after, "interlude"]
            # 早口は、上限の小節の数（4 小節のまとまり）で歌詞が全部入る音符の数を求める
            need = speed_frame.note_need(kind_, speed_frame.moras_of(lyrics, norm(name), nth), (hi // 4 * 4 or hi) * speed_frame.bar_sec(float(bpm)) if hi else 0, float(bpm)) if kind_ and float(bpm) else None
            least = TONE_MIN.get(norm(name)) if grid and float(bpm) and key_ else None
            room = 1500
            B = min(rows, cap, rows * rounds - used, fit_rows(cfg, len(pre) + room + 8, dt))   # GPU のメモリに入る数だけ同時に書かせる（Kaggle の T4 では 24 通りは入らない）
            cache = logits = S = None
            try:
              with torch.inference_mode():
                logits, cache = read_once(model, cfg, pre, B, room + 8, dt, dev)
                R = [dict(t=start, q=[], h=list(hist[-100:]), new=[], done=None, lim=lim0.copy()) for _ in range(B)]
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
                        t, s, ins, relax = ids[i], None, False, False

                        def no_key(c, r=r):   # YuE2 が自分で書く K: は使わない（入れるのは add_key だけ）
                            got, put = add_key(r["t"], c, plan)
                            if not put and re.search(r"(?:^|\n)K", (r["t"] + got)[max(0, len(r["t"]) - 1):]):
                                return False
                            if grid and not speed_frame.readable((r["t"] + got)[len(start0):]):
                                return False
                            if (lo or hi) and not speed_frame.fits((r["t"] + got)[len(start0):], lo, hi, nxt, kind_, float(bpm), need):   # 早口・ゆったりにできる小節の数・音符の数
                                return False
                            return not least or tone_ok(r["t"][len(start0):], got, key_, float(bpm), least, hi and hi // 4 * 4)
                        end_id = -1 if lo or hi else ABC_END   # 小節の数を決めた区切りで、曲を終わらせない
                        while True:
                            if t == ABC_END:
                                if end_id == ABC_END and r["lim"].rules.can_end():
                                    break
                            else:
                                c = tok.decode([t])
                                s, ins = add_key(r["t"], c, plan)
                                if no_key(c) and r["lim"].allows(s) and abc_chords.goes_on(c, s, r["lim"], no_key):
                                    break
                            S[i, t] = -torch.inf   # 参考曲の高さの枠を外れる音、つなぐ記号の決まりを破る続きは使わない
                            if not torch.isfinite(S[i]).any():   # くじの候補が全部外れた。捨てずに、次に確率の高い続きを使う（ranged_abc と同じ。2027-01-01）
                                t, c, relax = abc_chords.next_allowed(logits[i].float(), r["lim"], no_key, end_id, tok.decode)
                                if t is not None and t != ABC_END:
                                    s, ins = add_key(r["t"], c, plan)
                                break
                            t = int(torch.multinomial(S[i].softmax(-1), 1, generator=gen).item())
                        if t is None:
                            r["done"] = "bad"; feed.append(0)
                            try:
                                r["stop"] = stop_reason(r["t"], len(start0), r["lim"], no_key, True, tok.decode, logits[i].float(), end_id)
                            except Exception as e:  # noqa: BLE001  原因を調べるだけの処理の誤りで、ほかの案まで捨てない（2027-01-01）。記録には残す
                                log("止まった原因を調べる処理でエラー:", repr(e))
                                r["stop"] = ("次に書ける音がなくなった", "")
                            continue
                        if t == ABC_END:
                            r["done"], r["next"] = "end", None
                            feed.append(0)
                            continue
                        q = tok.encode(s) if ins else [t]
                        r["t"] += s
                        r["lim"].relax = relax
                        r["lim"].feed(s)
                        r["lim"].relax = False
                        m = re.search(r"\n% ([a-z\-]+)\n", r["t"][len(start) - 1:])
                        r["q"] = q[1:]; r["h"].append(q[0]); r["new"].append(q[0]); feed.append(q[0])
                        if m:
                            r["done"], r["next"] = "next", m.group(1)
                            r["t"] = r["t"][:len(start) - 1 + m.start() + 1]
                    if all(r["done"] for r in R):
                        break
                    logits = model(torch.tensor([[x] for x in feed], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
            except torch.OutOfMemoryError:   # 見積もりより多く要った。全部をやめずに、同時に書かせる数を半分にして続ける
                if B == 1:
                    raise
                cap = B // 2
            cache = logits = S = None
            if cap < B:
                log(f"GPU のメモリが足りないので、同時に書かせる数を {B} から {cap} に減らします")
                torch.cuda.empty_cache()
                continue
            used += B
            for r in R:
                if r["done"] not in ("next", "end") or len(r["t"]) <= len(start) + 20:
                    k_ = r["stop"][0] if r["done"] == "bad" else "書き終わらない" if r["done"] is None else "中身がない"
                    why[k_] += 1
                    if r["done"] == "bad":
                        notes[k_].append(r["stop"][1])
                        stopped = stopped or r["t"][len(start0):][-400:]
                    continue
                want = after or follow.get(norm(name))
                if want and norm(r["next"] or "") not in (want, "interlude"):
                    why[NAME_JA.get(want, want) + "を飛ばした"] += 1
                    continue
                abc_ = r["t"] if r["t"].endswith("\n") else r["t"] + "\n"
                ok, _pt, x = check(name, abc_, plan, main, rng)
                if ok and kind_:   # 早口・ゆったりの枠
                    ok, sp_ = speed_frame.check_last(abc_, lyrics, speed)
                    if not ok and sp_:
                        notes[speed_frame.JA[kind_] + "の枠に合わない"].append(("速さ", sp_["歌詞の音"], sp_["音符"], sp_["要る音符"]))
                    x = dict(x or {}, 速さ=sp_) if ok else speed_frame.JA[kind_] + "の枠に合わない"
                if ok:
                    good.append((r, x))
                    continue
                k_ = x if isinstance(x, str) else "キーがはっきりしない"
                why[k_] += 1
                if k_ == "参考曲の高さと違う":
                    ps = sorted(p for _, p in abc_edit._vocal_by_section(abc_)[abc_edit.sections(abc_)[-1][0]])
                    fl = rng.get("floor")
                    notes[k_].append((abc_edit._median(ps), ps[0] if fl is not None and ps[0] < fl - 2 else None, next(iter(pitch_range.score_problems(abc_, rng) or []), "")))
                elif not isinstance(x, str):
                    notes[k_].append((x or {}).get("音階"))
            if good:
                break
        pick = good[0] if good else None   # 合格した案のうち最初のもの（点数の高さでは選ばない）
        info.append({"区切り": name, "書かせた数": used, "結果": pick[1] if pick else None, "外れた理由": dict(why)})
        log("区切りごとのキー:", info[-1])
        if not pick:
            if stopped:
                log("途中で止まった楽譜の例（終わりの部分）:", repr(stopped))   # 次に同じことが起きたとき、原因をたどれるように残す
            log("外れた案の実際の値:", {k: v[:40] for k, v in notes.items()})
            raise KeyScoreMismatch(fail_text(name, used, why, plan, rng, speed, notes, nth + 1))
        text, name, pool = None, pick[0]["next"], []
        for r, _x in good:   # 次の区切りが同じ案を、続きを書かせる候補に残す
            t_ = r["t"] if r["t"].endswith("\n") else r["t"] + "\n"
            if r["next"] == name and all(t_ != p[0] for p in pool):
                pool.append((t_, hist + r["new"]))
        text = pool[0][0]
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
    every = abc_edit.sections(abc)
    at = {s[0]: pitch_range.nth_of(every, s[0]) for s in every}
    secs = [s for s in every if norm(s[1]) in SUNG and pick(plan, norm(s[1]), at[s[0]])]
    al, rows = merge(notes), []
    total = collections.Counter(norm(s[1]) for s in every)
    for s in secs:
        n, a, b = norm(s[1]), float(s[3]), float(s[4])
        key = pick(plan, n, at[s[0]])
        own = scale_of(key)
        others = sorted({scale_of(k) for k in list(plan.values()) + [main]} - {own}, key=sorted)
        v, c = _share(notes, a, b, [own] + others), center(al, a, b, key)
        same = any(scale_of(k) == own and abc_edit.tonic(k) != abc_edit.tonic(key) for k in list(plan.values()) + [main])
        ok = v is not None and c is not None and all(v[0] > o for o in v[1:]) and v[0] >= (.9 if key != main else .85 if not others else 0) \
            and (c[0] > 0 or (n not in STRICT and not same))
        rows.append({"区切り": (f"{at[s[0]]}番の" if total[n] > 1 else "") + NAME_JA[n], "キー": key_ja(key), "合った": bool(ok),
                     "音階": v and v[0], "落ち着き": c and c[0]})
    names = total
    for n in SUNG:   # 歌詞にあるのに、楽譜にない区切り
        if n in plan and n in lyric_names(lyrics) and n not in names:
            rows.append({"区切り": NAME_JA[n], "キー": key_ja(plan[n]), "合った": False, "音階": None, "落ち着き": None})
    for k, v in plan.items():   # 番号で選んだ区切りが、歌詞にあるのに楽譜にない
        n, no = pitch_range.split(k)
        if no and names[n] < no <= lyric_names(lyrics).count(n):
            rows.append({"区切り": pitch_range.part_ja(k, NAME_JA), "キー": key_ja(v), "合った": False, "音階": None, "落ち着き": None})
    return bool(rows) and all(r["合った"] for r in rows), rows


def transpose_plan(plan, semitones):
    return {n: abc_edit.key_name(abc_edit.tonic(k) + semitones, abc_edit.is_minor(k)) for n, k in plan.items()}
