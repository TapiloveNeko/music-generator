"""歌のない曲（BGM）の楽譜を YuE2 に書かせる（2026-12-27 ユーザー「BGMも選択できるように。歌とBGMの画面は切り分けて」）

YuE2 は「歌なし」と言葉で頼んでも、半分ほどの楽譜で歌のパートに音符を書く。そこで 24 通り書かせ、歌のパートが空の楽譜だけを使う。
1 つもなければ、書かせる途中で歌のパートに音符を選ばせない。書き終えた楽譜は書き換えない。
"""
import random
import re

import abc_edit
import abc_tools

LYRICS = "[Instrumental]\n\n[Instrumental]\n\n[Instrumental]\n\n[Instrumental]\n"   # 楽譜を書かせるときの歌詞の欄（歌なし）
MIN_SEC, MAX_SEC = 40, 300   # 使う楽譜の長さ（秒）


def section_lyrics(abc):
    """音にするときの歌詞の欄。楽譜の区切りと同じ見出しだけを、同じ順に並べる（YuE2 公式の歌なし曲の手順と同じ。2026-12-27）"""
    return "\n\n".join(f"[{x.strip().title()}]" for x in re.findall(r"^% (.+)$", abc, re.M)) + "\n"


def info(abc):
    """(歌の音符の数, 楽器の音符の数, 長さ 秒)。読めない楽譜は None"""
    try:
        s = abc_tools.parse(abc)
        return len(s.voices["Vocal"].notes), len(s.voices["Ins"].notes), float(abc_edit.sections(abc)[-1][4])
    except Exception:  # noqa: BLE001
        return None


def usable(abc):
    i = info(abc)
    return bool(i and i[0] == 0 and i[1] > 0 and MIN_SEC <= i[2] <= MAX_SEC)


def _bad(t, c):
    """t に c を書き足すと、歌のパートの行に音符が入るか"""
    new, at = t + c, len(t)
    pos = new.rfind("\n", 0, at) + 1
    vs = re.findall(r"^V: (Vocal|Ins)\s*$", new[:pos], re.M)
    v = vs[-1] if vs else None
    for line in new[pos:].split("\n"):
        a = max(0, at - pos)
        if v == "Vocal" and not re.match(r"^(%|V|[A-Z]:)", line):
            q = False
            for i, ch in enumerate(line):
                if ch == '"':
                    q = not q   # 「"G"」はコード名なので音符ではない
                elif not q and i >= a and ch in "ABCDEFGabcdefg":
                    return True
        m = re.match(r"^V: (Vocal|Ins)\s*$", line)
        if m:
            v = m.group(1)
        pos += len(line) + 1
    return False


def write(pipe, request, head, seed, rows=24, frame=False, room=2600):
    """head（キー・BPM まで）に続けて、楽譜を rows 通り書かせる。frame=True なら、歌のパートに音符を選ばせない"""
    import torch
    from yue2.modeling_yue2 import StaticKVCache
    from yue2.protocol import ABC_END, token_prefixes
    from yue2.sampling import distribution
    tok, model, sp = pipe.tokenizer, pipe._load_model(), pipe.generation_config.abc
    dev, dt, cfg = next(model.parameters()).device, next(model.parameters()).dtype, model.config
    gen = torch.Generator(device=dev).manual_seed(seed)
    pre = token_prefixes(request, tok) + tok.encode(head)
    cache = StaticKVCache(num_layers=cfg.num_hidden_layers, batch_size=rows, num_kv_heads=cfg.num_key_value_heads,
                          max_seq_len=len(pre) + room + 8, head_dim=cfg.head_dim, dtype=dt, device=dev)
    R = [dict(t=head, h=[], done=None) for _ in range(rows)]
    with torch.inference_mode():
        L = model(torch.tensor([pre] * rows, device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
        for _ in range(room):
            S = torch.cat([distribution(L[i:i + 1], sp, r["h"][-100:], 999, "abc") for i, r in enumerate(R)])
            ids, feed = torch.multinomial(S.softmax(-1), 1, generator=gen).reshape(-1).tolist(), []
            for i, r in enumerate(R):
                if r["done"]:
                    feed.append(0)
                    continue
                t = ids[i]
                while frame and t is not None and t != ABC_END and _bad(r["t"], tok.decode([t])):
                    S[i, t] = -torch.inf
                    t = int(torch.multinomial(S[i].softmax(-1), 1, generator=gen).item()) if torch.isfinite(S[i]).any() else None
                if t is None or t == ABC_END:
                    r["done"] = "bad" if t is None else "end"
                    feed.append(0)
                    continue
                r["t"] += tok.decode([t])
                r["h"].append(t)
                feed.append(t)
            if all(r["done"] for r in R):
                break
            L = model(torch.tensor([[x] for x in feed], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    del cache
    return [r["t"] if r["t"].endswith("\n") else r["t"] + "\n" for r in R if r["done"] == "end"]


def score(pipe, request, head, seed):
    """使える楽譜を 1 つ返す。(楽譜 か None, 書かせた数, 使えた数)"""
    import torch
    small = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 22 * 1024 ** 3   # Kaggle の T4（15GB）では 24 通りを同時に書かせる場所がないので、8 通りずつ
    n = 0
    for k, frame in enumerate((False, False, False, True) if small else (False, True)):
        got = write(pipe, request, head, seed + k, rows=8 if small else 24, frame=frame)
        n += len(got)
        ok = [a for a in got if usable(a)]
        if ok:
            return random.Random(seed).choice(ok), n, len(ok)
    return None, n, 0
