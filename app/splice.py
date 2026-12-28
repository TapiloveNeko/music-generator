"""修正した部分（サビなど）だけを、元の曲に差し替える

YuE2 には曲の一部分だけを作り直す機能がないので、修正後の楽譜で曲全体を作り直し、
変えた区切りの部分だけを切り出して、元の曲の同じ場所に入れる。

修正していない部分が変わらないための決まり（2026-11-15）:
  1. 出来上がりは、元の曲を読み込んだ音のデータ（16 ビット）の写しから始め、差し替える範囲の中だけを書き換える。
     つなぎ目の切り替え（60 ミリ秒）も範囲の内側で行う
  2. 保存は FLAC（音を劣化させない形式）。mp3 に保存し直すと範囲の外も少し変わるため
  3. 保存したあと読み直して、範囲の外が元の曲と 1 サンプルも違わないことを確かめる。違えば失敗にする
  4. 範囲の端は楽譜からの計算だと実際の歌とずれることがあるので、元の曲の歌の言葉の時間（歌詞の時間合わせの結果）から、
     前後の行の歌にかからない、一番音の小さい所に動かす
  5. 差し替えられない区切りがあれば（長さが合わないなど）、黙って飛ばさず失敗にする
"""
import subprocess

import numpy as np
import soundfile as sf

FADE = 0.06
SEARCH = 2.0        # 範囲の端を動かしてよい幅（秒）
WIDEN = 8.0         # 近くに切れ目がないとき、差し替える範囲を外側へ広げてよい幅（秒）
GUARD = 0.25        # 前の行の最後の言葉の始まりから、この秒数は歌が続いているとみなす（伸ばしの途中で切らない）


class SpliceError(Exception):
    pass


def rate_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                          "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    return int(out.split()[0])


def load16(path, sr):
    """ffmpeg で 2ch・16 ビットの整数のまま読む（元の曲はこの値をそのまま出来上がりに使う）"""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "2", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def envelope(x, sr, hop):
    m = x.astype(np.float32).mean(1) / 32768
    n = len(m) // hop
    return np.sqrt((m[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


def onset_env(x, sr, hop):
    e = envelope(x, sr, hop)
    d = np.diff(np.log(e), prepend=np.log(e[0]))
    return np.maximum(d, 0)


def offset(orig, new, exclude, sr, max_shift=0.3):
    """new を何サンプルずらすと orig に重なるか（変えた区切りは比べる対象から外す）"""
    hop = sr // 100
    a, b = onset_env(orig, sr, hop), onset_env(new, sr, hop)
    n = min(len(a), len(b))
    mask = np.ones(n, bool)
    for s, e in exclude:
        mask[int(s * 100):int(e * 100)] = False
    a, b = a[:n] * mask, b[:n] * mask
    k = int(max_shift * 100)
    best, shift = -1, 0
    for d in range(-k, k + 1):
        v = float(np.dot(a[d:], b[:n - d])) if d >= 0 else float(np.dot(a[:n + d], b[-d:]))
        if v > best:
            best, shift = v, d
    return shift * hop


def sung_times(timing):
    """歌詞の時間合わせの結果から、言葉の始まりの時刻（行ごと）"""
    lines = []
    for l in timing or []:
        ts = [u["t"] for u in l.get("units", []) if u.get("t") is not None]
        if ts:
            lines.append(sorted(ts))
    return lines


def safe_edge(t, lines, loud, side):
    """範囲の端 t を、歌のない所に動かす。side='start' なら、t より前に終わる行と t より後に始まる行の間。
    その間で、元の曲と新しい曲を合わせた音の大きさが一番小さい所（息つぎ・休み）を選ぶ。歌の言葉の時間がなければ t のまま"""
    if not lines:
        return t
    # t をまたぐ行があれば、その行の前（start）／後（end）の切れ目を使う
    gaps = []
    ends = [l[-1] + GUARD for l in lines]
    starts = [l[0] for l in lines]
    order = sorted(range(len(lines)), key=lambda i: starts[i])
    for k in range(len(order) + 1):
        lo = ends[order[k - 1]] if k > 0 else 0.0
        hi = starts[order[k]] if k < len(order) else 1e9
        if hi - lo > 0.05:
            gaps.append((lo, hi))
    near = [(lo, hi) for lo, hi in gaps if lo - SEARCH <= t <= hi + SEARCH]
    if not near:
        # 2026-11-24: A メロから B メロへ歌が続けて流れる曲で、つなぎ目の ±2 秒に切れ目がなく、修正が失敗した。
        # 差し替える範囲を、外側（start なら前、end なら後ろ）の一番近い切れ目まで広げる（最大 8 秒）。
        # 広げた分は作り直した曲の音になるが、その区切りの楽譜は元のままなので、同じメロディー・歌詞を歌っている
        out_ = [(lo, hi) for lo, hi in gaps if (hi <= t + SEARCH and t - hi <= WIDEN) ] if side == "start" else \
               [(lo, hi) for lo, hi in gaps if (lo >= t - SEARCH and lo - t <= WIDEN)]
        if out_:
            lo, hi = (max(out_, key=lambda g: g[1]) if side == "start" else min(out_, key=lambda g: g[0]))
            i0, i1 = int(lo * 100), max(int(lo * 100) + 1, int(min(hi, lo + SEARCH) * 100))
            seg = loud[i0:i1]
            return (i0 + int(np.argmin(seg))) / 100 if len(seg) else (lo + hi) / 2
        raise SpliceError(f"{t:.1f}秒の前後 {WIDEN:.0f} 秒に、歌の切れ目が見つかりません")
    lo, hi = min(near, key=lambda g: 0 if g[0] <= t <= g[1] else min(abs(t - g[0]), abs(t - g[1])))
    lo, hi = max(lo, t - SEARCH), min(hi, t + SEARCH)
    if hi <= lo:
        raise SpliceError(f"{t:.1f}秒の近くの歌の切れ目が短すぎます")
    i0, i1 = int(lo * 100), max(int(lo * 100) + 1, int(hi * 100))
    seg = loud[i0:i1]
    return (i0 + int(np.argmin(seg))) / 100 if len(seg) else t


def splice(orig_path, new_path, sections, out_path, orig_timing=None):
    """sections = [[開始秒, 終了秒], ...]（楽譜からの計算）。差し替えた曲を out_path（FLAC）に書く。
    返り値: {"offset": ずれ（秒）, "sections": 実際に差し替えた範囲}。差し替えられなければ SpliceError"""
    sr = rate_of(orig_path)
    orig, new = load16(orig_path, sr), load16(new_path, sr)
    off = offset(orig, new, sections, sr)
    lines = sung_times(orig_timing)
    hop = sr // 100
    lo_o, lo_n = envelope(orig, sr, hop), envelope(new, sr, hop)
    n = min(len(lo_o), len(lo_n) + off // hop) if off >= 0 else min(len(lo_o), len(lo_n))
    loud = lo_o[:n].copy()
    shift = off // hop
    for i in range(n):   # 新しい曲は、ずれの分だけ動かして足す
        j = i - shift
        if 0 <= j < len(lo_n):
            loud[i] += lo_n[j]
    # 隣り合う区切り（イントロと A メロなど）は、まとめて 1 つの範囲として差し替える（その間で切らない）
    merged = []
    for s_, e_ in sorted(sections):
        if merged and s_ - merged[-1][1] < 0.05:
            merged[-1][1] = max(merged[-1][1], e_)
        else:
            merged.append([s_, e_])
    sections = merged
    used = []
    out = orig.copy()
    f = int(FADE * sr)
    ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
    for s, e in sections:
        s2 = 0.0 if s <= 0.05 else safe_edge(s, lines, loud, "start")
        e2 = e if e * sr >= len(out) - 1 else safe_edge(e, lines, loud, "end")
        a, b = int(s2 * sr), min(int(e2 * sr), len(out))
        na, nb = a - off, b - off
        if na < 0 or nb > len(new) or b - a <= 2 * f:
            raise SpliceError(f"{s:.1f}〜{e:.1f}秒を差し替えられません（作り直した曲の長さが合いません）")
        seg = new[na:nb].astype(np.float32)
        # 音量を、差し替える場所の元の曲に合わせる（大きく変えすぎない）
        g = np.clip(np.sqrt((orig[a:b].astype(np.float32) ** 2).mean() + 1e-9) / np.sqrt((seg ** 2).mean() + 1e-9), 0.7, 1.4)
        seg *= g
        w = np.ones(b - a, np.float32)
        if a > 0:
            w[:f] = ramp
        if b < len(out):
            w[-f:] = ramp[::-1]
        mix = orig[a:b].astype(np.float32) * (1 - w[:, None]) + seg * w[:, None]
        out[a:b] = np.clip(np.round(mix), -32768, 32767).astype(np.int16)
        used.append([round(s2, 2), round(e2, 2)])
    sf.write(out_path, out, sr, format="FLAC", subtype="PCM_16")
    # 確かめ: 読み直して、範囲の外が元の曲と同じか
    back, _ = sf.read(out_path, dtype="int16", always_2d=True)
    keep = np.ones(len(orig), bool)
    for s2, e2 in used:
        keep[int(s2 * sr):min(int(e2 * sr), len(orig))] = False
    if len(back) != len(orig) or not np.array_equal(back[keep], orig[keep]):
        raise SpliceError("差し替えた曲で、修正していない部分が元の曲と一致しませんでした")
    return {"offset": off / sr, "sections": used}


def join_from(orig_path, new_path, sec, out_path):
    """BGM の「ここから先」の修正: sec より前は元の曲の音をそのまま使い、sec から先を作り直した曲にする（FLAC で保存）。
    作り直した曲は、sec の前の部分も同じ音の記号から作ってあるので、sec の直前 1 秒の波形で位置を合わせ、0.08 秒重ねてつなぐ。
    直前の波形が元の曲と似ていなければ SpliceError。返り値: つなぎ目の一致（1 が同じ）"""
    sr = rate_of(orig_path)
    orig, new = load16(orig_path, sr), load16(new_path, sr)
    c, w, m = int(sec * sr), int(0.08 * sr), int(0.05 * sr)
    if c < sr + m or c > len(orig) or c + m + sr > len(new):
        raise SpliceError(f"{sec:.1f}秒からは作り直せません（曲の長さが合いません）")
    x = orig[c - sr:c].astype(np.float64).mean(1)
    y = new[c - sr - m:c + m].astype(np.float64).mean(1)
    x -= x.mean()
    dot = np.fft.irfft(np.fft.rfft(y, 4 * sr) * np.conj(np.fft.rfft(x, 4 * sr)), 4 * sr)[:2 * m + 1]
    e = np.concatenate([[0.0], np.cumsum(y ** 2)])
    r = dot / np.sqrt((x ** 2).sum() * (e[sr:sr + 2 * m + 1] - e[:2 * m + 1]) + 1e-9)
    d = int(np.argmax(r)) - m
    if (x ** 2).mean() > 100 and r.max() < 0.7:   # ほぼ無音の所では波形を比べられないので、そのままつなぐ
        raise SpliceError("作り直した曲の手前の部分が元の曲と合わず、自然につなげませんでした")
    if (x ** 2).mean() <= 100:
        d = 0
    t = np.sin(np.linspace(0, np.pi / 2, w))[:, None] ** 2
    mix = orig[c - w:c] * (1 - t) + new[c - w + d:c + d] * t
    out = np.concatenate([orig[:c - w], np.clip(np.round(mix), -32768, 32767).astype(np.int16), new[c + d:]])
    sf.write(out_path, out, sr, format="FLAC", subtype="PCM_16")
    back, _ = sf.read(out_path, dtype="int16", always_2d=True)
    if not np.array_equal(back[:c - w], orig[:c - w]):
        raise SpliceError("残すはずの部分が元の曲と一致しませんでした")
    return float(r.max())
