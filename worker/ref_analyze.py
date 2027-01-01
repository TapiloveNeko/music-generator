"""参考曲の中身を測る（Mac で動かす。GPU なし）

測るもの（2026-11-15 ユーザーが重要とした項目）:
  - 曲の構成と長さ（区切りごとの秒数・小節数。くり返しから同じ部分を見つけ、どこがサビらしいかを推定）
  - 盛り上がり方の流れ（区切りごとの音の厚さ・ドラムの密度・歌の高さ）
  - 歌い方（張り上げ・伸ばし・揺れ（ビブラート）・跳躍・語るような歌い方の度合い）
  - 歌の高さの範囲（区切りごと）と、1秒あたりに歌う音の数（早口の度合い）
  - ドラム・ベース・ギターの演奏の型（16分の格子にした、区切りごとの代表的な1小節の型）
  - コード進行（キーの何度か。キーを変えてもそのまま使えるように）
メロディそのもの（音の並び）は出さない（盗作防止）。

使い方: python ref_analyze.py 曲.mp3 分けた音のフォルダ 出力.json
  分けた音のフォルダ: Demucs（htdemucs_6s）の Vocals/Drums/Bass/Guitar/Piano/Other.wav
"""
import json
import sys
from collections import Counter

import librosa
import numpy as np

SR = 22050
HOP = 256
NOTE = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
DEG = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def midi_name(m):
    m = int(round(m))
    return f"{NOTE[m % 12]}{m // 12 - 1}"


# ---------------- 拍と小節 ----------------
def beats_and_bars(mix, drums, bpm_hint=None):
    """拍はドラムの音の立ち上がりから取る（テンポが分かっていれば、そのテンポに固定）"""
    env = librosa.onset.onset_strength(y=drums, sr=SR, hop_length=HOP)
    kw = dict(bpm=bpm_hint) if bpm_hint else dict(start_bpm=120)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, units="time", tightness=400, **kw)
    return float(np.atleast_1d(tempo)[0]), np.asarray(beats)


def bars_from(beats, hits):
    """小節の頭: 4 拍ごとの 4 通りの位置のうち、1 拍目にキック、2・4 拍目にスネアが一番よくそろう位置"""
    def near(times, at):
        if not len(times):
            return np.zeros(len(at))
        return np.array([np.min(np.abs(times - x)) < 0.05 for x in at], float)
    k, s = near(hits["キック"], beats), near(hits["スネア"], beats)
    score = [k[p::4].mean() + s[p + 1::4].mean() + s[p + 3::4].mean() - s[p::4].mean() for p in range(4)]
    return beats[int(np.argmax(score))::4]


# ---------------- 区切り ----------------
def bar_features(mix, bars):
    chroma = librosa.feature.chroma_cqt(y=mix, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=mix, sr=SR, hop_length=HOP, n_mfcc=13)
    fr = librosa.time_to_frames(bars, sr=SR, hop_length=HOP)
    fr = np.append(fr, chroma.shape[1])
    C = np.stack([chroma[:, a:b].mean(1) for a, b in zip(fr[:-1], fr[1:])])
    M = np.stack([mfcc[:, a:b].mean(1) for a, b in zip(fr[:-1], fr[1:])])
    return C, M


def segment(C, M, vocal_on, energy, pitch):
    """小節ごとの特徴から区切りの境目を決める（音色と和音の変わり目＋歌の入り／抜け＋歌の高さの変わり目）。2 小節単位に寄せる"""
    n = len(C)
    X = np.hstack([librosa.util.normalize(C, axis=1), (M - M.mean(0)) / (M.std(0) + 1e-9) * 0.5])
    # 前後 4 小節の違い（novelty）
    nov = np.zeros(n)
    for i in range(4, n - 3):
        a, b = X[i - 4:i].mean(0), X[i:i + 4].mean(0)
        nov[i] = np.linalg.norm(a - b)
    nov += np.abs(np.diff(np.r_[vocal_on[0], vocal_on])) * nov.max() * 0.6
    nov += np.abs(np.diff(np.r_[energy[0], energy])) / (np.ptp(energy) + 1e-9) * nov.max() * 0.4
    # 歌の高さの変わり目（サビで高くなるなど）。前後 4 小節の歌の高さの中央値が 4 半音違えば、歌の入り／抜けと同じくらい強い境目
    base = nov.max()
    for i in range(4, n - 3):
        a, b = pitch[i - 4:i], pitch[i:i + 4]
        if np.sum(~np.isnan(a)) >= 2 and np.sum(~np.isnan(b)) >= 2:
            nov[i] += min(abs(np.nanmedian(b) - np.nanmedian(a)) / 4, 1) * base * 0.8
    bounds = [0]
    order = np.argsort(-nov)
    for i in order:
        if nov[i] < np.percentile(nov, 70):
            break
        if all(abs(i - b) >= 4 for b in bounds):
            bounds.append(int(i))
    bounds = sorted(set(bounds + [n]))
    # 長さを 2 小節単位に
    out = [bounds[0]]
    for b in bounds[1:-1]:
        b2 = out[-1] + max(2, int(round((b - out[-1]) / 2)) * 2)
        if b2 < n and b2 - out[-1] >= 2:
            out.append(b2)
    out.append(n)
    return sorted(set(out))


def label_sections(segs, C, M, vocal_on, energy, pitch):
    """同じ中身の区切りに同じ記号（A, B, C…）。
    名前: 歌のない区切りはイントロ／間奏／アウトロ。歌のある区切りのうち、歌の高さが一番高い区切りから 2 半音以内をサビ、
    サビの直前の歌の区切りを B メロ、残りを A メロとする（2026-11-16: 音色だけで決めると、分ける AI の結果のわずかな揺れで名前が変わった）"""
    X = np.hstack([librosa.util.normalize(C, axis=1), (M - M.mean(0)) / (M.std(0) + 1e-9) * 0.3])
    reps = [X[a:b].mean(0) for a, b in zip(segs[:-1], segs[1:])]
    labels, protos = [], []
    for r in reps:
        d = [np.linalg.norm(r - p) for p in protos]
        if d and min(d) < 0.55:
            labels.append(int(np.argmin(d)))
        else:
            protos.append(r)
            labels.append(len(protos) - 1)
    info = []
    for (a, b), l in zip(zip(segs[:-1], segs[1:]), labels):
        pv = pitch[a:b]
        info.append({"label": chr(65 + l), "bars": [int(a), int(b)], "vocal": float(vocal_on[a:b].mean()),
                     "energy": float(energy[a:b].mean()),
                     "pitch": float(np.nanmedian(pv)) if np.sum(~np.isnan(pv)) >= max(1, (b - a) // 2) else None})
    sung = [i for i in info if i["vocal"] >= 0.3 and i["pitch"] is not None]
    top = max((i["pitch"] for i in sung if i["bars"][1] - i["bars"][0] >= 4), default=None)
    for k, i in enumerate(info):
        if i not in sung:
            i["name"] = "イントロ" if k == 0 else ("アウトロ" if k == len(info) - 1 else "間奏")
        elif top is not None and i["pitch"] >= top - 2:
            i["name"] = "サビ"
        else:
            i["name"] = None
    # C メロ: 2 回目のサビより後で、それまでの歌の区切りに一度も出てこなかった中身（記号）の、サビではない歌の区切り
    seen, chorus_groups, prev = set(), 0, None
    for k, i in enumerate(info):
        if i["name"] == "サビ" and prev != "サビ":
            chorus_groups += 1
        later_chorus = any(j["name"] == "サビ" for j in info[k + 1:])
        if i in sung and i["name"] is None and chorus_groups >= 2 and i["label"] not in seen and later_chorus:
            i["name"] = "Cメロ"
        if i in sung:
            seen.add(i["label"])
        prev = i["name"]
    for k, i in enumerate(info):
        if i["name"] is None:
            nxt = next((j for j in info[k + 1:] if j["name"] is not None or j in sung), None)
            i["name"] = "Bメロ" if nxt is not None and nxt.get("name") == "サビ" else "Aメロ"
    return info


# ---------------- 歌 ----------------
def vocal_track(voc):
    f0, voiced, _ = librosa.pyin(voc, fmin=70, fmax=1100, sr=SR, hop_length=HOP, frame_length=2048)
    rms = librosa.feature.rms(y=voc, hop_length=HOP)[0][:len(f0)]
    t = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=HOP)
    midi = librosa.hz_to_midi(f0)
    return t, midi, voiced & (rms > np.percentile(rms, 40)), rms


def vocal_notes(t, midi, on):
    """歌の音を 1 つずつ区切る（高さが半音以上変わる・声が途切れるところで区切る）。[(始まり, 終わり, 高さ)]"""
    notes, s, cur = [], None, []
    dt = t[1] - t[0]
    for i in range(len(t)):
        if on[i] and not np.isnan(midi[i]):
            if s is not None and abs(midi[i] - np.median(cur[-5:])) > 0.8:
                if len(cur) * dt >= 0.06:
                    notes.append((t[s], t[i], float(np.median(cur))))
                s, cur = i, []
            if s is None:
                s = i
            cur.append(midi[i])
        elif s is not None:
            if len(cur) * dt >= 0.06:
                notes.append((t[s], t[i], float(np.median(cur))))
            s, cur = None, []
    return notes


def vocal_style(t, midi, on, rms, notes, a, b):
    sel = (t >= a) & (t < b) & on & ~np.isnan(midi)
    ns = [n for n in notes if a <= n[0] < b]
    if sel.sum() < 20 or not ns:
        return None
    m = midi[sel]
    sung = sum(n[1] - n[0] for n in ns)
    long_ = [n for n in ns if n[1] - n[0] >= 0.6]
    # 揺れ（ビブラート）: 長い音の中で、高さが 4〜8 回／秒 で 0.3 半音以上揺れている割合
    vib = 0
    for s, e, p in long_:
        k = (t >= s + 0.15) & (t < e) & on & ~np.isnan(midi)
        x = midi[k] - np.nanmean(midi[k])
        if len(x) > 20:
            spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
            fr = np.fft.rfftfreq(len(x), t[1] - t[0])
            band = (fr > 4) & (fr < 8)
            if band.any() and np.ptp(x) > 0.3 and spec[band].max() > 0.5 * spec[1:].max():
                vib += 1
    jumps = [abs(ns[i + 1][2] - ns[i][2]) for i in range(len(ns) - 1) if ns[i + 1][0] - ns[i][1] < 0.3]
    top = np.percentile(m, 95)
    loud_hi = rms[sel][m >= top - 1].mean() / (rms[sel].mean() + 1e-9)
    return {
        "音域": f"{midi_name(np.percentile(m, 3))}〜{midi_name(np.percentile(m, 97))}",
        "中心の高さ": midi_name(np.median(m)),
        "1秒あたりの音の数": round(len(ns) / (b - a), 1),
        "歌っている時間の割合": round(sung / (b - a), 2),
        "伸ばす音（0.6秒以上）の数": len(long_),
        "ビブラートのある伸ばし": vib,
        "平均の跳躍（半音）": round(float(np.mean(jumps)), 1) if jumps else 0,
        "高い音での声の強さ（平均を1）": round(float(loud_hi), 2),
        "高さの細かい動き（語り寄りほど小さい）": round(float(np.mean(np.abs(np.diff(m)))), 3),
    }


# ---------------- ドラム ----------------
DRUM_PARTS = (("キック", "kick"), ("スネア", "snare"), ("ハイハット", "hh"), ("タム", "toms"), ("クラッシュ", "crash"), ("ライド", "ride"))


def drum_hits(drum_dir):
    """ドラムを打楽器ごとに分けた音（DrumSep）から、それぞれの叩いた時刻"""
    out = {}
    for name, f in DRUM_PARTS:
        y = load(f"{drum_dir}/{f}.wav")
        env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP).astype(np.float64)
        # 小さすぎる音（ほかの打楽器のもれ）は数えない
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
        floor = np.percentile(rms, 98) * 0.12
        on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="frames", backtrack=False, wait=3)
        on = [o for o in on if rms[min(o + 2, len(rms) - 1)] > floor]
        out[name] = librosa.frames_to_time(np.array(on, int), sr=SR, hop_length=HOP)
    return out


def grid(times, bars, a, b, steps=16):
    """小節 a〜b の各小節で、16分の格子のどこに音があるか（0/1）。小節ごとの並び"""
    rows = []
    for i in range(a, b):
        s = bars[i]
        e = bars[i + 1] if i + 1 < len(bars) else s + (bars[1] - bars[0])
        r = [0] * steps
        for x in times:
            if s - 0.03 <= x < e - 0.03:
                r[min(steps - 1, int(round((x - s) / (e - s) * steps)))] = 1
        rows.append(tuple(r))
    return rows


def common_pattern(rows):
    """16分の格子の位置ごとに、何割の小節で鳴っているか。
    型の文字: X=ほとんどの小節（6割以上）、x=ときどき（3〜6割）、-=ほぼ鳴らない。
    2つ目の値: 型どおりに鳴る割合（ばらつきが小さいほど 1 に近い）"""
    if not rows:
        return None, 0
    r = np.array(rows, float).mean(0)
    text = "".join("X" if v >= 0.6 else ("x" if v >= 0.3 else "-") for v in r)
    on = r >= 0.6
    agree = float(np.mean([np.mean(np.array(row, bool) == on) for row in rows]))
    return text, agree


def pattern_text(p):
    return p


# ---------------- ベース・ギター ----------------
def notes_of(path):
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    _, _, ev = predict(path, ICASSP_2022_MODEL_PATH, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=60)
    return [(float(s), float(e), int(p)) for s, e, p, a, _ in ev]


def part_feel(notes, bars, a, b, low_only=False):
    sel = [n for n in notes if bars[a] <= n[0] < (bars[b] if b < len(bars) else 1e9)]
    if not sel:
        return None
    dur = (bars[b] if b < len(bars) else sel[-1][1]) - bars[a]
    onsets = sorted(set(round(n[0], 2) for n in sel))
    rows = grid(onsets, bars, a, min(b, len(bars) - 1))
    p, share = common_pattern(rows)
    # 同時に鳴る音の数（和音か単音か）
    poly = []
    for o in onsets[:400]:
        poly.append(sum(1 for n in sel if abs(n[0] - o) < 0.03))
    lens = [n[1] - n[0] for n in sel]
    pitches = [n[2] for n in sel]
    moves = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
    return {
        "代表的な1小節の型（16分。x=弾く）": pattern_text(p) if p else None,
        "その型の小節の割合": round(share, 2),
        "1秒あたりの弾く回数": round(len(onsets) / max(dur, 1e-9), 1),
        "同時に鳴る音の数（1=単音、3以上=和音）": round(float(np.median(poly)), 1),
        "音の長さの中央値（秒）": round(float(np.median(lens)), 2),
        "音の動き（半音、0に近いほど同じ音の刻み）": round(float(np.median(moves)), 1) if moves else 0,
        "音域": f"{midi_name(min(pitches))}〜{midi_name(max(pitches))}",
    }


# ---------------- コード ----------------
def chords(mix, bars, key_root, minor):
    import essentia.standard as es
    y = librosa.resample(mix, orig_sr=SR, target_sr=44100)
    w = es.Windowing(type="blackmanharris62")
    spec, peaks, hpcp_alg = es.Spectrum(), es.SpectralPeaks(orderBy="magnitude", magnitudeThreshold=1e-5, maxPeaks=60), es.HPCP(size=12)
    frames, hp = [], []
    for i, fr in enumerate(es.FrameGenerator(y, frameSize=8192, hopSize=4096)):
        f, m = peaks(spec(w(fr)))
        hp.append(hpcp_alg(f, m))
        frames.append(i * 4096 / 44100)
    hp, frames = np.array(hp), np.array(frames)
    names, _ = es.ChordsDetection(hopSize=4096, windowSize=2)(hp.astype(np.float32))
    names = np.array(names)
    out = []
    for i in range(len(bars)):
        s = bars[i]
        e = bars[i + 1] if i + 1 < len(bars) else s + 2
        half = (s + e) / 2
        bar = []
        for a, b in ((s, half), (half, e)):
            k = (frames >= a) & (frames < b)
            bar.append(Counter(names[k]).most_common(1)[0][0] if k.any() else "N")
        out.append([degree(c, key_root) for c in bar])
    return out


def degree(ch, key_root):
    if ch in ("N", ""):
        return "-"
    m = ch.endswith("m")
    r = ch[:-1] if m else ch
    r = {"A#": "Bb", "D#": "Eb", "G#": "Ab", "Db": "C#", "Gb": "F#"}.get(r, r)
    idx = NOTE.index(r) if r in NOTE else {"C#": 1}.get(r, 0)
    d = DEG[(idx - key_root) % 12]
    return d.lower() if m else d


def compress(bars_chords):
    """小節ごとのコード（キーの何度）を、同じ並びのくり返しにまとめた文字列"""
    seq = [" ".join(dict.fromkeys(b)) for b in bars_chords]
    for L in (8, 4, 2):
        if len(seq) >= 2 * L and len(seq) % L == 0:
            blocks = [tuple(seq[i:i + L]) for i in range(0, len(seq), L)]
            if len(set(blocks)) == 1:
                return " | ".join(blocks[0]) + f"  （×{len(blocks)}）"
    return " | ".join(seq)


# ---------------- まとめ ----------------
def analyze(song, stems, drum_dir, bpm_hint=None):
    mix, voc, drm = load(song), load(f"{stems}/Vocals.wav"), load(f"{stems}/Drums.wav")
    dur = len(mix) / SR
    hits = drum_hits(drum_dir)
    tempo, beats = beats_and_bars(mix, drm, bpm_hint)
    bars = bars_from(beats, hits)
    # キー: 耳に近い判定（keyjudge.py。曲全体で判定し、歌声の転調も含む。2026-12-05 から Essentia は使わない）
    # 外れ音は、歌詞の所に限らないと間奏の掛け声や楽器の混ざりを拾うので、歌詞の分からない参考曲では出さない
    import keyjudge
    acc_k = sum(load(f"{stems}/{n}.wav") for n in ("Guitar", "Piano", "Other"))
    rs = lambda a, r: librosa.resample(np.asarray(a, dtype=np.float32), orig_sr=SR, target_sr=r)
    bass = load(f"{stems}/Bass.wav")
    M_k = keyjudge.measure(rs(voc, 16000), rs(bass, 16000), rs(acc_k, 22050))
    kj = keyjudge.judge(M_k)
    # 曲の構成（sections.py。music-separator と同じ）を推定して、長調・短調をサビで決め、区切りごとの長調・短調も出す（2026-12-06）
    try:
        import sections
        st_k = {"vocals": voc, "drums": drm, "bass": bass}
        for n in ("Guitar", "Piano", "Other"):
            st_k[n.lower()] = load(f"{stems}/{n}.wav")
        st_k = {k: (v if SR == 22050 else rs(v, 22050)) for k, v in st_k.items()}
        kj["sections"] = sections.estimate(st_k, M_k, kj)
        keyjudge.apply_sections(M_k, kj, kj["sections"])
    except Exception as e:
        print("曲の構成を推定できませんでした:", e, flush=True)
    kj_order = dict(kj, accidentals=[])   # 表記用: キーを出てきた順に並べる（2026-12-24）
    try:
        keyjudge._order_by_appearance(M_k, kj_order, kj.get("sections"))
    except Exception as e:
        print("キーを出てきた順に並べられませんでした:", e, flush=True)
    key, scale = keyjudge.ASCII[kj["key"]["tonic"]], kj["key"]["mode"]
    key_root = kj["key"]["tonic"]

    t, midi, on, vrms = vocal_track(voc)
    notes = vocal_notes(t, midi, on)
    # 小節ごとの、歌があるか・音の厚さ
    mrms = librosa.feature.rms(y=mix, hop_length=HOP)[0]
    mt = librosa.frames_to_time(np.arange(len(mrms)), sr=SR, hop_length=HOP)
    edges = np.append(bars, dur)
    vocal_on = np.array([on[(t >= a) & (t < b)].mean() if ((t >= a) & (t < b)).any() else 0 for a, b in zip(edges[:-1], edges[1:])]) > 0.25
    energy = np.array([20 * np.log10(mrms[(mt >= a) & (mt < b)].mean() + 1e-9) for a, b in zip(edges[:-1], edges[1:])])
    # 小節ごとの歌の高さ（中央値。歌が少ない小節は NaN）
    pitch = np.full(len(edges) - 1, np.nan)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (t >= a) & (t < b) & on & ~np.isnan(midi)
        if sel.sum() > 0.25 * ((t >= a) & (t < b)).sum():
            pitch[k] = np.median(midi[sel])
    C, M = bar_features(mix, bars)
    segs = segment(C, M, vocal_on.astype(float), energy, pitch)
    secs = label_sections(segs, C, M, vocal_on.astype(float), energy, pitch)

    bass = notes_of(f"{stems}/Bass.wav")
    gtr = notes_of(f"{stems}/Guitar.wav")
    # コードは歌とドラムを除いた伴奏（ベース・ギター・ピアノ・その他）から取る（歌のメロディの音がコードの判定を乱すため）
    acc = sum(load(f"{stems}/{n}.wav") for n in ("Bass", "Guitar", "Piano", "Other"))
    chs = chords(acc, bars, key_root, scale == "minor")

    loud_ref = np.percentile(energy, 90)
    result = {"曲の長さ（秒）": round(dur, 1), "テンポ": round(tempo, 1), "キー（測定）": f"{key} {scale}", "キー（転調を含む）": keyjudge.label(kj_order), "調性": "minor" if scale == "minor" else "major",
              "小節の数": len(bars), "区切り": []}
    for s in secs:
        a, b = s["bars"]
        ta, tb = edges[a], edges[b]
        drums = {}
        for name, times in hits.items():
            p, share = common_pattern(grid(times, bars, a, min(b, len(bars) - 1)))
            drums[name] = {"型": p, "型どおりの割合": round(share, 2),
                           "1小節あたり": round(len([x for x in times if ta <= x < tb]) / max(1, b - a), 1)}
        # フィル（区切りの最後の小節で、スネアが急に増える）
        last = [x for x in hits["スネア"] if edges[b - 1] <= x < tb]
        avg = len([x for x in hits["スネア"] if ta <= x < tb]) / max(1, b - a)
        drums["区切りの最後のフィル"] = len(last) >= avg * 2 and len(last) >= 4
        result["区切り"].append({
            "名前": s["name"], "記号": s["label"], "始まり（秒）": round(float(ta), 1), "長さ（秒）": round(float(tb - ta), 1),
            "小節": b - a,
            "盛り上がり（一番大きい所との差 dB）": round(float(s["energy"] - loud_ref), 1),
            "歌": vocal_style(t, midi, on, vrms, notes, ta, tb),
            "ドラム": drums,
            "ベース": part_feel(bass, bars, a, b),
            "ギター": part_feel(gtr, bars, a, b),
            "コード（キーの何度。小節ごと）": compress(chs[a:b]),
            "コード（小節ごと）": chs[a:b],
        })
    return result


if __name__ == "__main__":
    # python ref_analyze.py 曲 分けた音のフォルダ ドラムを分けた音のフォルダ 出力.json [BPM]
    r = analyze(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[5]) if len(sys.argv) > 5 else None)
    sys.argv[3] = sys.argv[4]
    json.dump(r, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
    print(json.dumps(r, ensure_ascii=False, indent=1)[:6000])


# ---------------- Claude に渡す文章 ----------------
def _mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def summarize(r):
    """分析結果を、Claude（曲調の指示と歌詞を書く係）に渡す日本語の文章にする。メロディの音の並びは含めない"""
    L = [f"参考曲の分析（全体 {_mmss(r['曲の長さ（秒）'])}、{r['小節の数']}小節、テンポ {r['テンポ']}）",
         *([f"注意: テンポは {r['テンポ']} と測れたが、拍の並びから数えると約 {r['拍から数えた速さ']:.0f} で、食い違っている。どちらが正しいかは分からないので、この参考曲の速さを決めつけない。"]
           if abs(r["テンポ"] - r.get("拍から数えた速さ", r["テンポ"])) > 3 else []),
         "区切りの名前は、くり返しと歌の高さからの推定。",
         "", "■ 構成（始まり / 区切り / 小節 / 一番大きい所との音量差）"]
    secs = r["区切り"]
    # 同じ名前が続く区切りはまとめる
    merged = []
    for s in secs:
        if merged and merged[-1]["名前"] == s["名前"]:
            merged[-1]["小節"] += s["小節"]
            merged[-1]["_parts"].append(s)
        else:
            merged.append(dict(s, _parts=[s]))
    for m in merged:
        sung = any((p.get("歌") or {}).get("1秒あたりの音の数", 0) >= 1.5 for p in m["_parts"])
        # 歌詞の行数の目安: 4/4 拍子で 1 行 ≒ 2 小節（歌のない区切りは見出しだけ）
        lines = f"、歌詞 {max(1, round(m['小節'] / 2))}行" if sung else "、歌なし（見出しだけ）"
        L.append(f"- {_mmss(m['始まり（秒）'])} {m['名前']} {m['小節']}小節 {m['盛り上がり（一番大きい所との差 dB）']}dB{lines}")
    L += ["", "■ 区切りの種類ごとの中身（同じ名前の区切りの代表）"]
    seen = set()
    for m in merged:
        if m["名前"] in seen:
            continue
        seen.add(m["名前"])
        s = max(m["_parts"], key=lambda x: x["小節"])
        L.append(f"【{m['名前']}】")
        v = s.get("歌")
        if v:
            # 高さは、歌った長さで数えた内訳（ref_pitch.py）があれば、そちらを書く（2027-01-01: 判定の目標は F3 なのに、ここには古い F#3 が残っていた）
            h = (((r.get("歌の高さ") or {}).get("区切り") or {}).get(PART_EN.get(m["名前"])) or {}).get("hist")
            high = f"音域 {v['音域']}（中心 {v['中心の高さ']}）"
            if h:
                import pitch_range as pr
                h = {int(p): x for p, x in h.items()}
                main = [p for p in sorted(h) if h[p] >= .03]
                high = f"よく歌う高さ {pr.nn(main[0])}〜{pr.nn(main[-1])}（中心 {pr.nn(pr.mid_of(h))}）"
            L.append(f"  歌: {high}、1秒あたり {v['1秒あたりの音の数']}音、"
                     f"歌っている時間 {int(v['歌っている時間の割合'] * 100)}%、伸ばす音 {v['伸ばす音（0.6秒以上）の数']}（うちビブラート {v['ビブラートのある伸ばし']}）、"
                     f"平均の跳躍 {v['平均の跳躍（半音）']}半音、高い音での声の強さ {v['高い音での声の強さ（平均を1）']}倍")
        d = s["ドラム"]
        L.append("  ドラム（16分の格子。X=ほぼ毎小節、x=ときどき）: " + ", ".join(
            f"{k} {d[k]['型']}" for k in ("キック", "スネア", "ハイハット") if d[k]["型"] and d[k]["型"].strip("-"))
                 + ("、区切りの最後にフィル" if d.get("区切りの最後のフィル") else ""))
        for part in ("ベース", "ギター"):
            p = s.get(part)
            if p:
                L.append(f"  {part}: 型 {p['代表的な1小節の型（16分。x=弾く）']}、1秒あたり {p['1秒あたりの弾く回数']}回、"
                         f"同時に鳴る音 {p['同時に鳴る音の数（1=単音、3以上=和音）']}、音の長さ {p['音の長さの中央値（秒）']}秒、"
                         f"音の動き {p['音の動き（半音、0に近いほど同じ音の刻み）']}半音")
        L.append(f"  コード（キーの何度）: {s['コード（キーの何度。小節ごと）']}")
    return "\n".join(L)



# ---------------- 区切りの種類ごとのコード進行（YuE2 の楽譜に差し込む） ----------------
def chord_plan(r, length=8):
    """{区切りの名前: [小節ごとのコード（キーの何度）, ...]}。同じ名前の区切りが何度も出るときは、
    区切りの頭からの小節の位置（length 小節ごとにくり返す）ごとに、各小節の前半のコードを多数決で選ぶ。
    多数決は、まず根音（何度か）で行い、長三和音か短三和音かは、6 割以上そろったときだけ採用する。そろわなければ、
    キーに自然な形（長調なら I・IV・V は長、ii・iii・vi は短）にする（2026-11-16: 判定の揺れで A♭メジャーの曲に A♭m などが混じった）。
    コードが取れない（"-"）小節は、前の小節のコードを続ける"""
    minor_key = r.get("調性") == "minor"
    natural_minor = {2, 4, 9, 11} if not minor_key else {0, 5, 7}      # 根音（I からの半音）で、短三和音が自然なもの
    names = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]

    def root(c):
        u = c.upper()
        return names.index(u.replace("B", "b", 1)) if u.startswith("B") else names.index(u)

    votes = {}
    for s in r["区切り"]:
        for k, bar in enumerate(s.get("コード（小節ごと）") or []):
            c = bar[0] if bar else "-"
            if c != "-":
                try:
                    votes.setdefault(s["名前"], {}).setdefault(k % length, []).append((root(c), c[-1].islower()))
                except ValueError:
                    pass
    plan = {}
    for name, pos in votes.items():
        n = max(pos) + 1
        seq, last = [], None
        for k in range(n):
            if k in pos:
                rt = Counter(x[0] for x in pos[k]).most_common(1)[0][0]
                q = [m for x, m in pos[k] if x == rt]
                share_minor = sum(q) / len(q)
                minor = True if share_minor >= 0.6 else (False if share_minor <= 0.4 else rt in natural_minor)
                if 0.4 < share_minor < 0.6 or len(q) < 2:
                    minor = rt in natural_minor
                c = names[rt].lower() if minor else names[rt]
            else:
                c = last
            seq.append(c)
            last = c
        seq = [c or next((x for x in seq if x), "I") for c in seq]
        if len(seq) == 8 and seq[:4] == seq[4:]:
            seq = seq[:4]
        plan[name] = seq
    return plan


SECTION_EN = {"Aメロ": "verse", "Bメロ": "pre-chorus", "サビ": "chorus", "Cメロ": "bridge"}


PART_EN = {"Aメロ": "verse", "Bメロ": "pre-chorus", "サビ": "chorus", "Cメロ": "bridge"}


def is_full_song(r):
    """曲全体か（2026-12-04）。区切りの名前（一番高い所がサビ…）は曲全体を前提にした決まりなので、曲の一部だけのファイルでは当てにならない。
    1 分半以上あり、サビとサビ以外の歌の区切りが両方見つかったときだけ、曲全体とみなす。それ以外は、どの部分かをユーザーに聞く"""
    names = {s["名前"] for s in r.get("区切り", []) if s.get("歌")}
    return r.get("曲の長さ（秒）", 0) >= 90 and "サビ" in names and bool(names - {"サビ"})


def _with_hist(t, hist):
    """目標 t に、キーの判定と同じ読み方で測った歌の内訳（ref_pitch.py）を足し、真ん中の高さと一番低い音をそちらの値にする（2027-01-01）"""
    import pitch_range as pr
    hist = {n: h for n, h in hist.items() if h}
    if not t or not hist:
        return t
    hs = {n: {int(p): v for p, v in h["hist"].items()} for n, h in hist.items()}
    lows = [min(p for p in h if sum(v for q, v in h.items() if q <= p) >= .02) for h in hs.values()]   # 一番下の 2% は、読み誤りが混じる
    return dict(t, targets=dict(t["targets"], **{n: pr.mid_of(h) for n, h in hs.items()}), floor=min(lows), hist=hist)


def part_target(r, part):
    """曲の一部だけの参考曲を、ユーザーが答えた部分（part: Aメロ／Bメロ／サビ／Cメロ）の目標にする。
    その部分の歌の真ん中の高さ（区切りごとの値の真ん中）と最低音を、その区切りの種類だけの目標にする。ほかの区切りは比べない"""
    import librosa
    import statistics
    cs, lows, rates = [], [], []
    for s in r.get("区切り", []):
        v = s.get("歌")
        if not v:
            continue
        cs.append(int(librosa.note_to_midi(v["中心の高さ"])))
        lows.append(int(librosa.note_to_midi(v["音域"].split("〜")[0])))
        if v.get("1秒あたりの音の数", 0) >= 1.5:
            rates.append(v["1秒あたりの音の数"])
    if not cs or part not in PART_EN:
        return None
    c = int(round(statistics.median(cs)))
    lows = [lo for lo in lows if c - lo <= 7] or lows
    en = PART_EN[part]
    t = {"targets": {en: c}, "floor": min(lows), "rates": ({en: round(statistics.median(rates), 2)} if rates else {}), "part": part}
    return _with_hist(t, {en: (r.get("歌の高さ") or {}).get("全体")})


def old_range_target(r):
    """YuE2 の楽譜を合わせる目標: 区切りの種類ごとの歌の中心（最初に出てきた区切りの値。MIDI 番号）と、歌の最低音。
    最低音は、中心より 7 半音より下の値を測り間違い（別の音を拾った）として除いてから一番低いもの"""
    import librosa
    targets, lows, rates = {}, [], {}
    for s in r.get("区切り", []):
        v = s.get("歌")
        if not v or s["名前"] not in SECTION_EN:
            continue
        if v.get("1秒あたりの音の数", 0) >= 1.5:   # 区切りの種類ごとの、歌の速さ（最初に出てきた、歌のある区切りの値）
            rates.setdefault(SECTION_EN[s["名前"]], v["1秒あたりの音の数"])
        c = int(librosa.note_to_midi(v["中心の高さ"]))
        lo = int(librosa.note_to_midi(v["音域"].split("〜")[0]))
        targets.setdefault(SECTION_EN[s["名前"]], c)
        if c - lo <= 7:
            lows.append(lo)
    return {"targets": targets, "floor": min(lows) if lows else None, "rates": rates} if targets else None


def range_target(r):
    """YuE2 に合わせさせる目標（区切りの種類ごとの真ん中の高さ・一番低い音・歌の速さ・音の内訳）"""
    return _with_hist(old_range_target(r), (r.get("歌の高さ") or {}).get("区切り") or {})
