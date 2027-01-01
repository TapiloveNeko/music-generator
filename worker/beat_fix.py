# 歌い出しの拍だけが指定と違う所を、Mac の上で、その言葉の声だけを指定の拍へ動かして直す（Modal は使わない）。
# 2026-11-23: YuE2 は楽譜の歌い出しをずらしても 6 割ほどしか指定の拍で歌わず、作り直し 3 回では直しきれなかった。
# 前に Demucs で抜き出した声を動かしたときは、伴奏の側に元の声が残り、動かした声とずれて重なって途切れた（「ゴ」「才」のあと）。
# BS-RoFormer で抜き出すと伴奏に声がほぼ残らず、曲の 30 秒で、途切れ 0 ms・元の声の残り 0 ms、ユーザーの耳でも表拍になったと確かめた。
# 手順（言葉ごと）:
#   1. その言葉の前後（4 秒前〜6 秒後）を切り出し、BS-RoFormer で声と伴奏に分ける
#   2. 声の高さが出始めた所（母音の始まり）を、指定の拍（表拍 = 拍の頭、裏拍 = 拍の真ん中）の一番近い所へ動かす。
#      前が静かなら前へ（言葉を縮めない）、前に声があれば後ろへ。言葉から次の息継ぎまでをまとめて伸び縮みさせ、終わりの位置は変えない
#   3. 動かした所だけ「伴奏 + 動かした声」に入れ替える（前後 0.05 秒でつなぐ）。元の曲から声を引き算しないので、打ち消し合いが起きない
#   4. 入れ替えた音をもう一度分けて、途切れ・元の声の残り・新しい拍を測る。どれかが外れたら元に戻す
import os, subprocess, tempfile
import numpy as np
import soundfile as sf

MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODEL_DIR = os.environ.get("MG_MODEL_DIR") or os.path.expanduser("~/.cache/audio-separator-models")
SEP_SR = 44100   # BS-RoFormer が出す音の細かさ（2026-11-23: 曲は 48kHz。そろえずに重ねて時刻がずれた）
_sep = None


def _separator(out_dir):
    global _sep
    from audio_separator.separator import Separator
    if _sep is None:
        _sep = Separator(output_dir=out_dir, output_format="WAV", model_file_dir=MODEL_DIR)
        _sep.load_model(model_filename=MODEL)
    _sep.output_dir = out_dir
    if getattr(_sep, "model_instance", None) is not None:
        _sep.model_instance.output_dir = out_dir
    return _sep


def separate(y, sr, work):
    """y（[サンプル, ch]・sr）を声と伴奏に分けて、どちらも sr・同じ長さで返す"""
    import librosa
    src = os.path.join(work, "in.wav")
    y44 = np.stack([librosa.resample(y[:, c].astype(np.float32), orig_sr=sr, target_sr=SEP_SR) for c in range(y.shape[1])], 1) if sr != SEP_SR else y
    sf.write(src, y44, SEP_SR)
    files = _separator(work).separate(src)
    out = {}
    for f in files:
        x, s2 = sf.read(os.path.join(work, os.path.basename(f)), always_2d=True)
        if s2 != sr:
            x = np.stack([librosa.resample(x[:, c].astype(np.float32), orig_sr=s2, target_sr=sr) for c in range(x.shape[1])], 1)
        x = librosa.util.fix_length(x, size=len(y), axis=0)
        out["voc" if "(Vocals)" in f else "ins"] = x
        os.remove(os.path.join(work, os.path.basename(f)))
    return out["voc"], out["ins"]


def _env(x, sr):
    m = x.mean(1) if x.ndim == 2 else x
    h = int(0.01 * sr)
    return np.array([np.sqrt((m[i:i + h] ** 2).mean()) for i in range(0, len(m) - h, h)])


def _vowel_start(voc, sr, a, b):
    """[a, b] 秒の中で、声の高さが出始めた時刻（母音の始まり）"""
    import librosa
    m = voc.mean(1).astype(np.float32)
    s = m[int(a * sr):int(b * sr)]
    f0, vf, _ = librosa.pyin(s, fmin=80, fmax=800, sr=sr, frame_length=2048, hop_length=int(0.01 * sr))
    if not vf.any():
        return None, None
    k = int(np.argmax(vf))
    return a + k * 0.01, float(np.nanmedian(librosa.hz_to_midi(f0[k:k + 20])))


def fix_word(y, sr, r, work, log=print):
    """y（曲全体）の、歌い始めの確認の結果 r の言葉を指定の拍へ動かす。直せたら新しい y と報告、直せなければ (None, 報告)"""
    import librosa
    beat, shb = float(r["_beat_sec"]), float(r["_shb"])
    want = (r.get("_want") or {}).get("beat")
    t_v0 = float(r.get("_t0") or r["秒"])
    t_on = float(r.get("_onset") or t_v0)
    w0, w1 = max(0.0, t_on - 4.0), min(len(y) / sr, t_on + 6.0)
    seg = y[int(w0 * sr):int(w1 * sr)]
    voc, ins = separate(seg, sr, work)
    env = _env(voc, sr); top = np.percentile(env, 95) + 1e-9
    tv, _m = _vowel_start(voc, sr, max(0.0, t_v0 - w0 - 0.3), min(len(seg) / sr, t_v0 - w0 + 0.5))
    tv = tv if tv is not None else t_v0 - w0
    on = min(t_on - w0, tv)   # 言葉の声が出始めた所（子音を含む）
    # 句の終わり: 母音のあとで、声が 0.12 秒以上小さくなる所（最長 3 秒）
    pe = None
    for k in range(int(tv * 100) + 10, min(len(env) - 12, int((tv + 3.0) * 100))):
        if (env[k:k + 12] < 0.15 * top).all():
            pe = k / 100; break
    pe = pe or min(len(seg) / sr - 0.1, tv + 3.0)
    # 指定の拍の位置（曲の時刻）
    q = (tv + w0 - shb) / beat
    base = 0.0 if want == "on" else 0.5
    cand = [(np.floor(q - base) + base + i) * beat + shb - w0 for i in (0, 1)]
    quiet = 0.0
    k = int(on * 100) - 1
    while k > 0 and env[k] < 0.15 * top:
        quiet += 0.01; k -= 1
    d = None
    for c in cand:
        dd = c - tv
        if abs(dd) > 0.75 * beat:
            continue
        if dd < 0 and -dd > quiet - 0.05:
            continue   # 前に声があるので前へは動かせない
        if d is None or abs(dd) < abs(d) - 0.02 or (abs(abs(dd) - abs(d)) <= 0.02 and dd < 0):
            d = dd
    rep = {"区切り": r.get("区切り"), "言葉": r.get("言葉"), "元の母音の始まり": round(tv + w0, 2)}
    if d is None or abs(d) < 0.02:
        rep["結果"] = "動かせる位置がありませんでした"
        return None, rep
    pad = 0.05
    a, b = int(max(0, on - pad) * sr), int(pe * sr)
    a2 = int(max(0, on - pad + d) * sr)
    piece = voc[a:b]
    rate = (b - a) / max(1, b - a2)
    st = np.stack([librosa.effects.time_stretch(piece[:, c].astype(np.float32), rate=rate) for c in range(piece.shape[1])], 1)
    st = librosa.util.fix_length(st, size=b - a2, axis=0)
    newv = voc.copy()
    lo, hi = min(a, a2), b
    newv[lo:hi] = 0
    newv[a2:b] = st
    f = int(0.05 * sr)
    L0, L1 = max(0, lo - f), min(len(seg), hi + f)
    w = np.ones(L1 - L0); w[:min(f, len(w))] = np.linspace(0, 1, min(f, len(w))); w[-f:] = np.linspace(1, 0, f)
    out = seg.copy()
    out[L0:L1] = (1 - w[:, None]) * seg[L0:L1] + w[:, None] * (ins[L0:L1] + newv[L0:L1])
    # 確かめ: 入れ替えた音をもう一度分け、途切れ・元の声の残り・新しい母音の拍を測る
    v2, _i2 = separate(out, sr, work)
    en, es = _env(newv, sr), _env(v2, sr)
    n_ = min(len(en), len(es)); en, es = en[:n_], es[:n_]
    ka, kb = int(lo / sr * 100), int(hi / sr * 100)
    gap = int(((en[ka:kb] > 0.3 * top) & (es[ka:kb] < 0.15 * top)).sum()) * 10
    ghost = int(((en[ka:kb] < 0.1 * top) & (es[ka:kb] > 0.3 * top)).sum()) * 10
    tv2, _m2 = _vowel_start(v2, sr, max(0.0, tv + d - 0.3), min(len(seg) / sr, tv + d + 0.5))
    ph = (((tv2 if tv2 is not None else tv + d) + w0 - shb) / beat) % 1.0
    kind = "on" if (ph < 0.25 or ph > 0.85) else "off" if 0.35 <= ph <= 0.75 else "other"
    rep.update({"動かした量（秒）": round(d, 3), "新しい母音の始まり": round((tv2 or tv + d) + w0, 2),
                "途切れ（ms）": gap, "元の声の残り（ms）": ghost, "拍": {"on": "表拍", "off": "裏拍", "other": "拍の途中"}[kind]})
    if gap > 50 or ghost > 50 or kind != want:
        rep["結果"] = "直したあとの確かめに通らなかったので、元のままにしました"
        log("拍の直し: 確かめに通らず元に戻します", rep)
        return None, rep
    rep["結果"] = "直しました"
    y2 = y.copy()
    y2[int(w0 * sr):int(w0 * sr) + len(out)] = out
    return y2, rep


def fix_song(mp3_in, meta, mp3_out, log=print):
    """meta["entry_check"] のうち、高さは合っていて拍だけが違う言葉を全部直す。直した言葉があれば mp3_out に書き、報告を返す"""
    import librosa  # noqa: F401
    todo = [r for r in (meta.get("entry_check") or [])
            if not r.get("合った") and r.get("_pitch_ok") and (r.get("_want") or {}).get("beat")
            and r.get("拍") in ("表拍", "裏拍", "拍の途中") and r.get("拍") != r.get("指定の拍") and r.get("_beat_sec")]
    if not todo:
        return []
    work = tempfile.mkdtemp(prefix="beatfix_")
    wav = os.path.join(work, "song.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", mp3_in, wav], check=True)
    y, sr = sf.read(wav, always_2d=True)
    reps, changed = [], False
    for r in todo:
        try:
            y2, rep = fix_word(y, sr, r, work, log)
        except Exception as e:  # noqa: BLE001
            y2, rep = None, {"区切り": r.get("区切り"), "言葉": r.get("言葉"), "結果": "直せませんでした: " + str(e)[:200]}
        if y2 is not None:
            y, changed = y2, True
            r["合った"], r["拍"], r["拍を直した"] = True, rep["拍"], True
        reps.append(rep)
        log("拍の直し:", rep)
    if changed:
        sf.write(wav, y, sr)
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", wav, "-b:a", "320k", mp3_out], check=True)
    meta["beat_fixed"] = reps
    meta["entry_unfixed"] = [r for r in (meta.get("entry_check") or []) if not r.get("合った")]
    return reps
