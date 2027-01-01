"""歌詞の言葉が、曲の何秒に歌われているかを調べる（カラオケ表示用）

2026-11-14 の試験: 歌声の聞き取り（Whisper）だけで曲全体の歌詞と突き合わせると、一致は 29% で、
同じサビが3回あるため途中で場所を見失った（2番以降の歌詞がほぼ同じ時間に固まった）。そこで次の2段にした。

1. 楽譜から時間を出す（土台）
   YuE2 の楽譜には、部分（Aメロ・サビなど）ごとの時間と、歌の音符1つずつの時間がある。
   歌詞の部分（[Verse 1] など）を、楽譜の同じ名前の部分に順番に当てはめ、
   行は音符のまとまり（休符で区切られたフレーズ）に、行の中の1音（モーラ）は音符に、順番に割り当てる
2. 実際の歌声で補正する
   Demucs で声だけを取り出し、Whisper で聞き取る。聞き取った文字を、同じ部分の中だけで歌詞と突き合わせ、
   合った文字があれば、その行の時間を実際に歌った時間に合わせてずらす

返す形: {"lines": [{"tag": "[Chorus]", "units": []}, {"tag": "", "units": [{"text": "回", "t": 12.9}, ...]}, ...],
        "match_rate": 歌声の聞き取りと合った文字の割合, "score_based": 楽譜から時間を出せたか}
"""
import difflib
import os
import re
from fractions import Fraction

import numpy as np

WHISPER = "openai/whisper-large-v3-turbo"
TAG = re.compile(r"^\s*\[([^\]]*)\]\s*$")
_asr = None
_kks = None


class _Yomi:
    """読みの変換（自作。yomi.py の辞書とローマ字の表）。convert(文字列) で、言葉ごとの
    {"orig": 言葉, "hira": 読み（ひらがな）, "kana": 読み（カタカナ）, "hepburn": ローマ字} の並びを返す。
    2026-11-15: pykakasi などの道具は読みの誤りが多かったので使わない"""

    def convert(self, text):
        import yomi
        out = []
        for part in re.findall(r"[A-Za-z0-9'’\-]+|\s+|[^A-Za-z0-9\s]+", text):
            if not part.strip() or re.match(r"[A-Za-z0-9]", part):
                out.append({"orig": part, "hira": part, "kana": part, "hepburn": part})
                continue
            for w, cands in yomi.segment(part):
                h = cands[0] if cands else ""
                out.append({"orig": w, "hira": h, "kana": "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in h),
                            "hepburn": yomi.to_rom(h)})
        return out


def _kakasi():
    global _kks
    if _kks is None:
        _kks = _Yomi()
    return _kks


def reading(text):
    """読み（ひらがな・英小文字。記号と空白は除く）"""
    return "".join(re.sub(r"[^\w]", "", it["hira"].lower()) for it in _kakasi().convert(text))


def morae(unit):
    """表示単位1つの音の数（日本語はかなの数。小さい ゃゅょぁぃぅぇぉ は前の音に含める。英語は母音のかたまりの数）"""
    if not unit.strip():
        return 0
    if re.match(r"[A-Za-z]", unit):
        return max(1, len(re.findall(r"[aeiouy]+", unit.lower())))
    r = re.sub(r"[ゃゅょぁぃぅぇぉゎ]", "", reading(unit))
    return len(r)


def split_units(line):
    """表示の単位に分ける。英語は単語ごと、日本語は1文字ずつ、空白はそのまま"""
    return re.findall(r"[A-Za-z][A-Za-z'’\-]*|\s+|.", line)


def section_key(name):
    n = name.lower()
    for k in ("pre-chorus", "chorus", "verse", "bridge"):
        if k in n:
            return k
    return n.split()[0] if n else ""


# ---------------- 1. 楽譜から ----------------
def score_sections(abc):
    """[(名前, 開始秒, 終了秒, [(音符の開始秒, 長さ秒)...])]。歌の音符のある部分だけ"""
    import abc_tools
    import abc_edit
    bpm = int(re.search(r"^Q:1/4=(\d+)", abc, re.M).group(1))
    sec_per_q = 60 / bpm
    notes = abc_tools.parse(abc).voices["Vocal"].notes
    out = []
    for i, name, occ, a, b, lo, hi in abc_edit.sections(abc):
        ns = [(float(t) * sec_per_q, float(d) * sec_per_q) for t, p, d in notes if a <= float(t) * sec_per_q < b]
        if ns:
            out.append((name, a, b, ns))
    return out


def phrases(notes, gap=0.3):
    """休符（gap 秒以上のすき間）で区切った音符のまとまり"""
    out, cur = [], []
    for t, d in notes:
        if cur and t - (cur[-1][0] + cur[-1][1]) >= gap:
            out.append(cur)
            cur = []
        cur.append((t, d))
    if cur:
        out.append(cur)
    return out


def assign_lines(line_morae, notes):
    """各行に割り当てる音符の範囲 [(開始, 終了)] を決める。
    行の区切りは、音の数の比率で見当をつけ、いちばん近いフレーズの区切りに合わせる"""
    n = len(notes)
    total = sum(line_morae) or 1
    ph = phrases(notes)
    bounds, k = [0], 0
    for p in ph:
        k += len(p)
        bounds.append(k)   # フレーズの区切りの位置（音符の番号）
    cuts, acc = [0], 0
    for m in line_morae[:-1]:
        acc += m
        target = n * acc / total
        best = min(bounds, key=lambda b: abs(b - target))
        # フレーズの区切りが見当から遠すぎる（行の音の数の半分以上ずれる）ときは、見当の位置で区切る
        if abs(best - target) > max(2, 0.5 * m * n / total):
            best = int(round(target))
        cuts.append(max(best, cuts[-1]))
    cuts.append(n)
    return [(cuts[i], max(cuts[i + 1], cuts[i] + 1) if cuts[i] < n else cuts[i]) for i in range(len(line_morae))]


# ---------------- 2. 歌声から ----------------
def vocals(wav_path):
    """Demucs で声だけを取り出し、16kHz・モノラルの数値で返す（Whisper の入力の形）"""
    import torch
    import soundfile as sf
    import julius
    from demucs.apply import apply_model
    from vocal_check import _load
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = _load(device)
    x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.T.copy())
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if sr != m.samplerate:
        x = julius.resample_frac(x, sr, m.samplerate)
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        # shifts=0: ランダムにずらして計算しない（2026-11-17: 取り出すたびに歌声が少し変わり、同じ曲でも合わせ直すたびに
        # 「Stand」が 74.04 秒になったり 74.59 秒になったりした）
        out = apply_model(m, ((x - mean) / std)[None].to(device), device=device, split=True, overlap=0.25, shifts=0)[0]
    v = (out[m.sources.index("vocals")] * std + mean).mean(0)
    v = julius.resample_frac(v, m.samplerate, 16000)
    return v.cpu().numpy().astype(np.float32)


def transcribe(audio16k):
    """聞き取った読み1文字ずつの (文字, 秒) の並び"""
    global _asr
    import torch
    from transformers import pipeline
    if _asr is None:
        _asr = pipeline("automatic-speech-recognition", model=WHISPER, torch_dtype=torch.float16, device="cuda")
    res = _asr({"raw": audio16k, "sampling_rate": 16000}, return_timestamps="word", chunk_length_s=30,
               batch_size=8, generate_kwargs={"language": "japanese", "task": "transcribe"})
    out = []
    for c in res.get("chunks", []):
        t0, t1 = c["timestamp"]
        if t0 is None:
            continue
        t1 = t1 if t1 is not None else t0 + 0.2
        r = reading(c["text"])
        for k, ch in enumerate(r):
            out.append((ch, t0 + (t1 - t0) * k / max(1, len(r))))
    return out


def voiced_mask(v16k, hop_sec=0.05):
    """声が鳴っているか（0.05 秒ごと）"""
    hop = int(16000 * hop_sec)
    n = len(v16k) // hop
    e = np.sqrt((v16k[:n * hop].reshape(n, hop) ** 2).mean(1))
    return e > 0.15 * np.percentile(e, 95)


def best_lag(voiced, score_mask, lo, hi, max_lag, hop_sec=0.05):
    """区間 [lo, hi)（秒）で、楽譜の歌の時間を何秒ずらすと実際の声と一番合うか"""
    a, b = int(lo / hop_sec), min(int(hi / hop_sec), len(score_mask), len(voiced))
    if b - a < 10:
        return 0.0
    best, lag_best = -1, 0
    k = int(max_lag / hop_sec)
    for lag in range(-k, k + 1):
        # 声の側の位置（i + lag）が曲の外に出ない範囲だけで比べる（2026-11-27: 曲の頭から始まる区切りで、前へずらした所が
        # 負の位置になり、空の並びと比べて止まった。前は a - lag と書いていて、a が 0 以下のときに守れていなかった）
        i0, i1 = max(a, -lag, 0), min(b, len(voiced) - lag)
        if i1 - i0 < 10:
            continue
        sc = (voiced[i0 + lag:i1 + lag] == score_mask[i0:i1]).mean()
        if sc > best + 1e-9 or (abs(sc - best) <= 1e-9 and abs(lag) < abs(lag_best)):
            best, lag_best = sc, lag
    return lag_best * hop_sec


def score_mask_of(secs, n, hop_sec=0.05):
    m = np.zeros(n, bool)
    for _, _, _, ns in secs:
        for t, d in ns:
            m[int(t / hop_sec):int((t + d) / hop_sec) + 1] = True
    return m


# ---------------- 3. 強制アライメント（stable-ts） ----------------
_st_model = None


def _whisper():
    """stable-ts の Whisper（large-v3）。モデルは Modal の保存場所に置き、毎回ダウンロードしない"""
    global _st_model
    if _st_model is None:
        import stable_whisper
        root = "/models/whisper" if os.path.isdir("/models") else None
        _st_model = stable_whisper.load_model("large-v3", device="cuda", download_root=root)
    return _st_model


def stable_align(v16k, lyrics):
    """分かっている歌詞を、歌声に直接当てはめる（stable-ts。Whisper を使う強制アライメント）。
    2026-11-14: 楽譜をもとにした方法では、行の中の言葉の位置が歌と合わなかった（YuE2 は楽譜の音符どおりに言葉を歌っていない）。
    [(言葉, 開始秒, 終了秒)] を返す（言葉をつなげると、歌詞から空白・見出しを除いたものと同じ並び）"""
    import soundfile as sf
    tmp_ = f"/tmp/st_voc_{os.getpid()}.wav"   # 同時に動く処理どうしで同じファイルを書き合わないように
    sf.write(tmp_, v16k, 16000)
    text = "\n".join(l.strip() for l in lyrics.splitlines() if l.strip() and not TAG.match(l))
    res = _whisper().align(tmp_, text, language="ja")
    # 言葉（stable-ts の単位。「一枚」のように複数の文字のこともある）ごとに (文字列, 始まり, 終わり)
    return [(re.sub(r"\s", "", w.word), float(w.start), float(w.end)) for w in res.all_words() if w.word.strip()]


def spread_chars(words):
    """言葉の時間（始まり〜終わり）を、文字の数で等分して、1文字ずつの時間にする。
    2026-11-14: 言葉の始まりの時間を全部の文字に付けていたため、「一枚」の2文字が一気に光っていた"""
    out = []
    for text, s, e in words:
        n = len(text)
        for k, ch in enumerate(text):
            out.append([ch, s + (e - s) * k / n, s + (e - s) * (k + 1) / n])
    # 始まりが同じ時間の文字が続くときは、次の違う時間の文字までの間で順番に分ける（1文字あたり最大 0.3 秒）
    # （2026-11-14: 当てはめで「All」の長さが 0 秒になり、「All」と「in」が同時に光っていた）
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1][1] - out[i][1] < 0.03:
            j += 1
        if j > i:
            nxt = out[j + 1][1] if j + 1 < len(out) else out[j][2]
            step = min(0.3, (nxt - out[i][1]) / (j - i + 1))
            for k in range(i + 1, j + 1):
                out[k][1] = out[i][1] + step * (k - i)
        i = j + 1
    return [tuple(x) for x in out]


def singing_gaps(v16k, min_len=0.25):
    """歌っていない区間 [(始まり秒, 終わり秒)]。音程のない所が min_len 秒以上続く所。
    2026-11-14: 声の大きさで判定すると、息を吸う音（音程のない音）を歌い出しと判定し、「All」が約 0.4 秒早く光っていた。
    歌声には音程があり、息の音にはないので、音程の有無（Essentia の PitchYinProbabilistic）で判定する。
    0.25 秒未満の途切れは、言葉の中の子音（「全部」の「ぶ」の前の 0.15 秒など）なので、含めない"""
    import essentia.standard as es
    hop = 160   # 0.01 秒
    f0, vp = es.PitchYinProbabilistic(frameSize=1024, hopSize=hop, sampleRate=16000, outputUnvoiced="zero")(v16k.astype(np.float32))
    sing = (np.asarray(f0) > 0) & (np.asarray(vp) >= 0.3)
    gaps, i, n = [], 0, len(sing)
    while i < n:
        if not sing[i]:
            j = i
            while j < n and not sing[j]:
                j += 1
            if (j - i) * 0.01 >= min_len:
                gaps.append((i * 0.01, j * 0.01))
            i = j
        else:
            i += 1
    return gaps


def silent_gaps(v16k, min_len=0.3, quiet_db=-30.0):
    """本当に歌っていない区間 [(始まり, 終わり)]: 音程がなく（singing_gaps）、しかも声の音が小さい所だけ。
    音程の判定だけだと、低い声やかすれた声を無音と判定することがある（2026-11-14: 曲4 の 136.3〜140.2 秒。実際は 138.5 秒から歌っていた）"""
    hop, win = 160, 640
    x = v16k.astype(np.float32)
    n = len(x) // hop
    rms = np.array([np.sqrt(np.mean(x[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(n)])
    loud = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12)) > quiet_db
    out = []
    for a, b in singing_gaps(v16k, min_len=min_len):
        i, j = int(round(a / 0.01)), int(round(b / 0.01))
        k = i
        while k < j:   # 区間の中の、音が小さい所が続く部分だけを残す
            if loud[min(k, n - 1)]:
                k += 1
                continue
            m = k
            while m < j and not loud[min(m, n - 1)]:
                m += 1
            if (m - k) * 0.01 >= min_len:
                out.append((round(k * 0.01, 2), round(m * 0.01, 2)))
            k = m
    return out


def pyin_gaps(v16k, min_len=0.3):
    """声（音程のある音）が出ていない区間 [(始まり, 終わり)]。librosa の pYIN で判定する。
    （2026-11-14: Essentia の判定は低い声・かすれた声を無音とすることがあり、7 曲の比較では pYIN のほうが実際の歌に合った）"""
    import librosa
    f0, vflag, vprob = librosa.pyin(v16k.astype(np.float32), fmin=70, fmax=800, sr=16000, frame_length=1024, hop_length=160)
    sing = vflag & (vprob >= 0.3)
    gaps, i, n = [], 0, len(sing)
    while i < n:
        if not sing[i]:
            j = i
            while j < n and not sing[j]:
                j += 1
            if (j - i) * 0.01 >= min_len:
                gaps.append((round(i * 0.01, 2), round(j * 0.01, 2)))
            i = j
        else:
            i += 1
    return gaps


def voice_gaps(v16k, hop_sec=0.05, ratio=0.2, min_len=0.15):
    """声が途切れている区間 [(始まり秒, 終わり秒)]（声の大きさが、曲の大きい所の ratio 倍未満の所が min_len 秒以上続く所）"""
    hop = int(16000 * hop_sec)
    n = len(v16k) // hop
    e = np.sqrt((v16k[:n * hop].reshape(n, hop) ** 2).mean(1))
    quiet = e < ratio * np.percentile(e, 95)
    gaps, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * hop_sec >= min_len:
                gaps.append((i * hop_sec, j * hop_sec))
            i = j
        else:
            i += 1
    return gaps


def snap_to_voice(chars, gaps):
    """言葉の時間（始まり〜終わり）の中に声の途切れがあれば、その言葉は途切れのあとに歌い始めたものとして、
    始まりを途切れの終わりに移す。
    2026-11-14: 強制アライメントは、息つぎや休みを次の言葉の始まりに含めてしまい、フレーズの最初の言葉がフライングしていた
    （例: 「Back」を 30.94 秒としたが、31.4〜31.7 秒は声がなく、実際は 31.8 秒から。「勝」は 46.3 秒としたが、実際は 46.9 秒から）"""
    out, moved = [], []
    for ch, s, e in chars:
        s0 = s
        # (a) 言葉の時間（始まり〜終わり）の中に、途切れがすっぽり入っている
        #     （次の言葉までの間で見ると、休みの前に歌い終わる行の最後の言葉まで動いてしまったので、言葉自身の時間で見る）
        inside = [g for g in gaps if g[0] >= s - 0.05 and g[1] <= e + 0.05]
        # (b) 言葉の始まりが、途切れの途中にある
        #     （2026-11-14: 「All」が 55.16 秒、途切れが 55.10〜55.55 秒で、(a) だけでは外れてフライングしていた）
        over = [g for g in gaps if g[0] < s < g[1] and g[1] < e]
        cand = [g[1] for g in inside + over]
        if cand:
            s = max(s, max(cand))
        out.append([ch, s, e])
        moved.append(s > s0 + 0.01)
    # ずらした結果、次の言葉との差が 0.15 秒未満になったら、2つの言葉の時間を半分ずつに分け直す
    # （2026-11-14: 「一」を 33.65 秒にずらしたら、次の「枚」33.70 秒と 0.05 秒差になり、同時に光っていた）
    for i in range(len(out) - 1):
        if moved[i] and out[i + 1][1] - out[i][1] < 0.15:
            out[i + 1][1] = out[i][1] + max(0.15, (out[i + 1][2] - out[i][1]) / 2)
    # 前の言葉より前に始まる言葉がないようにする
    for i in range(1, len(out)):
        if out[i][1] < out[i - 1][1]:
            out[i][1] = out[i - 1][1]
    return [tuple(x) for x in out]


# ---------------- 4. 発音で合わせる（音の単位の強制アライメント） ----------------
# 2026-11-14: stable-ts（文字起こしの AI を使う当てはめ）は、実行のたびに結果が変わり、ある回では
# 「my life 手放さねえ」の 8 語を 0.14 秒に詰め込んだ。あとから決まりで補っても直らないので、
# 歌詞をローマ字の音の並びにし、声の波形の 0.02 秒ごとに「どの音が出ているか」を見る AI（MMS の強制アライメント用モデル）で、
# 最初から最後まで順番どおりに当てはめる。全部の音に必ず時間が付き、順番も崩れない
CTC_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
SILENT_PENALTY = 30.0  # 歌っていない所で、歌詞の音（と歌詞にない声）を当てはめるときの減点
HOLD_PENALTY = 0.3     # 1 つの行の中で、次の音が出るまで待つときの減点（0.02 秒ごと）。行と行の間で待つのは減点なし
FILLER_PENALTY = 1.0   # 行の間で、歌詞にない声を飛ばすときの減点（小さいほど飛ばしやすい）
_ctc = None


_tagger = None
WILD = "*"   # 読めない言葉の読み。発音合わせでは「何の音でもよい枠」として扱う
READINGS = {}   # 辞書で読めない言葉の読み（かな）。Mac 側で Claude に聞いて、ジョブで渡す（{言葉: 読み}）
READ_CHOICE = {}   # 歌声で選び直した読み {(行の文字, 言葉の番号): ローマ字}（choose_readings_by_audio）
WILD_PENALTY = 0.3   # 枠の点数: 声のある所で一番それらしい音の点数から、これだけ引く


def _readings(line):
    """行を言葉に区切り、[(言葉, 読みのローマ字)] を返す（自作の辞書 yomi.py。読みは、よく使われる読み）。
    読みが複数ある言葉は、このあと歌声と一番合う読みを選ぶ（choose_readings_by_audio。選んだ読みは READ_CHOICE）。
    辞書にない漢字は、読みを WILD（何の音でもよい枠）にする。READINGS（Claude に聞いた読み）があれば、それを使う"""
    import yomi
    out = []
    for part in re.findall(r"[A-Za-z][A-Za-z'’\-]*|\s+|[^A-Za-z\s]+", line):
        if not part.strip():
            continue
        if re.match(r"[A-Za-z]", part):
            # 2026-11-17: 英語は、日本の歌での発音の読み（Claude に聞いた READINGS）があれば、それで探す。つづりも候補に残し、歌声で選ぶ
            # （このカラオケ用 AI は日本語のローマ字で学習しているので、つづりのままの「All」「This」を見失い、行が数秒ずれた）
            kana = READINGS.get(part) or READINGS.get(part.lower())
            out.append((part, yomi.to_rom(kana) if kana else part.lower()))
            continue
        segs = yomi.segment(part)
        for k, (w, cands) in enumerate(segs):
            if w in READINGS:
                rom = yomi.to_rom(READINGS[w])
            elif not cands:
                rom = WILD if yomi.KANJI.search(w) else ""
            elif w in ("は", "へ") and k > 0 and (yomi.KANJI.search(segs[k - 1][0]) or re.match(r"[ァ-ヺ]", segs[k - 1][0])
                                                or k + 1 == len(segs) or not re.match(r"[ぁ-ゖ]", segs[k + 1][0])):
                # 言葉（漢字・カタカナ）のあとや、区切りの前の「は・へ」は助詞なので、発音どおり（ワ・エ）。
                # 決めきれないこともあるので、どちらも候補にして歌声で選ぶ（reading_alternatives）
                rom = "wa" if w == "は" else "e"
            elif re.fullmatch(r"[っッ]", w):
                rom = ""   # 小さい「っ」は、次の字の子音として歌われるので、音としては探さない
            else:
                rom = yomi.to_rom(cands[0].rstrip("っ")) if yomi.KANJI.search(w) else yomi.to_rom(cands[0])
            out.append((w, rom))
    for k in range(len(out)):   # 歌声で選び直した読み（choose_readings_by_audio）
        if (line, k) in READ_CHOICE:
            out[k] = (out[k][0], READ_CHOICE[(line, k)])
    return out


def kana_to_rom(kana):
    """かなの読みをローマ字に（言葉の最後の小さい「っ」は音なし）"""
    import yomi
    return yomi.to_rom(re.sub(r"[’']", "", kana).rstrip("ッっ"))


def reading_alternatives(line):
    """行の、辞書だけでは読みを決められない言葉（先頭の読みと点数が並んだ読みがあるもの。「風」の「かぜ・ふう」）ごとの、
    ほかの読みの候補。{言葉の番号: [ローマ字...]}。言葉の番号は _readings の並びと同じ"""
    import yomi
    alts, idx = {}, 0
    for part in re.findall(r"[A-Za-z][A-Za-z'’\-]*|\s+|[^A-Za-z\s]+", line):
        if not part.strip():
            continue
        if re.match(r"[A-Za-z]", part):
            if READINGS.get(part) or READINGS.get(part.lower()):
                alts[idx] = [part.lower()]
            idx += 1
            continue
        for w, cands in yomi.segment(part):
            ties = yomi.TIES.get(w, [])
            if yomi.KANJI.search(w) and ties and w not in READINGS:
                alts[idx] = [yomi.to_rom(c.rstrip("っ")) for c in ties]
            idx += 1
    return alts


def unread_words(lyrics):
    """歌詞の中の、辞書（Sudachi）で読めない言葉の一覧（見出しの行は除く）。Mac 側で Claude に読みを聞くのに使う"""
    out = []
    for line in lyrics.splitlines():
        if not line.strip() or TAG.match(line):
            continue
        saved = dict(READINGS)
        READINGS.clear()
        try:
            for w, r in _readings(line):
                if (r == WILD or re.match(r"[A-Za-z]", w)) and w not in out:   # 英語の言葉も、日本の歌での発音を Claude に聞く
                    out.append(w)
        finally:
            READINGS.update(saved)
    return out


def romanize_line(units):
    """表示の単位ごとに、ローマ字（a〜z と '）の並びを返す。日本語は行全体で読みを決めてから、文字に割り振る"""
    texts = [u["text"] for u in units]
    line = "".join(texts)
    owner = []   # 行の文字 → 単位の番号
    for i, t in enumerate(texts):
        owner += [i] * len(t)
    out = [""] * len(units)
    pos = 0
    for orig, rom in _readings(line):
        start = line.find(orig, pos)
        if start < 0:
            start = pos
        pos = start + len(orig)
        if rom == WILD:   # 読めない言葉: 最初の文字に枠の印を付け、ほかの文字は空
            if start < len(owner):
                out[owner[start]] += WILD
            continue
        rom = re.sub(r"[^a-z']", "", rom)
        for k, part in enumerate(split_reading(orig, rom)):
            i = start + k
            if i < len(owner):
                out[owner[i]] += part
    return out


def kana_rom(ch):
    """かな1文字のローマ字（決まらないものは None）"""
    import yomi
    if not re.match(r"[\u3041-\u3096\u30a1-\u30fa]", ch) or ch in "っッゃゅょャュョぁぃぅぇぉァィゥェォ":
        return None
    return yomi.to_rom(ch) or None


def char_reading(ch):
    """漢字1字の読み（その字だけで読んだときの、よく使われる読み）"""
    import yomi
    return yomi.to_rom(yomi.char_reading(ch))


def split_reading(orig, rom):
    """言葉（orig）の読み（rom）を、1文字ずつに分ける。
    - 英語: 文字ごとに、その文字自身（単語ごとにまとまるように）
    - かな: 自分の読み。漢字などが続く所は、残りの読みを、漢字1字ずつの読みの長さで分ける
    （例: 積み上げ / tsumiage → tsu, mi, a, ge。交差点 / kousaten → kou, sa, ten）"""
    if re.search(r"[A-Za-z]", orig):
        return [rom] + [""] * (len(orig) - 1)
    if orig and orig[-1] in "っッ" and len(orig) > 1:   # 言葉の最後の小さい「っ」は音を持たない（_readings を参照）
        return split_reading(orig[:-1], rom) + [""]
    if len(orig) > 1 and re.fullmatch(r"[\u3041-\u3096\u30a1-\u30faー]+", orig):   # 1 文字（助詞の「は」など）は辞書の発音のまま
        return split_kana(orig)
    runs, cur = [], ""
    for ch in orig:   # かな1文字ずつと、それ以外（漢字など）の続き に分ける
        if kana_rom(ch) or ch in "っッ":
            if cur:
                runs.append(cur); cur = ""
            runs.append(ch)
        else:
            cur += ch
    if cur:
        runs.append(cur)
    # 小さい「っ」は次の子音を重ねた 1 文字、漢字の続きは 1 文字以上（2026-11-15: 「言い訳」の「言」の読みが空になっていた）
    m = _best_split(runs, rom)
    if not m:
        n = len(orig)
        parts = [""] * n
        for k, ch in enumerate(rom):
            parts[min(n - 1, k * n // max(1, len(rom)))] += ch
        return parts
    parts = []
    for r, got in zip(runs, m):
        if r in ("っ", "ッ"):   # 小さい「っ」は音として探さない（重ねた子音は、次の字の子音と同じ音なので）
            parts.append("")
            continue
        if len(r) == 1:
            parts.append(got)
            continue
        own = [max(1, len(char_reading(c))) for c in r]   # 漢字1字ずつの読みの長さ
        joined = "".join(char_reading(c) for c in r)
        if joined == got:
            parts += [char_reading(c) for c in r]
            continue
        total, acc, sub = sum(own), 0, []
        for k, w in enumerate(own):
            a0, acc = round(len(got) * acc / total), acc + w
            sub.append(got[a0:round(len(got) * acc / total)])
        parts += sub
    return parts


def _first_split(runs, rom):
    """前の版（ctc25）の割り当て: 最初に見つかったもの（漢字はできるだけ短く）。どの曲の時間を合わせ直す必要があるかを調べるのにだけ使う"""
    pattern = "".join("([bcdfghjkmnpqrstvwxyz])" if r in ("っ", "ッ") else
                      f"({re.escape(kana_rom(r))})" if len(r) == 1 and kana_rom(r) else "(.+?)" for r in runs)
    m = re.fullmatch(pattern, rom)
    return list(m.groups()) if m else None


def _runs(orig):
    runs, cur = [], ""
    for ch in orig:
        if kana_rom(ch) or ch in "っッ":
            if cur:
                runs.append(cur); cur = ""
            runs.append(ch)
        else:
            cur += ch
    if cur:
        runs.append(cur)
    return runs


def needs_realign(lyrics):
    """ctc25 で合わせた時間を、今の分け方（ctc26）で合わせ直す必要があるか。歌詞の中に、前と今で読みの分け方が変わる言葉があれば True
    （2026-12-02: 変わるのは「拳を握る」のように、かなを挟む言葉の一部だけ。全部の曲を Modal で合わせ直さないため）"""
    import yomi
    for line in lyrics.splitlines():
        if line.strip().startswith("["):
            continue
        for orig, ys in yomi.segment(line):
            if not ys or not re.search(r"[\u3400-\u9fff]", orig) or re.search(r"[A-Za-z]", orig):
                continue
            rom = re.sub(r"[^a-z']", "", yomi.to_rom(ys[0]))
            runs = _runs(orig)
            if _first_split(runs, rom) != _best_split(runs, rom):
                return True
    return False


def _best_split(runs, rom):
    """runs（かな 1 文字・小さい「っ」・漢字の続き）に、読み rom を割り当てる。合う割り当てが何通りかあるときは、
    漢字の続きの読みの長さが、その漢字 1 字ずつの読みの長さに一番近いものを選ぶ。合わなければ None
    （2026-12-02: 「拳を握る / kobushioniginru」で、「を」の o を「こぶし」の o に当てて「拳=k・を=o・握=bushionigi」と分け、
      「拳」を歌っている時点で「握」まで光っていた。前は最初に見つかった割り当て（漢字はできるだけ短く）を使っていた）"""
    best = [None, None]

    def go(k, pos, got, cost):
        if best[0] is not None and cost >= best[0]:
            return
        if k == len(runs):
            if pos == len(rom):
                best[0], best[1] = cost, list(got)
            return
        r = runs[k]
        if r in ("っ", "ッ"):
            if pos < len(rom) and rom[pos] in "bcdfghjkmnpqrstvwxyz":
                go(k + 1, pos + 1, got + [rom[pos]], cost)
            return
        if len(r) == 1 and kana_rom(r):
            kr = kana_rom(r)
            if rom.startswith(kr, pos):
                go(k + 1, pos + len(kr), got + [kr], cost)
            return
        want = len("".join(char_reading(c) for c in r)) or len(r)
        for end in range(pos + 1, len(rom) + 1):
            go(k + 1, end, got + [rom[pos:end]], cost + abs((end - pos) - want))

    go(0, 0, [], 0)
    return best[1]


SMALL_KANA = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ"


def split_kana(word):
    """かなだけの言葉を、1 文字ずつの読みに分ける。「ちゃ」のような小さい字は前の字と一緒に読み、前の字に付ける。
    小さい「っ」は音として探さない（空）。「ー」は前の母音（ctc_align で、前の音を伸ばしているだけの文字として扱う）
    （2026-11-15: 「チャンス」を「ン=ns、ス=u」と分け、「チップ」の「ッ」に「p」を付けて同じ音を 2 回探していた）"""
    parts = [""] * len(word)
    i = 0
    while i < len(word):
        c = word[i]
        j = i + 1
        while j < len(word) and word[j] in SMALL_KANA:
            j += 1
        if c in "っッ":
            parts[i] = ""
        elif c == "ー":
            prev = next((p for p in reversed(parts[:i]) if p), "")
            parts[i] = prev[-1] if prev and prev[-1] in "aiueo" else ""
        else:
            import yomi
            parts[i] = yomi.mora_rom(word[i:j])
        i = j
    return parts


KARAOKE_MODEL = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
# 2026-11-17: 発音の AI を、日本語のカラオケで微調整した MMS（Yohane の AI）に替えた。10 曲で、無音の上・引き伸ばし・押し込めの
# 大きなずれが 6 行 → 0 行。音の番号の並びが今までの AI と違うので、今までの並び（CTC_MODEL の語彙）に並べ替えて返す
# （空白 = [PAD] と単語の区切り「|」をまとめたもの）。ほかの処理は今までの語彙のまま動く


def _karaoke_remap(lp, new_vocab, old_vocab):
    out = np.full((lp.shape[0], max(old_vocab.values()) + 1), -1e4, np.float32)
    out[:, old_vocab["<blank>"]] = np.logaddexp(lp[:, new_vocab["[PAD]"]], lp[:, new_vocab["|"]])
    for ch, i in old_vocab.items():
        if len(ch) == 1 and ch in new_vocab:
            out[:, i] = lp[:, new_vocab[ch]]
    return out


def _ctc_emissions_chunked(v16k, chunk_sec):
    """0.02 秒ごとの、音の確からしさ（対数）[フレーム数, 音の種類]。chunk_sec 秒ずつ、前後 2 秒を重ねて計算する"""
    global _ctc
    import torch
    from transformers import Wav2Vec2ForCTC, AutoTokenizer
    if _ctc is None:
        new_tok = AutoTokenizer.from_pretrained(KARAOKE_MODEL)
        # GPU があれば GPU（半精度）、なければ CPU（単精度）で動かす（アプリが動いているパソコンでも時間合わせできるように）
        _m = Wav2Vec2ForCTC.from_pretrained(KARAOKE_MODEL).eval()
        _m = _m.to("cuda").half() if torch.cuda.is_available() else _m
        _ctc = (_m, AutoTokenizer.from_pretrained(CTC_MODEL),
                new_tok.get_vocab())
    model, tok, new_vocab = _ctc
    old_vocab = tok.get_vocab()
    x = (v16k - v16k.mean()) / (v16k.std() + 1e-7)
    sr, chunk, ctx = 16000, chunk_sec * 16000, 2 * 16000
    outs = []
    with torch.no_grad():
        for s in range(0, len(x), chunk):
            a, b = max(0, s - ctx), min(len(x), s + chunk + ctx)
            xin = torch.from_numpy(x[a:b])
            xin = xin.to("cuda").half() if torch.cuda.is_available() else xin.float()
            logits = model(xin[None]).logits[0].float()
            lp = _karaoke_remap(torch.log_softmax(logits, -1).cpu().numpy(), new_vocab, old_vocab)
            f_per_s = lp.shape[0] / ((b - a) / sr)
            i0 = int(round((s - a) / sr * f_per_s))
            i1 = i0 + int(round((min(len(x), s + chunk) - s) / sr * f_per_s))
            outs.append(lp[i0:i1])
    return np.concatenate(outs), tok


CHUNK_LONG, CHUNK_SHORT = 30, 15   # 発音の AI に一度に入れる長さ（秒）
DEAD_GAP = 1.5   # 短く区切った方が、1 秒の平均でこれだけ確からしければ、その所は短く区切った結果を使う


def ctc_emissions(v16k):
    """発音の確からしさ。30 秒ずつ区切って計算し、そのせいで「声なし」に落ちた所だけ、15 秒ずつ区切った結果に差し替える。
    2026-11-17: 30 秒ずつ入れると、サビの前半 17 秒が丸ごと「声なし」と判定され（17 秒ずつなら正しく出る）、
    そこで歌っている 2 行が次の行の直前 1 秒に押し込められて、歌っている間は光らなかった。
    15 秒だけにすると別の曲で行が押し込められ、2 つの平均では間奏中から光る字が出たので、落ちた所だけ差し替える（3 曲で確かめた）"""
    e_long, tok = _ctc_emissions_chunked(v16k, CHUNK_LONG)
    e_short, _ = _ctc_emissions_chunked(v16k, CHUNK_SHORT)
    n = min(len(e_long), len(e_short))
    e_long, e_short = e_long[:n], e_short[:n]

    def conf(em, w=50):   # 1 秒（50 フレーム）ごとの、空白以外で一番それらしい音の確からしさの平均
        return np.convolve(em[:, 1:].max(1), np.ones(w) / w, mode="same")
    use_short = conf(e_short) - conf(e_long) > DEAD_GAP
    return np.where(use_short[:, None], e_short, e_long), tok


def ctc_force_align(em, tokens, blank=0, breaks=(), filler_penalty=2.0, score=None, hold=0.0):
    """CTC の強制アライメント（ビタビ）。各音（tokens の各要素）が最初に出たフレームの番号を返す。
    tokens の -1 は、読めない言葉の枠（声のある所なら、どんな音でも当てはめてよい）。
    breaks: 行の切れ目（その番号の音の前）。切れ目では、歌詞にない声や間奏を、どの音にも当てはめずに飛ばせる
    （2026-11-14: YuE2 が歌詞にない部分を歌っていて、そこに次の行の言葉を置いてしまっていた）"""
    T = em.shape[0]
    brk = set(breaks)
    # 状態の並び: [空白, 音0, 空白, 音1, ...]。行の切れ目の空白は「飛ばす」状態として、どんな音でも吸い込める
    S = 2 * len(tokens) + 1
    lab = np.full(S, blank)
    lab[1::2] = tokens
    lab_tok = np.asarray(tokens)
    wild = lab < 0          # 読めない言葉の枠（音の番号 -1）: どんな音でも当てはめてよい
    # 枠が続くとき（1 つの読めない言葉を、長さの下限の数だけ並べている）は、その間の空白も枠にする
    wild[2:-1:2] |= wild[1:-2:2] & wild[3::2]
    lab = np.where(wild, blank, lab)
    filler = np.zeros(S, dtype=bool)
    for k in brk:
        if 0 < k < len(tokens):
            filler[2 * k] = True
    # 曲の最初（1 行目の前）と最後（最終行のあと）でも、前奏・後奏の声やノイズを飛ばせるようにする
    # （2026-11-14: 曲6 で、1 行目の言葉を前奏の 3.6〜28.5 秒に引き伸ばして置いていた）
    filler[0] = filler[S - 1] = True
    # 1 つの行は続けて歌うので、行の中で音と音の間が空くほど減点する（hold。0 なら減点なし）。行の切れ目（filler）では減点しない
    # （2027-01-01: Deep Night Dive で、1 行目の頭の 1 音だけを前奏の雑音（1.24 秒。続きは 16.1 秒）に置いて、歌う前から「Midnight」が光り、
    #   2 番の「Flashback 記憶の」を、歌詞にないサビの繰り返し（51〜70 秒）に散らして置いていた）
    wait = np.zeros(S)
    wait[2:-1:2] = hold
    wait[filler | wild] = 0.0
    best_any = em.max(axis=1) - filler_penalty   # 飛ばすときの点数（一番それらしい音の点数から少し引く）
    # 読めない言葉の枠は、声のある所だけに当てはめる（空白（声なし）以外で一番それらしい音の点数から少し引く）。
    # 無音の減点（silent）は空白以外の音に付いているので、歌っていない所は吸い込まない
    # （2026-11-15: 空白も含めると、行の最後の読めない言葉が後ろの無音まで吸い込み、前の言葉を 4 秒後ろにずらした）
    nb = np.ones(em.shape[1], dtype=bool)
    nb[blank] = False
    # 引く量は少しだけ（WILD_PENALTY）。大きく引くと、枠を短く目立たない所（次の行の直前）に押し込むのが得になり、
    # 前の言葉ごと 4 秒ずれた（2026-11-15）
    best_voice = em[:, nb].max(axis=1) - WILD_PENALTY
    # 読めない言葉の枠は、字数から見たふつうの長さ（1 音 0.15〜0.3 秒）の「1 フレームずつ進む部品」の並び（ctc_align を参照）。
    # 部品は、声のある所では「声なし」の空白より少しだけ得な点数にして、その長さの分は声を使うようにする。
    # 最後の部品だけは、伸ばす声があれば止まって伸びられる（点数はふつうの枠と同じ）
    # （2026-11-15: 長さを自由にすると、短く次の行の直前に押し込まれる（「向こうへ」）か、
    #   伸ばしすぎて後ろの「へ」を押し出す（「彼方へ」）かのどちらかになった）
    last = np.zeros(S, dtype=bool)
    for k in np.flatnonzero(lab_tok < 0):
        if k + 1 == len(tokens) or lab_tok[k + 1] >= 0:
            last[2 * k + 1] = True
    chain = wild & ~last
    # 行の最後の読めない言葉は、前の言葉のあと声が続く間ずっと歌われているので、最後の部品も得な点数にして、
    # 声が続く間（次の行まで）伸びるようにする
    # （2026-11-15: 行の最後の「鮮明」が、アドリブの声の間を流れて 3 秒後ろに置かれていた。行の途中の枠でこれをすると、
    #   後ろの言葉（「彼方へ」の「へ」）を押し出したので、行の最後だけ）
    tail_last = np.zeros(S, dtype=bool)
    for k in np.flatnonzero(lab_tok < 0):
        if k + 1 == len(tokens) or (k + 1) in brk:
            tail_last[2 * k + 1] = True
    voiced = em[:, nb].max(axis=1) > -SILENT_PENALTY / 2   # 無音の減点を受けていないフレーム
    best_chain = np.where(voiced, em.max(axis=1) + 0.05, best_voice)
    NEG = -1e30
    dp = np.full(S, NEG)
    dp[0] = em[0, blank]
    if S > 1:
        dp[1] = best_voice[0] if wild[1] else em[0, lab[1]]
    back = np.zeros((T, S), dtype=np.int8)
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[3::2] = (lab[3::2] != lab[1:-2:2]) | wild[3::2] | wild[1:-2:2]
    for t in range(1, T):
        stay = np.where(chain, NEG, dp)   # 部品は 1 フレームずつ進む
        prev1 = np.concatenate(([NEG], dp[:-1]))
        prev2 = np.where(skip_ok, np.concatenate(([NEG, NEG], dp[:-2])), NEG)
        best = np.maximum(np.maximum(stay, prev1), prev2)
        back[t] = np.where(best == stay, 0, np.where(best == prev1, 1, 2))
        emit = em[t, lab] - wait
        emit = np.where(filler, np.maximum(emit, best_any[t]), emit)
        emit = np.where(wild, best_voice[t], emit)
        emit = np.where(chain | tail_last, best_chain[t], emit)
        dp = best + emit
    s = S - 1 if S < 2 or dp[S - 1] >= dp[S - 2] else S - 2
    if score is not None:   # 一番よい当てはめ方の点数（読みの候補を比べるのに使う）
        score.append(float(dp[s]))
    first = [None] * len(tokens)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            first[s // 2] = t
        s -= int(back[t, s])
        if s < 0:
            break
    return first


def ctc_align(v16k, items, em=None, vocab=None, silent=None):
    """items の各単位に、発音で合わせた時間（u["t"]）を入れる。時間が付いた単位の割合を返す。
    silent: 本当に歌っていない区間 [(始まり, 終わり)]。その間には、歌詞の音を当てはめない
    （2026-11-14: 曲6 で、1 行目を前奏の 2.4〜29 秒に散らして置いていた）"""
    if em is None:
        em, tok = ctc_emissions(v16k)
        vocab = tok.get_vocab()
    blank = vocab.get("<blank>", 0)
    tokens, owner, breaks, held = [], [], [], []
    for li, (tag, units) in enumerate(items):
        roms = romanize_line(units)
        breaks.append(len(tokens))   # 行の始まり
        prev_rom = ""
        for ui, r in enumerate(roms):
            # 前の音の母音を伸ばしているだけの文字（「ねえ」の「え」、「ー」）は、独立した音として探さない
            # （前の音と区別できず、間奏のあとまで探しに行っていた）
            if r and prev_rom and r in "aiueo" and len(r) == 1 and prev_rom[-1] == r:
                held.append((li, ui))
                continue
            if r == WILD:
                # 読めない言葉のふつうの長さ: 漢字 1 字はおよそ 2 音、かなは 1 音。部品 N 個で 1 音 0.15〜0.3 秒
                # （部品の間の空白も枠なので、N〜2N-1 フレーム。1 フレーム 0.02 秒）
                k = ui + 1
                while k < len(units) and units[k]["text"].strip() and not roms[k]:
                    k += 1
                mora = sum(1 if re.match(r"[\u3040-\u30ff]", c) else 2 for c in "".join(u["text"] for u in units[ui:k]))
                for _ in range(max(2, round(7.5 * mora))):
                    tokens.append(-1)
                    owner.append((li, ui))
                prev_rom = ""
                continue
            for ch in r:
                if ch in vocab:
                    tokens.append(vocab[ch])
                    owner.append((li, ui))
            if r:
                prev_rom = r
    sec_per_frame = (len(v16k) / 16000) / em.shape[0]
    if silent:
        em = em.copy()
        keep = np.zeros(em.shape[1], dtype=bool)
        keep[blank] = True
        for a, b in silent:
            i, j = int(a / sec_per_frame) + 2, int(b / sec_per_frame) - 2   # 端の 0.04 秒は残す
            if j > i:
                em[i:j, ~keep] -= SILENT_PENALTY
    first = ctc_force_align(em, tokens, blank, breaks, FILLER_PENALTY, hold=HOLD_PENALTY)
    done = set()
    for (li, ui), f in zip(owner, first):
        if (li, ui) in done or f is None:
            continue
        items[li][1][ui]["t"] = round(f * sec_per_frame, 2)
        done.add((li, ui))
    # 読めない言葉の、2 文字目からの文字（読みが空）は、枠の始まりから、次に時間が付いた文字までの間に均等に並べる
    for li, (tag, units) in enumerate(items):
        roms = romanize_line(units)
        for ui, r in enumerate(roms):
            if r != WILD or units[ui]["t"] is None:
                continue
            k = ui + 1
            while k < len(units) and units[k]["text"].strip() and not roms[k]:
                k += 1
            nxt = next((u["t"] for u in units[k:] if u["t"] is not None and u["text"].strip()), None)
            t0 = units[ui]["t"]
            if nxt is None or nxt <= t0:
                # 行の最後の読めない言葉は、1 文字 0.35 秒ずつ（次の行の頭は越えない）
                # （2026-11-15: 0.2 秒ずつだと、伸ばして歌う「叩き起こせ」が最大 0.8 秒早く光った）
                later = next((u["t"] for _, us in items[li + 1:] for u in us if u["t"] is not None and u["text"].strip()), None)
                nxt = t0 + 0.35 * (k - ui)
                if later is not None and later - 0.1 > t0:
                    nxt = min(nxt, later - 0.1)
            t1 = nxt
            for m in range(ui + 1, k):
                units[m]["t"] = round(t0 + (t1 - t0) * (m - ui) / (k - ui), 2)
                done.add((li, m))
    for li, ui in held:   # 伸ばす母音は、前の文字の 0.15 秒あと
        units = items[li][1]
        prev = next((u for u in reversed(units[:ui]) if u["t"] is not None and u["text"].strip()), None)
        if prev is not None:
            units[ui]["t"] = round(prev["t"] + 0.15, 2)
            done.add((li, ui))
    # 割合は、音を探す文字だけで数える。「っ」「ゃ」や「！」『』などはもともと時間が付かないので、数に入れない
    # （2026-12-25: 「ライメイ!ブルートレイン」は「っ」「ー」「！」が多く、全部の音に時間が付いているのに 88% と数えられ、合わせられない扱いになっていた）
    want = {(li, ui) for li, (_, units) in enumerate(items) for ui, r in enumerate(romanize_line(units)) if r and units[ui]["text"].strip()} | done
    return len([1 for (li, ui) in done if items[li][1][ui]["text"].strip()]) / max(1, len(want))


UNSURE_EVIDENCE = -3.0   # 行の言葉の「確からしさ」（対数）の中央値がこれより低い行は、発音合わせの手がかりが弱い
# 2026-11-17: AI がはっきり聞き取れた言葉（その言葉の最初の音の確からしさがこれ以上）は、ほかの回のサビに合わせて動かさない。
# 1 回目のサビだけ違うタイミングで歌った曲で、正しく置いた「Rise」「取れ」を、ほかの回に合わせて息継ぎの前へ動かしていた。
# 10 曲で、-2.0 で大きなずれ 0 行・一撃の 3 回のサビとも正しい（-0.5 / -1.0 だと 2・3 回目がずれた）
SURE_UNIT = -2.0


def line_tokens(roms, vocab):
    """行の読み（ローマ字の並び）を、発音合わせの音の番号の並びにする（ctc_align と同じ決まり。読めない言葉は省く）"""
    toks, prev = [], ""
    for r in roms:
        if not r or r == WILD:
            continue
        if prev and r in "aiueo" and len(r) == 1 and prev[-1] == r:   # 前の音を伸ばしているだけの文字
            continue
        toks += [vocab[c] for c in r if c in vocab]
        prev = r
    return toks


def choose_readings_by_audio(items, em, vocab, sec_per_frame, silent=None, margin=1.0):
    """読みが道具によって分かれる言葉は、どの読みが実際の歌声と一番よく合うかで選ぶ（Claude を使わず、時間もほぼかからない）。
    その行の歌声（前後に少し余裕を持たせた区間）に、候補の読みを 1 語ずつ入れ替えて当てはめ、点数が margin 以上よい読みを選ぶ。
    2026-11-15: どの辞書にも誤りがあった（Sudachi・MeCab は「嘲笑う」を「あざけわらう」、3 つとも「ロープ際」を「さい」）。
    items には、いったん発音で合わせた時間が入っていること。選んだ読みは READ_CHOICE に入れる。選び直した言葉の数を返す"""
    blank = vocab.get("<blank>", 0)
    E = em.copy()
    if silent:
        keep = np.zeros(E.shape[1], dtype=bool); keep[blank] = True
        for a, b in silent:
            i, j = int(a / sec_per_frame) + 2, int(b / sec_per_frame) - 2
            if j > i:
                E[i:j, ~keep] -= SILENT_PENALTY
    heads = [next((u["t"] for u in units if u["text"].strip() and u["t"] is not None), None) for _, units in items]
    changed = 0
    done_lines = set()   # 同じ歌詞の行（サビなど）は 1 回だけ調べる（2 回目で、1 回目に選んだ読みを消していた）
    for li, (tag, units) in enumerate(items):
        line = "".join(u["text"] for u in units)
        if line in done_lines:
            continue
        done_lines.add(line)
        alts = reading_alternatives(line)
        base = _readings(line)
        alts = {k: [r for r in v if r != base[k][1]] for k, v in alts.items() if k < len(base)}
        alts = {k: v for k, v in alts.items() if v}
        if not alts or heads[li] is None:
            continue
        ts = [u["t"] for u in units if u["text"].strip() and u["t"] is not None]
        nxt = next((h for h in heads[li + 1:] if h is not None), None)
        a = max(0, int((min(ts) - 1.0) / sec_per_frame))
        b = min(E.shape[0], int(((nxt + 0.5) if nxt is not None else max(ts) + 3.0) / sec_per_frame))
        if b - a < 10:
            continue

        def score():
            toks = line_tokens(romanize_line(units), vocab)
            out = []
            ctc_force_align(E[a:b], toks, blank, (), FILLER_PENALTY, score=out)
            return out[0] if out else -1e30
        for k, cands in alts.items():
            best_r, best_s = None, score()
            for r in cands:
                READ_CHOICE[(line, k)] = r
                sc = score()
                if sc > best_s + margin:
                    best_r, best_s = r, sc
                READ_CHOICE.pop((line, k), None)
            if best_r is not None:
                READ_CHOICE[(line, k)] = best_r
                changed += 1
    return changed


def ctc_evidence(items, em, vocab, sec_per_frame):
    """行ごとの手がかりの強さ（各言葉の最初の音が、置いた時間（±0.1 秒）でどれだけ聞き取れているか（対数）の中央値）と、
    言葉ごとの手がかりの強さ"""
    out, each = [], {}   # each: (行, 単位) → その言葉の手がかりの強さ
    for li, (tag, units) in enumerate(items):
        roms = romanize_line(units)
        vals = []
        for ui, (u, r) in enumerate(zip(units, roms)):
            if u["t"] is None or not r or r[0] not in vocab:
                continue
            f = int(u["t"] / sec_per_frame)
            each[(li, ui)] = float(em[max(0, f - 5):f + 6, vocab[r[0]]].max())
            vals.append(each[(li, ui)])
        out.append(float(np.median(vals)) if vals else -99.0)
    return out, each


def fix_by_melody(items, sec_of, sure, v16k, evidence=None, min_sim=0.7, search=20.0, moved_min=1.0, better=0.15, fits=None):
    """手がかりの弱い行のうち、同じ歌詞の部分（サビなど）にある行を、メロディで探して置き直す。
    同じ歌詞の部分は同じメロディで歌われるので、確かな回のその行の歌声の音の高さの並び（クロマ）を手本にして、
    前の行のあと search 秒の中で、いちばん似ている所を探し、手本の回の時間配分のまま置く。
    2026-11-15: 発音合わせのモデルがラスサビの声をほとんど聞き取れず、6.5 秒遅く置いていた。
    1 番のサビのメロディで探すと、正しい歌い出し（197.24 秒）が見つかった。計算は約 2 秒（文字起こしの AI は時間がかかるので使わない）
    確かな行（sure）も、手がかりがもっと強いほかの回を手本にして確かめ、メロディで探した位置と moved_min 秒より食い違い、
    メロディの似ている度合いが better 以上はっきり良ければ置き直す（evidence があるとき）
    （2026-11-15: 崩れたラスサビの行の手がかりが境目をわずかに上回って「確か」と見なされ、
      崩れた 2 回に合わせて、正しい 1 番のサビの行を 10 秒動かしていた）
    置き直した行の番号の集合を返す"""
    import librosa
    C = librosa.feature.chroma_stft(y=v16k.astype(np.float32), sr=16000, hop_length=160, n_fft=2048)
    C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-6)   # 0.01 秒ごと
    fps = 100
    body = lambda li: [u for u in items[li][1] if u["text"].strip() and u["t"] is not None]
    pos_of, runs_of = {}, {}
    for li, (sid, key) in enumerate(sec_of):
        runs = runs_of.setdefault(key, [])
        if not runs or runs[-1][0] != sid:
            runs.append((sid, []))
        pos_of[li] = (key, len(runs) - 1, len(runs[-1][1]))
        runs[-1][1].append(li)
    placed = set(sure)
    fixed = set()
    ev = evidence if evidence is not None else [0.0] * len(items)
    for li in range(len(items)):
        if not body(li) or (li in sure and evidence is None):
            continue
        key, ri, pos = pos_of[li]
        refs = [r[1][pos] for k, r in enumerate(runs_of[key]) if k != ri and pos < len(r[1]) and r[1][pos] in sure and body(r[1][pos])
                and (li not in sure or ev[r[1][pos]] > ev[li])]
        if not refs:
            continue
        prev = next((j for j in range(li - 1, -1, -1) if j in placed and body(j)), None)
        lo = body(prev)[0]["t"] + 0.3 if prev is not None else 0.0
        best = None
        for ref in refs:
            rb = body(ref)
            r0, r1 = rb[0]["t"] - 0.1, rb[-1]["t"] + 0.4
            L = int((r1 - r0) * fps)
            T = C[:, int(r0 * fps):int(r0 * fps) + L]
            if L < 50 or T.shape[1] < L:
                continue
            a, b = int(lo * fps), min(C.shape[1] - L, int((lo + search) * fps))
            if b <= a:
                continue
            # 似ている度合い（1 フレームごとの内積の平均）を、ずらし位置ごとに計算する
            W = np.lib.stride_tricks.sliding_window_view(C[:, a:b + L], L, axis=1)   # (12, 位置, L)
            sims = np.einsum("cl,cpl->p", T, W) / L
            k = int(np.argmax(sims))
            if best is None or sims[k] > best[0]:
                best = (float(sims[k]), (a + k) / fps - r0, ref)
        if best is None or best[0] < min_sim:
            continue
        _, shift, ref = best
        if li in sure:   # 確かな行は、今の位置のメロディの似ている度合いと比べ、はっきり違うときだけ置き直す
            rb = body(ref)
            r0 = rb[0]["t"] - 0.1
            L = int((rb[-1]["t"] + 0.4 - r0) * fps)
            own = body(li)[0]["t"] - rb[0]["t"]
            o = int((r0 + own) * fps)
            if o < 0 or o + L > C.shape[1]:
                continue
            own_sim = float((C[:, int(r0 * fps):int(r0 * fps) + L] * C[:, o:o + L]).sum() / L)
            if abs(shift - own) <= moved_min or best[0] - own_sim < better:
                continue
            # 2026-11-17: 動かした先で、その行の言葉の音が今の位置より聞き取れていなければ動かさない
            # （1 回目のサビだけ違うタイミングで歌った曲で、3 回目の「Stand up」をメロディに合わせて 1.3 秒早めていた）
            if fits is not None:
                cand = [(u, s_["t"] + shift) for u, s_ in zip(items[li][1], items[ref][1]) if s_["t"] is not None]
                if fits(li, cand) < fits(li, [(u, u["t"]) for u, _ in cand]):
                    continue
        for u, s_ in zip(items[li][1], items[ref][1]):
            if s_["t"] is not None:
                u["t"] = round(s_["t"] + shift, 2)
        placed.add(li)
        fixed.add(li)
    return fixed


def fix_quiet_heads(items, v16k, skip, drop=12.0, back=8.0, look=3.0):
    """手がかりの弱い行の頭が、主旋律より drop dB 以上小さい声（ハモリや伸ばしの余韻）の所（またはその直前）に置かれていたら、
    そのあと look 秒以内で、主旋律の大きさ（back dB 以内）に戻る所を、行の頭にする。
    行の頭からそこより後ろの言葉（1 秒以上あと）までの言葉は、新しい頭からその言葉までの間に、均等に並べ直す。
    2026-11-15: 「足掻いて」の頭を、前の行の「運命」のハモリ（-35〜-40dB）の 106.78 秒に置いていた。
    主旋律（-20dB）が戻って歌い出すのは 107.9 秒。発音合わせはこの行の声をほとんど聞き取れておらず、文字起こしも回ごとに外れた。
    skip: 直さない行（確かな行、メロディで置き直した行）。直した行の数を返す"""
    hop = 160
    n = len(v16k) // hop
    db = 20 * np.log10(np.sqrt((v16k[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)   # 0.01 秒ごとの声の大きさ
    lead = float(np.percentile(db[db > -45], 75)) if (db > -45).any() else -20.0   # 主旋律の大きさの目安
    fixed = 0
    for li, (tag, units) in enumerate(items):
        if li in skip:
            continue
        body = [u for u in units if u["text"].strip() and u["t"] is not None]
        if len(body) < 2:
            continue
        h = int(body[0]["t"] * 100)
        if h >= n:
            continue
        # 頭の所、または頭の直後（0.3 秒以内）から、小さい声が 0.3 秒以上続くか
        # （2026-11-15: 読みを直したあと、頭を前の行の伸ばしの終わり（まだ大きい声）の 106.6 秒に置き、直後からハモリだけになっていた）
        q = next((k for k in range(h, min(n - 30, h + 31)) if db[k:k + 30].mean() <= lead - drop), None)
        if q is None:
            continue
        h = q
        new = None
        for k in range(h, min(n - 10, h + int(look * 100))):
            if db[k:k + 10].min() >= lead - back:
                new = k / 100
                break
        if new is None or new >= body[-1]["t"]:
            continue
        anchor = next((u for u in body if u["t"] >= new + 1.0), None)
        end = anchor["t"] if anchor is not None else max(new + 0.15 * len(body), body[-1]["t"])
        moved = [u for u in body if anchor is None or u["t"] < anchor["t"]]
        # 元の間隔は崩れている（手がかりがないまま詰めて置かれていた）ので、新しい頭から次の言葉までの間に均等に並べる
        # （2026-11-15: 元の間隔の比のままだと「足掻いて足掻いて掴」の 9 文字が 0.27 秒に詰まり、一瞬で全部光っていた）
        for k, u in enumerate(moved):
            u["t"] = round(new + (end - new) * k / len(moved), 2)
        for k, u in enumerate(units):   # 空白は前の言葉と同じ時間
            if not u["text"].strip() and k > 0:
                u["t"] = units[k - 1]["t"]
        fixed += 1
    return fixed


def word_len(units, u):
    """u から始まる言葉（読みの辞書で 1 語として区切られたもの）の文字数。分からなければ 1"""
    line = "".join(x["text"] for x in units)
    pos = 0
    for x in units:
        if x is u:
            break
        pos += len(x["text"])
    at = 0
    for w, _ in _readings(line):
        k = line.find(w, at)
        if k < 0:
            break
        if k == pos:
            return max(1, len(w))
        at = k + len(w)
    return 1


def fix_by_peaks(items, em, vocab, sec_per_frame, skip=(), weak=-2.0, strong=-2.0, better=2.0, min_move=0.25, moved_ids=None):
    """文字ごとの直し: 置いた時間にその文字の最初の音がほとんど聞こえておらず（weak 未満）、
    前後の文字の間の別の所で、はっきり聞こえる（strong 以上で、better 以上強い）なら、そこへ動かす。
    2026-11-15: 「誓った」の「た」を、聞こえていない 100.89 秒に置いていた（100.49 秒にはっきり聞こえていた）。
    前後の文字の時間は越えない。skip: 動かさない単位（id。読めない言葉の枠）。動かした文字の数を返す"""
    moved = 0
    prev_line_end = None   # 前の行の、手がかりの強い最後の文字の時間（行の頭は、これより後ろでだけ動かす）
    prev_body = []         # 前の行の文字
    def ev_at(u, r):
        if not r or r[0] not in vocab or u["t"] is None:
            return -99.0
        f = int(u["t"] / sec_per_frame)
        return float(em[max(0, f - 3):f + 4, vocab[r[0]]].max())
    for tag, units in items:
        roms = romanize_line(units)
        body = [(u, r) for u, r in zip(units, roms) if u["text"].strip()]
        for k, (u, r) in enumerate(body):
            if not r or r[0] not in vocab or u["t"] is None or id(u) in skip:
                continue
            prev = next((x["t"] for x, _ in reversed(body[:k]) if x["t"] is not None), None)
            nxt = next((x["t"] for x, _ in body[k + 1:] if x["t"] is not None and x["t"] > u["t"]), None)
            head = prev is None
            if nxt is None:   # 行の最後は、次の行との境目なので動かさない
                continue
            if head:
                # 行の頭: 前の行の最後の文字の 0.15 秒あとから。はっきり聞こえる条件は厳しくする
                # （2026-11-15: 「栄冠の Spotlight」の「栄」が、3 回とも約 0.7 秒遅く、「Spotlight」と同時に光っていた）
                if prev_line_end is not None:
                    prev = max(prev_line_end + 0.15, u["t"] - 1.0)
                else:   # 前の行に手がかりの強い文字がないときは、前の行の頭より後ろ（今の位置の 1 秒前まで）
                    ph = next((x["t"] for x, _ in prev_body if x["t"] is not None), None)
                    if ph is None:
                        continue
                    prev = max(ph + 0.3, u["t"] - 1.0)
            c = vocab[r[0]]
            f = int(u["t"] / sec_per_frame)
            at = float(em[max(0, f - 3):f + 4, c].max())
            if at >= weak:
                continue
            a, b = int(prev / sec_per_frame) + 2, int(nxt / sec_per_frame) - 1   # 前後の文字とは重ねない
            if b <= a:
                continue
            j = a + int(em[a:b, c].argmax())
            best = float(em[j, c])
            t = round(j * sec_per_frame, 2)
            if best >= (strong + 0.5 if head else strong) and best - at >= better and abs(t - u["t"]) >= min_move:
                u["t"] = t
                moved += 1
                if moved_ids is not None:
                    moved_ids.add(id(u))
                if head:
                    # 前の行の、新しい頭より後ろにある（手がかりの弱い）文字は、前の行のそれより前の最後の文字と、新しい頭の間に
                    # 均等に並べる（2026-11-15: 狭い範囲に詰めて、「力に変えろ」の 5 文字が同じ時間に重なっていた）
                    late = [x for x, _ in prev_body if x["t"] is not None and x["t"] >= t - 0.05]
                    if late:
                        # 基準は、前の行の、手がかりの強い最後の文字。そのあとの手がかりの弱い文字（新しい頭の直前に詰まっているもの）も
                        # まとめて並べ直す
                        timed = [(x, r_) for x, r_ in prev_body if x["t"] is not None]
                        # 前の行の頭（0 番目）は、行どうしの境目なので必ず残す
                        k0 = max((i for i, (x, r_) in enumerate(timed) if x["t"] < t - 0.05 and ev_at(x, r_) >= weak), default=0)
                        lo_t = timed[k0][0]["t"]
                        respace = [x for x, _ in timed[k0 + 1:]]
                        for m, x in enumerate(respace, 1):
                            x["t"] = round(lo_t + (t - 0.05 - lo_t) * m / (len(respace) + 1), 2)
                    # 同じ言葉の続きの字（「栄冠」の「冠」）も、頭のすぐあとに並べ直す（次の言葉の手前まで、1 字 0.2 秒まで）
                    # （2026-11-15: 「栄」だけ手前へ動き、「冠」が 1 秒遅れたままだった）
                    rest = [x for x, _ in body[1:1 + max(0, word_len(units, u) - 1)]]
                    nxt_word = body[len(rest) + 1][0]["t"] if len(body) > len(rest) + 1 else None
                    if rest:
                        end = min(t + 0.2 * (len(rest) + 1), nxt_word - 0.05) if nxt_word is not None else t + 0.2 * (len(rest) + 1)
                        for m, x in enumerate(rest, 1):
                            if x["t"] is not None and x["t"] > t:
                                x["t"] = round(t + (end - t) * m / (len(rest) + 1), 2)
        # 次の行の頭のための、この行の「手がかりの強い最後の文字」の時間
        # （-1.0 以上だけ。2026-11-15: YuE2 が歌詞どおりに歌わなかった行の最後の文字が、たまたま -1.2 で「強い」と見なされ、
        #   次の行の、はっきり聞こえる頭（「栄」-0.7）を動かせなかった）
        strong_ts = [x["t"] for x, r_ in body if x["t"] is not None and ev_at(x, r_) >= -1.0]
        prev_line_end = max(strong_ts) if strong_ts else None
        prev_body = body
        for k, u in enumerate(units):   # 空白と、音のない文字（小さい「っ」など）は、前の文字と同じ時間
            if k > 0 and (not u["text"].strip() or not roms[k]) and roms[k] != WILD and units[k - 1]["t"] is not None \
                    and (u["t"] is None or u["t"] < units[k - 1]["t"]):
                u["t"] = units[k - 1]["t"]
    return moved


def fill_from_repeats(items, sec_of, good, fair=()):
    """手がかりが弱く、文字起こしでも直せなかった行を、同じ歌詞の部分（サビなど）のほかの回の時間配分で置く。
    同じ回の中の、前後の確かな行（good）の間に、ほかの回での間隔の割合のまま当てはめる。
    2026-11-14: ラスサビの「栄冠の Spotlight」を、文字起こしは「世界のスポットライト」と聞き、照らし合わせられなかった。
    sec_of: 行ごとの (部分の番号, 部分の歌詞全体)。good: 確かな行の番号の集合。
    fair: 確かとまでは言えないが、手がかりがそこそこある行。同じ位置の確かな行がどの回にもないときは、これを手本にする
    （2026-11-14: 1・2 番のサビの同じ行がどちらも確かでなく、ラスサビの行が崩れたまま残り、後ろの行をまとめて押し出していた）
    手本がどの回にもない行は、前後の確かな行の間に、言葉を均等に並べる。置いた行の数を返す"""
    occ = {}   # 部分の歌詞全体 → [その回の行の番号の並び]
    for li, (sid, key) in enumerate(sec_of):
        lst = occ.setdefault(key, [])
        if not lst or lst[-1][0] != sid:
            lst.append((sid, []))
        lst[-1][1].append(li)
    first = lambda li: next((u["t"] for u in items[li][1] if u["text"].strip() and u["t"] is not None), None)
    n = 0
    done = set()
    for key, runs in occ.items():
        if len(runs) < 2:
            continue
        for _, lines in runs:
            for pos, li in enumerate(lines):
                if li in good:
                    continue
                a = next((p for p in range(pos - 1, -1, -1) if lines[p] in good), None)
                b = next((p for p in range(pos + 1, len(lines)) if lines[p] in good), None)
                # 同じ位置の行と、前後の行が、どれも確かな回を手本にする
                ref = None
                for pool in (good, set(good) | set(fair)):
                    ref = next((r for _, r in runs if r is not lines and len(r) == len(lines) and r[pos] in pool
                                and (a is None or r[a] in pool) and (b is None or r[b] in pool)), None)
                    if ref is not None:
                        break
                if ref is None or (a is None and b is None):
                    continue
                if a is not None and b is not None:
                    ra, rb, oa, ob = first(ref[a]), first(ref[b]), first(lines[a]), first(lines[b])
                    if None in (ra, rb, oa, ob) or rb <= ra or ob <= oa:
                        continue
                    f = lambda t: oa + (t - ra) * (ob - oa) / (rb - ra)
                else:
                    p = a if a is not None else b
                    rp, op = first(ref[p]), first(lines[p])
                    if None in (rp, op):
                        continue
                    f = lambda t: op + (t - rp)
                src = [u for u in items[ref[pos]][1]]
                for u, s_ in zip(items[li][1], src):
                    if s_["t"] is not None:
                        u["t"] = round(f(s_["t"]), 2)
                done.add(li)
                n += 1
    # 置けなかった確かでない行が、次の確かな行の頭より後ろにはみ出していれば（崩れている）、前後の確かな行の間に言葉を均等に並べる
    placed = set(good) | done
    body = lambda li: [u for u in items[li][1] if u["text"].strip()]
    li = 0
    while li < len(items):
        if li in placed:
            li += 1
            continue
        j = li
        while j < len(items) and j not in placed:
            j += 1
        prev = next((x for x in range(li - 1, -1, -1) if x in placed and body(x)), None)
        t0 = max(u["t"] for u in body(prev) if u["t"] is not None) + 0.3 if prev is not None else None
        t1 = first(j) if j < len(items) else None
        run = [u for x in range(li, j) for u in body(x)]
        ts = [u["t"] for u in run if u["t"] is not None]
        # はみ出しの判定は、次の確かな行の頭より後ろ（0.3 秒より）だけ。前の行と少し重なるくらいは、発音合わせの時間のほうが合っている
        # （2026-11-14: 曲3の 1 番サビで、前の行と少し重なった正しい行まで並べ直し、2 番と食い違わせた）
        if t0 is not None and t1 is not None and t1 > t0 and run and (not ts or max(ts) > t1 + 0.3):
            for k, u in enumerate(run):
                u["t"] = round(t0 + (t1 - t0) * k / len(run), 2)
            for x in range(li, j):
                for k, u in enumerate(items[x][1]):   # 空白は前の言葉と同じ時間
                    if not u["text"].strip() and k > 0:
                        u["t"] = items[x][1][k - 1]["t"]
            n += j - li
        li = j
    return n


def fix_line_edges(items, gaps):
    """1つの行は続けて歌われるので、行の途中で 0.5 秒以上歌っていない所があれば、行の端の言葉を、その区間の反対側に移す"""
    def overlap(g, x, y):
        return max(0.0, min(y, g[1]) - max(x, g[0]))

    # (2) 1つの行は続けて歌われるので、行の途中で 0.5 秒以上歌っていない所があれば、行の端の言葉の置き場所がおかしい。
    #     （2026-11-14: 行の最後の「え」を間奏の終わりに置き、間奏中に光らなかった。
    #       行の最初の「This is my」を、前の部分のコーラスの声に置き、2 秒早く光っていた）
    #     行の最後の側と最初の側を、それぞれ見る
    for tag, units in items:
        body = [u for u in units if u["text"].strip() and u["t"] is not None]
        n = len(body)
        if n < 3:
            continue
        holes = []   # (k, 区間の始まり, 区間の終わり): body[k] と body[k+1] の間の、歌っていない長い区間
        for k in range(n - 1):
            x, y = body[k]["t"], body[k + 1]["t"]
            gs = [g for g in gaps if overlap(g, x, y) >= 0.5]
            if gs:
                holes.append((k, max(x, gs[0][0]), min(y, gs[-1][1])))
        if not holes:
            continue
        k, g0, g1 = holes[-1]
        after = body[k + 1:]
        if len(after) <= 2:   # 行の最後の 1〜2 語 → 区間の前（歌い終わりの直前）へ
            for m, u in enumerate(after):
                u["t"] = round(max(body[k]["t"] + 0.1 * (m + 1), g0 - 0.15 * (len(after) - m)), 2)
        k, g0, g1 = holes[0]
        before = body[:k + 1]
        if len(before) <= 3 and len(before) <= 0.4 * n:   # 行の最初の 1〜3 語 → 区間の終わり（歌い始め）から、次の言葉の手前まで
            nxt = body[k + 1]["t"]
            for m, u in enumerate(before):
                u["t"] = round(min(g1 + 0.12 * m, nxt - 0.12 * (len(before) - m)), 2)


SOUNDED = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff]")   # 声に出す文字（英数字・かな・漢字）


def fix_by_repeats(sections, limit=0.35, agree=0.15, skip=(), frozen=(), fits=None):
    """同じ歌詞の部分（サビなど）が 3 回以上あるときは、同じリズムで歌われるので、回ごとに比べる。
    1 回だけ、ほかと limit 秒より離れて置かれた言葉は、ほかの回（互いに agree 秒以内で一致）に合わせる
    （2026-11-14: 1 回目のサビだけ「Roll」「all」を約 1 秒遅く置いていた。行の歌い出しは 3 回とも同じ間隔だった）
    sections: [(見出し, [その部分の単位...])]。時間が付いていない言葉と、skip（単位の id）の言葉は比べずに飛ばす。
    frozen（単位の id）の言葉は、比べる相手には使うが、動かさない"""
    groups = {}
    for tag, units in sections:
        body = [u for u in units if u["text"].strip()]
        if body:
            groups.setdefault((tag, "|".join(u["text"] for u in body)), []).append(body)
    fixed = 0
    for occ in groups.values():
        if len(occ) < 3:
            continue
        # 読めない言葉（何の音でもよい枠）の文字は、時間の確かさが低いので、比べる相手にも、直す対象にもしない。
        # 同じ回の、読める言葉どうしは今までどおり比べる
        # （2026-11-15: 回ごと外すと、同じサビの読める「Don't」が、ほかの回とそろえる直しを受けられなくなった）
        # 声に出さない記号（「,」「!」など）は比べない（2026-11-17: 「Stand up,」の「,」をほかの回に合わせて後ろへ動かし、「Rise」を押し出していた）
        T = np.array([[np.nan if u["t"] is None or id(u) in skip or not SOUNDED.search(u["text"]) else u["t"] for u in o] for o in occ], float)
        shift = np.nanmedian(T - T[0], axis=1)      # 各回の、1 回目からのずれ
        if np.isnan(shift).any():
            continue
        dev = T - shift[:, None]
        dev -= np.nanmedian(dev, axis=0)             # 各言葉の、多数の回からの離れ
        for o in range(len(occ)):
            others = np.delete(dev, o, axis=0)
            for k in range(T.shape[1]):
                col = others[:, k]
                if np.isnan(dev[o, k]) or np.isnan(col).any():
                    continue
                # ほかの回どうしは agree 秒以内（ずれが大きいときは、そのずれの 1/4 以内）で一致していること
                if abs(dev[o, k]) > limit and np.abs(col).max() <= max(agree, abs(dev[o, k]) / 4) and id(occ[o][k]) not in frozen:
                    new_t = round(float(T[o, k] - dev[o, k]), 2)
                    # 2026-11-17: 動かした先で、その言葉の音が今の位置より聞き取れていなければ動かさない
                    # （「取れ」の「れ」を、ほかの回に合わせて、音のない 74.59 秒（確からしさ -8.4）へ動かしていた。今の位置は -2.1）
                    if fits is not None and fits(occ[o][k], new_t) < fits(occ[o][k], occ[o][k]["t"]):
                        continue
                    occ[o][k]["t"] = new_t
                    fixed += 1
    # 言葉の間の空白と記号は、直前の言葉と同じ時間にする（古い時間のままだと、あとで順番をそろえるときに言葉が押し戻される）
    for _, units in sections:
        for k, u in enumerate(units):
            if not SOUNDED.search(u["text"]) and k > 0 and units[k - 1]["t"] is not None:
                u["t"] = units[k - 1]["t"]
    return fixed


def fix_silence(items, gaps, min_gap=0.3, edge=0.25, em=None, vocab=None, sec_per_frame=None, keep=-1.0):
    """言葉は、声が出ていない所では光り始めない。歌っていない区間（min_gap 秒以上）の中に置かれた言葉を、区間の外へ出す。
    - 行の最後の言葉で、次の言葉が区間のあと: 声を伸ばし終わってから置かれたものなので、区間の前（歌い終わりの少し前）へ
    - それ以外: 声が出る前に置かれたものなので、区間の終わり（歌い始め）へ。同じ区間の言葉が続けば 0.1 秒ずつずらす
    - 行の半分以上の言葉が無音の中にある行は、その行が歌われていない（または聞き取れない）ので動かさない
    （2026-11-14: 曲1 で、行の最初の言葉が歌い出し前の無音の中に置かれ、早く光っていた）"""
    gs = [g for g in gaps if g[1] - g[0] >= min_gap]

    def inside(t, head=False):
        # 区間の端から edge 秒以内は、子音（s・k・t など音程のない音）の発音や判定の誤差の範囲なので動かさない。
        # ただし行の最初の言葉は、前の行の歌い終わり（区間の始まり）の直後にあっても、歌い始めではないので動かす
        # （2026-11-14: 曲1 の「Higher」が、歌い出しの約 0.6 秒前、前の行の直後に光っていた）
        return next((g for g in gs if (g[0] if head else g[0] + edge) < t < g[1] - edge), None)
    moved = 0
    for tag, units in items:
        body = [u for u in units if u["text"].strip() and u["t"] is not None]
        if not body or sum(1 for u in body if inside(u["t"])) * 2 >= len(body):
            continue
        heard = set()
        if em is not None:
            # その文字の最初の音が、置いた時間にはっきり聞こえている（keep 以上）なら、無音と判定された所でも動かさない
            # （音の高さで判定した無音は、息まじりの小さい声を取りこぼす。2026-11-15: 188.58 秒にはっきり聞こえる
            #   「誰」を、無音の中だとして 188.89 秒へ動かしていた）
            for u, r in zip(units, romanize_line(units)):
                if u["t"] is not None and r and r[0] in vocab:
                    f = int(u["t"] / sec_per_frame)
                    if float(em[max(0, f - 3):f + 4, vocab[r[0]]].max()) >= keep:
                        heard.add(id(u))
        for k, u in enumerate(body):
            g = inside(u["t"], head=(k == 0))
            if g is None or id(u) in heard:
                continue
            if k == 0:
                # 行の頭が無音の中なら、同じ無音の中（終わりの edge 秒より前）にある続きの言葉も、まだ歌っていない所に置かれている。
                # 歌い出し（区間の終わり）から 0.1 秒ずつ並べる
                # （2026-11-15: 「Higher, higher」の 2 つ目の「higher」も無音の始まり近くにあり、頭を歌い出しへ動かせなかった）
                run = [u] + [x for x in body[1:] if x["t"] < g[1] - edge]
                if len(run) < len(body):
                    nxt = body[len(run)]["t"]
                    for m, x in enumerate(run):
                        x["t"] = round(min(g[1] + 0.1 * m, nxt - 0.05 * (len(run) - m)), 2)
                    moved += len(run)
                    continue
            prev_t = body[k - 1]["t"] if k > 0 else None
            if k == len(body) - 1 and k > 0:
                u["t"] = round(max(prev_t + 0.1, g[0] - 0.25), 2)
            else:
                nxt = next((x["t"] for x in body[k + 1:] if not inside(x["t"])), None)
                t = g[1] if prev_t is None or prev_t < g[1] else prev_t + 0.1
                if nxt is not None:
                    t = min(t, nxt - 0.05)
                u["t"] = round(max(t, prev_t + 0.05) if prev_t is not None else t, 2)
            moved += 1
    return moved


def fix_line_tails(items, gaps, min_gap=0.4):
    """行（と、行の中の空白で区切られたまとまり）の最後の言葉は、その前の言葉と続けて歌われる。直前の言葉との間に min_gap 秒以上の無音があれば、
    無音のあとの別の声（次の行の前の掛け声など）に置かれたものなので、無音の前（歌い終わりの少し前）へ戻す
    （2026-11-14: 曲3 の「何もない」の「い」を、歌い終わりの 1.7 秒後の別の声に置いていた）"""
    moved = 0
    for tag, units in items:
        body = [u for u in units if u["text"].strip() and u["t"] is not None]
        if len(body) < 3:
            continue
        a, b = body[-2]["t"], body[-1]["t"]
        g = [x for x in gaps if x[1] - x[0] >= min_gap and a < x[0] and x[1] <= b + 0.05]
        if g:
            body[-1]["t"] = round(max(a + 0.1, g[0][0] - 0.25), 2)
            moved += 1
        # 行の途中の区切り（空白の前）の言葉も同じ。ただし、次の区切りの最初の言葉とほぼ同時（0.3 秒以内）に置かれているときだけ
        # （2026-11-15: 「誰も知らない 闇の向こうへ」の「い」を、息つぎのあと「闇」の 0.02 秒前に置き、「闇の」を歌い始めてから光っていた）
        segs, cur = [], []
        for u in units:
            if not u["text"].strip():
                if cur:
                    segs.append(cur); cur = []
            elif u["t"] is not None:
                cur.append(u)
        if cur:
            segs.append(cur)
        for k in range(len(segs) - 1):
            seg, nxt = segs[k], segs[k + 1][0]["t"]
            if len(seg) < 2 or re.match(r"[A-Za-z]", seg[-1]["text"]):   # 英語の単語の間の空白は、区切りとしない
                continue
            a, b = seg[-2]["t"], seg[-1]["t"]
            g = [x for x in gaps if x[1] - x[0] >= min_gap and a < x[0] and x[1] <= b + 0.05]
            if g and nxt - b < 0.3:
                seg[-1]["t"] = round(max(a + 0.1, g[0][0] - 0.25), 2)
                moved += 1
    return moved


def add_interludes(lines_out, gaps, min_len=5.0, quiet=0.7):
    """部分と部分の間の、歌のない時間（間奏）に見出し「[間奏]」を入れ、光らせる時間（start）を付ける。
    - 前の部分の最後の言葉のあと、quiet 秒以上の無音が始まった所から、次の部分の最初の言葉まで。min_len 秒以上なら間奏
      （2026-11-14: 間奏は楽器を聴かせるつなぎなので、短いつなぎ（7 曲で 2.1〜3.5 秒、約 1〜2 小節）は含めない。
        テンポ 125 で約 2.5 小節の 5 秒以上とした。7 曲で見つかった間奏は 6.8〜14.9 秒）
    - 歌詞に見出しだけの部分（[Outro] など）があれば、[間奏] は足さず、その見出しに同じ決まりで start を付ける
    gaps: 声の出ていない区間（pyin_gaps）"""
    merged = []   # 0.15 秒以下の短い声の断片（雑音・息）をはさんだ無音は、つなげて 1 つの無音とする
    for g in sorted(gaps):
        if merged and g[0] - merged[-1][1] <= 0.15:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(tuple(g))
    gaps = merged

    def voice_end(t):
        g = next((g for g in gaps if g[1] > t + 0.2 and g[1] - max(g[0], t) >= quiet), None)
        return None if g is None else round(max(g[0], t + 0.2), 2)

    out, last_t, pending = [], None, []
    for ln in lines_out:
        words = [u for u in ln["units"] if u["text"].strip()]
        if ln["tag"]:
            pending.append(ln)
            continue
        if words:
            if pending:
                first_t = words[0]["t"]
                lineless = [x for x in pending[:-1]]   # 歌詞のない見出し（最後の 1 つは、この行の部分の見出し）
                ve = voice_end(last_t) if last_t is not None else None
                if last_t is not None and ve is not None and first_t - ve >= min_len:
                    if lineless:
                        for x in lineless:
                            x["start"] = ve
                    else:
                        out.append({"tag": "[間奏]", "units": [], "start": ve})
                out.extend(pending)
                pending = []
            last_t = words[-1]["t"]
        out.append(ln)
    for x in pending:   # 最後の歌詞のない見出し（[Outro] など）
        if last_t is not None:
            ve = voice_end(last_t)
            x["start"] = ve if ve is not None else round(last_t + 1.5, 2)
    out.extend(pending)
    return out


# ---------------- まとめ ----------------
def parse_lyrics(lyrics):
    """[(見出し, [行...])]。見出しのない最初の行は見出し "" に入れる"""
    blocks, cur = [], ["", []]
    for line in lyrics.splitlines():
        m = TAG.match(line)
        if m:
            if cur[0] or cur[1]:
                blocks.append(cur)
            cur = [line.strip(), []]
        elif line.strip():
            cur[1].append(line.strip())
    blocks.append(cur)
    return blocks


def refine(items, sections, sec_of, lines_out, v16, em, vocab, pg=None):
    """発音合わせのあとの直し（本番と手元の試験で同じ手順を使う）。(lines_out, debug) を返す。
    pg: 歌っていない区間（なければ計算する）"""
    pg = pg if pg is not None else pyin_gaps(v16)
    ev, each = ctc_evidence(items, em, vocab, (len(v16) / 16000) / em.shape[0])
    n_unsure = sum(e < UNSURE_EVIDENCE for e in ev)
    sure = {i for i, e in enumerate(ev) if e >= UNSURE_EVIDENCE}
    spf = (len(v16) / 16000) / em.shape[0]
    def fits(li, pairs):   # 言葉ごとの最初の音の、その時間（±0.1 秒）での確からしさの中央値
        roms = romanize_line(items[li][1]); idx = {id(u): k for k, u in enumerate(items[li][1])}
        vals = []
        for u, t in pairs:
            r = roms[idx[id(u)]] if id(u) in idx else ""
            if t is None or not r or r[0] not in vocab:
                continue
            f = int(t / spf); vals.append(float(em[max(0, f - 5):f + 6, vocab[r[0]]].max()))
        return float(np.median(vals)) if vals else -99.0
    fx = fix_by_melody(items, sec_of, sure, v16, ev, fits=fits)
    debug = {"evidence": [round(e, 2) for e in ev], "melody": sorted(fx)}
    # メロディでも直せなかった行（1 回しか出てこない行など）で、頭がハモリなどの小さい声の所にあれば、主旋律の歌い出しへ動かす
    # （文字起こしの AI（Whisper）は、読み込みに時間がかかり、この行は回ごとに聞き取りが変わったので使わない）
    sure = sure | fx
    n_quiet = fix_quiet_heads(items, v16, sure)
    fair = {i for i, e in enumerate(ev) if e >= UNSURE_EVIDENCE} - fx
    n_fill = fill_from_repeats(items, sec_of, sure, fair)
    print(f"手がかりの弱い行: {n_unsure} / メロディで置き直した行: {len(fx)} / 頭を歌い出しへ動かした行: {n_quiet} / "
          f"繰り返しの配分で置いた行: {n_fill}", flush=True)
    wild_units = set()   # 読めない言葉（何の音でもよい枠）の文字（このあとで計算し直す）
    for _, units in items:
        roms = romanize_line(units)
        for ui, r in enumerate(roms):
            if r == WILD:
                k = ui
                while k < len(units) and (k == ui or (units[k]["text"].strip() and not roms[k])):
                    wild_units.add(id(units[k])); k += 1
    # AI がはっきり聞き取れた言葉（その言葉の最初の音の確からしさが SURE_UNIT 以上）は、ほかの回に合わせて動かさない
    sure_units = {id(items[li][1][ui]) for (li, ui), e in each.items() if e >= SURE_UNIT}
    first_tok = {}   # 言葉ごとの最初の音（確からしさを測る音）
    for _, units in items:
        for u, r in zip(units, romanize_line(units)):
            if r and r[0] in vocab:
                first_tok[id(u)] = vocab[r[0]]

    def unit_fits(u, t):
        if t is None or id(u) not in first_tok:
            return 0.0   # 測れない言葉は、今までどおり動かしてよい
        f = int(t / spf)
        return float(em[max(0, f - 5):f + 6, first_tok[id(u)]].max())
    n_rep = fix_by_repeats(sections, skip=wild_units, frozen=sure_units, fits=unit_fits)
    peak_moved = set()
    n_peak = fix_by_peaks(items, em, vocab, (len(v16) / 16000) / em.shape[0], skip=wild_units, moved_ids=peak_moved)
    # 文字ごとの直しで、一部の回だけ動いた文字を、ほかの回とそろえる。音がはっきり聞こえる所へ動かした文字は戻さない
    # （2026-11-15: 「栄冠」の「栄」が 1・2 番だけ正しい位置に動き、3 番は条件にわずかに届かず遅いままだった。
    #   戻すと、1 回だけ正しく動いた「限界」の「限」を、ほかの回に合わせて元の遅い位置へ戻していた）
    n_rep += fix_by_repeats(sections, skip=wild_units, frozen=peak_moved | sure_units, fits=unit_fits)
    n_sil = fix_silence(items, pg, em=em, vocab=vocab, sec_per_frame=(len(v16) / 16000) / em.shape[0])
    n_tail = fix_line_tails(items, pg)
    print(f"繰り返しと比べて直した言葉: {n_rep} / 音がはっきり聞こえる所へ動かした文字: {n_peak} / "
          f"無音の中から出した言葉: {n_sil} / 行の最後を戻した言葉: {n_tail}", flush=True)
    last = 0.0
    for ln in lines_out:
        for u in ln["units"]:
            if u["t"] is None or u["t"] < last:
                u["t"] = last
            last = u["t"]
    lines_out = add_interludes(lines_out, pg)
    return lines_out, debug


def align(wav_path, lyrics, abc=None):
    blocks = parse_lyrics(lyrics)
    lines_out = []
    # 行ごとの単位と、仮の時間（あとで決める）
    items = []   # (見出し, [単位の dict...], 単位ごとの音の数)
    sections = []   # (見出し, [その部分の全部の単位])
    sec_of = []   # 行ごとの (部分の番号, 部分の歌詞全体)
    for sid, (tag, lines) in enumerate(blocks):
        if tag:
            lines_out.append({"tag": tag, "units": []})
        sections.append((tag, []))
        for ln in lines:
            units = [{"text": u, "t": None} for u in split_units(ln)]
            lines_out.append({"tag": "", "units": units})
            items.append((tag, units))
            sections[-1][1].extend(units)
            sec_of.append((sid, "\n".join(lines)))

    # 声を取り出す（楽譜とのずれの測定と、聞き取りの両方に使う）
    v16 = None
    try:
        v16 = vocals(wav_path)
    except Exception as e:
        print("声の取り出しに失敗:", str(e)[:200], flush=True)

    # まず発音で合わせる（音の単位の強制アライメント）。うまくいけば、ほかの方法は使わない
    if v16 is not None:
        try:
            silent = silent_gaps(v16)
            em, tok = ctc_emissions(v16)
            vocab = tok.get_vocab()
            READ_CHOICE.clear()
            rate = ctc_align(v16, items, em=em, vocab=vocab, silent=silent)
            # 辞書だけでは読みを決められない言葉（点数の並んだ読みがあるもの）だけ、歌声と一番よく合う読みを選び、合わせ直す
            n_read = choose_readings_by_audio(items, em, vocab, (len(v16) / 16000) / em.shape[0], silent, margin=1.0)
            if n_read:
                for _, units in items:
                    for u in units:
                        u["t"] = None
                rate = ctc_align(v16, items, em=em, vocab=vocab, silent=silent)
            print(f"歌声で選んだ読み: {n_read}語", flush=True)
            print(f"発音で合わせた: 言葉の {rate * 100:.0f}% に時間が付いた", flush=True)
            if rate >= 0.9:
                # 2026-11-14: 8 曲で確かめた組み合わせと順番。
                # 手がかりの弱い行を、同じ部分のほかの回のメロディで探して置き直す → 残りを繰り返しの時間配分で置く → 繰り返しの比較 →
                # 文字ごとに音がはっきり聞こえる所へ動かす → 無音の中の言葉を出す → 行の最後の言葉を戻す
                # （行の端を直す処理 fix_line_edges は、5 曲で行の歌い出しを悪くしたので使わない）
                lines_out, debug = refine(items, sections, sec_of, lines_out, v16, em, vocab)
                return {"lines": lines_out, "match_rate": round(rate, 3), "method": "ctc27", "debug": debug}
            for _, units in items:
                for u in units:
                    u["t"] = None
        except Exception as e:
            print("発音で合わせるのに失敗:", repr(e)[:300], flush=True)

    # 次に強制アライメント（stable-ts）で決める。うまくいけば、楽譜と聞き取りの方法は使わない
    if v16 is not None:
        try:
            words = stable_align(v16, lyrics)
            gaps = singing_gaps(v16)
            snapped = snap_to_voice(words, gaps)      # 言葉の単位で、息つぎ・休みを除いた始まりにする
            chars = spread_chars(snapped)             # そのあと、言葉の中の文字に時間を割り振る
            debug = {"words": [[w, round(a, 2), round(b, 2)] for w, a, b in words],
                     "snapped": [[w, round(a, 2), round(b, 2)] for w, a, b in snapped],
                     "gaps": [[round(a, 2), round(b, 2)] for a, b in gaps]}
            k = 0
            ok = 0
            for tag, units in items:
                for u in units:
                    body = re.sub(r"\s", "", u["text"])
                    if not body:
                        continue
                    # この単位の最初の文字を、当てはめ結果の中で順番に探す（少し先まで）
                    for j in range(k, min(k + 6, len(chars))):
                        if chars[j][0] == body[0]:
                            u["t"] = round(chars[j][1], 2)
                            k = j + len(body)
                            ok += 1
                            break
            def sung_between(x, y):
                """x〜y 秒のうち、歌っている時間の長さ"""
                quiet = sum(max(0.0, min(y, g[1]) - max(x, g[0])) for g in gaps)
                return max(0.0, (y - x) - quiet)

            def overlap(g, x, y):
                return max(0.0, min(y, g[1]) - max(x, g[0]))

            # (1) 行の最初の言葉と、日本語の空白のあとの言葉（フレーズの最初）は、次の言葉までの間に
            #     歌っていない区間があり、その言葉の時間からその区間までにほとんど歌っていなければ（0.2 秒未満）、
            #     区間の終わりから光らせる（2026-11-14: 当てはめが「All」を息つぎの位置に置いた）。
            #     英語の単語の間の空白は、フレーズの区切りとしない（「my」「life」まで動いてしまったため）
            for tag, units in items:
                for k, u in enumerate(units):
                    if u["t"] is None or not u["text"].strip():
                        continue
                    prev = next((x for x in reversed(units[:k]) if x["text"].strip()), None)
                    spaced = k > 0 and not units[k - 1]["text"].strip()
                    first = prev is None or (spaced and not re.match(r"[A-Za-z]", prev["text"]))
                    nxt = next((x for x in units[k + 1:] if x["text"].strip() and x["t"] is not None), None)
                    if not first or nxt is None:
                        continue
                    between = [g for g in gaps if g[0] < nxt["t"] and g[1] > u["t"] and g[1] <= nxt["t"] + 0.05]
                    if between and sung_between(u["t"], between[-1][0]) < 0.2:
                        u["t"] = round(max(u["t"], between[-1][1]), 2)

            fix_line_edges(items, gaps)
            n_units = sum(1 for _, units in items for u in units if u["text"].strip())
            rate = ok / max(1, n_units)
            print(f"強制アライメント: {ok}/{n_units} の言葉に時間が付いた", flush=True)
            if rate >= 0.8:
                last = 0.0
                seq = []
                for ln in lines_out:
                    for u in ln["units"]:
                        if u["t"] is None or u["t"] < last:
                            u["t"] = last
                        last = u["t"]
                        if u["text"].strip():
                            seq.append(u)
                # 同じ時間の言葉が続いたら、次の違う時間の言葉までの間で順番に分ける（1つあたり最大 0.3 秒）
                i = 0
                while i < len(seq):
                    j = i
                    while j + 1 < len(seq) and seq[j + 1]["t"] - seq[i]["t"] < 0.03:
                        j += 1
                    if j > i and j + 1 < len(seq):
                        step = min(0.3, (seq[j + 1]["t"] - seq[i]["t"]) / (j - i + 1))
                        for k in range(i + 1, j + 1):
                            seq[k]["t"] = round(seq[i]["t"] + step * (k - i), 2)
                    i = j + 1
                return {"lines": lines_out, "match_rate": round(rate, 3), "method": "stable-ts+pitch3", "debug": debug}
            for _, units in items:   # 合わなかったので、楽譜と聞き取りの方法でやり直す
                for u in units:
                    u["t"] = None
        except Exception as e:
            print("強制アライメントに失敗:", str(e)[:300], flush=True)

    # 1. 楽譜から
    score_based = False
    offsets = {}
    if abc:
        try:
            secs = score_sections(abc)
            if v16 is not None:
                # 2026-11-14 の試験: 実際の歌は、楽譜より曲全体で約1.6秒早かった（伸び縮みはなし）。
                # 曲全体のずれ（±6秒）を求め、さらに部分ごとの小さなずれ（±1.5秒）を求めて、楽譜の時間に足す
                voiced = voiced_mask(v16)
                smask = score_mask_of(secs, len(voiced))
                g = best_lag(voiced, smask, 0, len(voiced) * 0.05, 6.0)
                shifted = []
                for name, a, b, ns in secs:
                    smask_g = score_mask_of([(name, a, b, [(t + g, d) for t, d in ns])], len(voiced))
                    l = best_lag(voiced, smask_g, a + g - 1, b + g + 1, 1.5)
                    shifted.append((name, a + g + l, b + g + l, [(t + g + l, d) for t, d in ns]))
                    offsets[name + str(len(shifted))] = round(g + l, 2)
                secs = shifted
                print(f"楽譜とのずれ: 曲全体 {g:+.2f}秒 / 部分ごと {offsets}", flush=True)
            si = 0
            for tag, lines in blocks:
                if not lines:
                    continue
                key = section_key(tag.strip("[]"))
                # 同じ名前の、次の楽譜の部分を探す（歌のない部分や名前の違う部分は飛ばす）
                j = si
                while j < len(secs) and section_key(secs[j][0]) != key:
                    j += 1
                if j >= len(secs):
                    j = si if si < len(secs) else None
                if j is None:
                    break
                name, a, b, notes = secs[j]
                si = j + 1
                # この部分の行（items の中で、まだ時間の決まっていない、この見出しの行を順に）
                todo = [units for t, units in items if t == tag and units and units[0]["t"] is None][:len(lines)]
                lm = [sum(morae(u["text"]) for u in units) or 1 for units in todo]
                ranges = assign_lines(lm, notes)
                for k, ((s, e), units) in enumerate(zip(ranges, todo)):
                    seg = notes[s:e] or notes[-1:]
                    total = sum(morae(u["text"]) for u in units) or 1
                    acc = 0
                    if len(seg) >= 0.6 * total:
                        # 音符が十分あるときは、1音ずつ音符に割り当てる
                        for u in units:
                            idx = min(len(seg) - 1, int(acc * len(seg) / total))
                            u["t"] = round(seg[idx][0], 2)
                            acc += morae(u["text"])
                    else:
                        # 音符が足りないときは、行の始まりから次の行の始まりまでを、音の数の比率で均等に割る
                        t0 = seg[0][0]
                        nxt = ranges[k + 1][0] if k + 1 < len(ranges) else None
                        t1 = notes[nxt][0] if nxt is not None and nxt < len(notes) else seg[-1][0] + seg[-1][1]
                        t1 = max(t1, t0 + 0.2 * total)
                        for u in units:
                            u["t"] = round(t0 + (t1 - t0) * acc / total, 2)
                            acc += morae(u["text"])
            score_based = all(u["t"] is not None for _, units in items for u in units)
        except Exception as e:
            print("楽譜からの時間合わせに失敗:", str(e)[:200], flush=True)

    # 2. 歌声から（行ごとに、楽譜の時間の前後 4 秒の中だけで突き合わせ、ずれの中央値だけ行をずらす）
    heard = []
    try:
        heard = transcribe(v16) if v16 is not None else []
    except Exception as e:
        print("歌声の聞き取りに失敗:", str(e)[:200], flush=True)
    matched = total_chars = 0
    for tag, units in items:
        rd, owner = [], []
        for ui, u in enumerate(units):
            for ch in reading(u["text"]):
                rd.append(ch)
                owner.append(ui)
        total_chars += len(rd)
        if not rd or not heard:
            continue
        if units[0]["t"] is not None:
            lo, hi = units[0]["t"] - 4, units[-1]["t"] + 6
            win = [(c, t) for c, t in heard if lo <= t <= hi]
        else:
            win = heard
        if not win:
            continue
        sm = difflib.SequenceMatcher(None, "".join(rd), "".join(c for c, _ in win), autojunk=False)
        shifts, got = [], {}
        for a, b, size in sm.get_matching_blocks():
            for k in range(size):
                got.setdefault(owner[a + k], win[b + k][1])
        matched += sum(size for _, _, size in sm.get_matching_blocks())
        if units[0]["t"] is not None:
            shifts = [got[ui] - units[ui]["t"] for ui in got]
            # 4文字以上合っていて、合った文字のずれがそろっていて（ばらつき 1 秒以内）、
            # ずれが 2.5 秒以内のときだけ信じる（2026-11-14 の試験で、聞き取りの誤りで 6 秒ずれた行があったため）
            if len(shifts) >= 4:
                d = float(np.median(shifts))
                spread = float(np.percentile(shifts, 75) - np.percentile(shifts, 25))
                if abs(d) <= 2.5 and spread <= 1.0:
                    for u in units:
                        u["t"] = round(max(0.0, u["t"] + d), 2)
        else:   # 楽譜がないときは、合った文字の時間をそのまま使う
            for ui, t in got.items():
                units[ui]["t"] = round(t, 2)

    # 行の順番が前後しないようにする（前の行より前に始まる行は、前の行の最後の言葉のすぐあとにする）
    prev_end = 0.0
    for tag, units in items:
        ts = [u["t"] for u in units if u["t"] is not None]
        if ts and ts[0] < prev_end:
            d = prev_end + 0.05 - ts[0]
            for u in units:
                if u["t"] is not None:
                    u["t"] = round(u["t"] + d, 2)
        ts = [u["t"] for u in units if u["t"] is not None]
        if ts:
            prev_end = ts[-1]

    # 時間の決まらなかった単位は、直前の単位と同じにする
    last = 0.0
    for ln in lines_out:
        for u in ln["units"]:
            if u["t"] is None:
                u["t"] = last
            last = u["t"]
    return {"lines": lines_out, "match_rate": round(matched / max(1, total_chars), 3), "score_based": score_based,
            "offsets": offsets, "method": "score"}
