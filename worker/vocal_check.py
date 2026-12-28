"""曲に声が入っているかを確かめる（Demucs で声と伴奏に分けて、声が鳴っている時間の割合を測る）

下書き音源を強く効かせすぎると、キーは守られても声のない曲（下書きを作り直しただけの曲）になることがある。
キーと BPM の判定だけではこれを見分けられないので、歌ありの曲はこの判定も通ったものだけを合格にする。
2026-11-12 の比較（10曲）: 声ありの曲は 44〜62%、声なしの曲は 0〜1%。
"""
import numpy as np
import soundfile as sf
import torch

VOCAL_MIN = 0.2      # 声が鳴っている時間の割合がこれ未満なら「声なし」
_models = {}


def _load(device, name="htdemucs"):
    if name not in _models:
        from demucs.pretrained import get_model
        _models[name] = get_model(name).to(device).eval()
    return _models[name]


def separate(path, device=None, name="htdemucs"):
    """Demucs で分けた音（htdemucs: {"vocals","bass","other","drums"}、htdemucs_6s: さらに "guitar","piano"。モノラルの numpy）と標本化周波数を返す"""
    from demucs.apply import apply_model
    import julius
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = _load(device, name)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.T.copy())
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if sr != m.samplerate:
        x = julius.resample_frac(x, sr, m.samplerate)
        sr = m.samplerate
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(m, ((x - mean) / std)[None].to(device), device=device, split=True, overlap=0.25)[0]
    out = out * std + mean
    return {name: out[i].mean(0).cpu().numpy() for i, name in enumerate(m.sources)}, sr


def separate_for_key(path, device=None):
    """キーの判定用の分離。曲分離アプリ（music-separator/backend/app/main.py）と同じ手順で 6 つに分ける:
    soundfile で読み、ステレオにし、torchaudio で Demucs の標本化周波数に直し、一番大きい所が 1 を超えるときだけ 1 に下げ、
    apply_model を既定の設定で使う。判定に渡す音を曲分離アプリとまったく同じにするため
    （2026-12-06: 前処理（標準化・julius での変換）が違うだけで、同じ判定でもらしさに曲分離アプリにない D♭ が付いた）。
    戻り値は {名前: モノラルの numpy}・標本化周波数"""
    from demucs.apply import apply_model
    import torchaudio
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = _load(device, "htdemucs_6s")
    x, sr = sf.read(path, dtype="float32", always_2d=True)   # torchaudio.load(backend="soundfile") と同じ値（この版の torchaudio は torchcodec が要るため）
    w = torch.from_numpy(x.T.copy())
    if w.shape[0] == 1:
        w = torch.cat([w, w], dim=0)
    if sr != m.samplerate:
        w = torchaudio.transforms.Resample(sr, m.samplerate)(w)
        sr = m.samplerate
    mx = w.abs().max()
    if mx > 1.0:
        w = w * (1.0 / mx)
    # 曲分離アプリと同じく、毎回同じずらし方（同じ乱数）で分離する（同じ曲なら判定も必ず同じになる）
    import random
    random.seed(0)
    torch.manual_seed(0)
    with torch.no_grad():
        out = apply_model(m, w[None].to(device), device=device)[0]
    return {name: out[i].mean(0).cpu().numpy() for i, name in enumerate(m.sources)}, sr


def ratio_from_stems(stems, sr):
    """0.5秒ごとに「声の音量が伴奏の -12dB 以上か」を見て、その割合（0〜1）を返す"""
    v = stems["vocals"]
    n = sum(a for k, a in stems.items() if k != "vocals")
    w = sr // 2
    k = len(v) // w
    fv = np.sqrt((v[:k * w].reshape(k, w) ** 2).mean(1))
    fn = np.sqrt((n[:k * w].reshape(k, w) ** 2).mean(1)) + 1e-9
    return float((20 * np.log10(fv / fn + 1e-9) > -12).mean())


def vocal_ratio(path, device=None):
    """0.5秒ごとに「声の音量が伴奏の -12dB 以上か」を見て、その割合（0〜1）を返す"""
    stems, sr = separate(path, device)
    return ratio_from_stems(stems, sr)
