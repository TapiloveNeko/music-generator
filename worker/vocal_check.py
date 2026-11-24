"""曲に声が入っているかを確かめる（Demucs で声と伴奏に分けて、声が鳴っている時間の割合を測る）

下書き音源を強く効かせすぎると、キーは守られても声のない曲（下書きを作り直しただけの曲）になることがある。
キーと BPM の判定だけではこれを見分けられないので、歌ありの曲はこの判定も通ったものだけを合格にする。
2026-11-12 の比較（10曲）: 声ありの曲は 44〜62%、声なしの曲は 0〜1%。
"""
import numpy as np
import soundfile as sf
import torch

VOCAL_MIN = 0.2      # 声が鳴っている時間の割合がこれ未満なら「声なし」
_model = None


def _load(device):
    global _model
    if _model is None:
        from demucs.pretrained import get_model
        _model = get_model("htdemucs").to(device).eval()
    return _model


def vocal_ratio(path, device=None):
    """0.5秒ごとに「声の音量が伴奏の -12dB 以上か」を見て、その割合（0〜1）を返す"""
    from demucs.apply import apply_model
    import julius
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = _load(device)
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
    i = m.sources.index("vocals")
    v = out[i].mean(0).cpu().numpy()
    n = (out.sum(0) - out[i]).mean(0).cpu().numpy()
    w = sr // 2
    k = len(v) // w
    fv = np.sqrt((v[:k * w].reshape(k, w) ** 2).mean(1))
    fn = np.sqrt((n[:k * w].reshape(k, w) ** 2).mean(1)) + 1e-9
    return float((20 * np.log10(fv / fn + 1e-9) > -12).mean())
