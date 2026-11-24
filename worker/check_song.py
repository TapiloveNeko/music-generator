"""曲のキーとBPMを判定する（ユーザーのアプリと同じ Essentia の方法）"""
import sys
from collections import Counter
import essentia.standard as es

def analyze(path):
    audio = es.MonoLoader(filename=path, sampleRate=44100)()
    key, scale, strength = es.KeyExtractor()(audio)
    bpm, _, _, _, _ = es.RhythmExtractor2013(method="multifeature")(audio)
    percival_bpm = es.PercivalBpmEstimator()(audio)
    cands = [b for base in [bpm, percival_bpm]
             for b in [base, base * 2, base / 2, base * 1.5, base / 1.5] if 60 <= b <= 300]
    if cands:
        bpm = Counter([round(b) for b in cands]).most_common(1)[0][0]
    return key, scale, float(strength), round(bpm)

if __name__ == "__main__":
    for p in sys.argv[1:]:
        k, s, st, b = analyze(p)
        print(f"{k} {s}  (強さ {st:.2f})  BPM {b}   {p.split('/')[-1]}")
