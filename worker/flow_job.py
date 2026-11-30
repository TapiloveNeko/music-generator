"""Google Flow Music で曲を作る・直す（アプリの「作る AI」で Flow Music を選んだとき）。使い方: flow_job.py <job.json> <一時フォルダ>

worker/modal_yue2.py と同じ形で動く: 一時フォルダの outputs/ に曲（songN.mp3 と songN.json）と結果を書き、
log.txt に経過を書き、最後に done を置く。アプリ（app/server.py）は YuE2 のときと同じ取り込み方で取り込む。

- 作る: Flow Music の Compose に、曲調（キーと BPM を書き足したもの）と歌詞を入れて Generate を押す（1 回で 1 曲）。
  落とした曲を Essentia（キー・BPM）と声の割合で判定し、外れていれば同じ会話でもう一度作らせる（1 曲につき max_tries 回まで）。
- 直す: その曲を作った Flow Music の会話（Ask Producer...）に、ユーザーの頼みを送る。作り直された曲を同じように判定する。
- 長調・短調が合っていれば、キーと BPM はアプリが曲の高さと速さを変えて合わせる（2026-11-30 ユーザーの指示。YuE2 の曲は書き換えない決まりのまま）。
  長調・短調が違うとき（または BPM が 2 倍・半分ほど違うとき）だけ作り直す。
"""
import json
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abc_edit  # noqa: E402
import flow_browser  # noqa: E402
from check_song import analyze  # noqa: E402

KEY_WORDS = {"b": "-flat", "#": "-sharp"}


def key_words(key, scale):
    """"Ab" "major" → "A-flat major"（Flow Music には英語で書くほうが伝わる）"""
    if not key:
        return ""
    return key[0] + KEY_WORDS.get(key[1:2], "") + " " + ("minor" if scale == "minor" else "major")


def judge(mp3, key, scale, bpm):
    """YuE2 と同じ判定（Essentia のキー・BPM、Demucs の声の割合）"""
    from vocal_check import vocal_ratio
    k, s, _st, b = analyze(mp3)
    vr = vocal_ratio(mp3, device="cpu")
    ok_key = key is None or (abc_edit.tonic(k) == abc_edit.tonic(key) and s == scale)
    ok_bpm = bpm is None or abs(b - bpm) <= 3
    fails = []
    if not ok_key:
        fails.append(f"キーが {k} {s} と判定された（指定 {key} {scale}）")
    if not ok_bpm:
        fails.append(f"BPM が {b} と判定された（指定 {bpm}・±3 まで）")
    if vr < 0.2:
        fails.append(f"歌声の割合が {vr * 100:.0f}%（20% 以上で合格。歌がほとんど入っていない）")
    return ok_key and ok_bpm and vr >= 0.2, {"key_judged": f"{k} {s}", "bpm_judged": b, "vocal": round(vr, 2), "judge_fail": fails}


def fit(mp3, res, key, scale, bpm, log):
    """Flow Music の曲を、指定のキー・BPM に合わせる（2026-11-30 ユーザーの指示: Flow Music はキー・BPM を守らないので、
    長調・短調が合っていれば、出来た曲の高さと速さをアプリで変えて合わせる。長調・短調が違うときだけ作り直す。
    ずらす幅が大きいと声が不自然になる・音域が変わるのは、ユーザーが了承済み）。
    合わせたあと、Essentia でもう一度測って指定どおりか確かめる。
    2026-11-30: C# major・BPM 120 の曲を 5 半音下げて 125 にすると、Essentia は Bb minor と判定した（高さだけなら Ab major）。
    そのときは反対の向き（7 半音上げ）でも試し、Essentia が指定どおりと判定したほうを使う。
    返り値: (合わせた曲の mp3, 変えた内容, 測り直した結果) / 合わせられないとき (None, 理由, None)"""
    k, s = res["key_judged"].split()
    if key and s != scale:
        return None, f"長調・短調が違う（{k} {s}、指定 {key} {scale}）", None
    shifts = [0]
    if key:
        d = (abc_edit.tonic(key) - abc_edit.tonic(k)) % 12
        near = d - 12 if d > 6 else d   # 上げるか下げるか、近いほうを先に試す
        shifts = [near] + ([near + 12 if near < 0 else near - 12] if near else [])
    tempo = 1.0
    if bpm and res["bpm_judged"]:
        tempo = bpm / res["bpm_judged"]
        if not 0.8 <= tempo <= 1.25:
            # 2 倍・半分などは、測り違いの可能性が高い。無理に伸び縮みさせず作り直す
            return None, f"BPM が {res['bpm_judged']} と大きく違う（指定 {bpm}）", None
    base = mp3[:-4]
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", mp3, base + "_in.wav"], check=True)
    tried = []
    try:
        for semis in shifts:
            subprocess.run(["rubberband", "-3", "-F", "-q", "-T", f"{tempo:.5f}", "-p", str(semis), base + "_in.wav", base + "_fit.wav"],
                           check=True, capture_output=True)
            k2, s2, _st, b2 = analyze(base + "_fit.wav")
            tried.append(f"{semis:+d} 半音 → {k2} {s2} / BPM {b2}")
            ok_key = key is None or (abc_edit.tonic(k2) == abc_edit.tonic(key) and s2 == scale)
            ok_bpm = bpm is None or abs(b2 - bpm) <= 3
            log(f"高さを {semis:+d} 半音・速さを {tempo:.3f} 倍に変えた → {k2} {s2} / BPM {b2}（{'指定どおり' if ok_key and ok_bpm else '指定と違う'}）")
            if ok_key and ok_bpm:
                out = base + "_fit.mp3"
                subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", base + "_fit.wav", "-b:a", "256k", out], check=True)
                info = {"before": {"key": res["key_judged"], "bpm": res["bpm_judged"]}, "semitones": semis, "tempo": round(tempo, 4)}
                return out, info, {"key_judged": f"{k2} {s2}", "bpm_judged": b2}
        return None, "高さと速さを変えても、Essentia の判定が指定どおりにならなかった（" + "、".join(tried) + "）", None
    finally:
        for f in (base + "_in.wav", base + "_fit.wav"):
            if os.path.exists(f):
                os.remove(f)


def length(mp3):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3], capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 1)
    except ValueError:
        return None


def sound_text(style, key, scale, bpm):
    parts = [style.strip().rstrip(",")] if style else []
    if key:
        parts.append(f"key of {key_words(key, scale)}")
    if bpm:
        parts.append(f"{bpm} bpm")
    return ", ".join(p for p in parts if p)


def main():
    job = json.load(open(sys.argv[1]))
    tmp = sys.argv[2]
    out = os.path.join(tmp, "outputs")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(tmp, "log.txt"), "a")

    def log(*a):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    try:
        if job["mode"] == "edit":
            run_edit(job, out, log)
        else:
            run_generate(job, out, log)
    except flow_browser.FlowError as e:
        log("止まりました:", e)
        json.dump({"error": str(e)}, open(os.path.join(out, "flow_error.json"), "w"), ensure_ascii=False)
    except Exception:  # noqa: BLE001
        log(traceback.format_exc())
        raise
    open(os.path.join(tmp, "done"), "w").write("1")


def run_generate(job, out, log):
    key, scale, bpm = job.get("key"), job.get("scale", "major"), job.get("bpm")
    sound = sound_text(job.get("style", ""), key, scale, bpm)
    lyrics_list = job.get("lyrics_list") or [job.get("lyrics", "")] * job["n_songs"]
    tries = job.get("max_tries", 3)
    results, judge_fails = [], []
    for i in range(job["n_songs"]):
        lyrics = lyrics_list[i] if i < len(lyrics_list) else lyrics_list[-1]
        session = None
        for t in range(1, tries + 1):
            name = f"song{i + 1:02d}_try{t}"
            t0 = time.time()
            log(f"曲{i + 1}（{t}回目）を Flow Music で作ります")
            session, paths = flow_browser.generate(sound, lyrics, out, name, session=session, log=log)
            mp3 = paths[-1]
            sec = round(time.time() - t0)
            ok, res = judge(mp3, key, scale, bpm)
            fitted = None
            if not ok and res["vocal"] >= 0.2:
                new, fitted, again = fit(mp3, res, key, scale, bpm, log)
                if new:
                    # 合わせた曲を測り直した結果（声の割合は、高さと速さを変えても変わらないので元の値のまま）
                    ok, res = True, dict(res, **again, judge_fail=[])
                    os.remove(mp3); mp3 = new
                else:
                    log(f"曲{i + 1}（{t}回目）は合わせられないので作り直します: {fitted}")
                    res["judge_fail"].append(fitted); fitted = None
            meta = {"engine": "flow", "style": job.get("style", ""), "sound": sound, "lyrics": lyrics, "key": key, "scale": scale, "bpm": bpm,
                    "description": job.get("description", ""), "flow_session": session, "ok": ok, **res,
                    "sec": sec, "length": length(mp3), "try": t, "fitted": fitted}
            log(f"曲{i + 1}（{t}回目）{'合格' if ok else '不合格'}: {res['key_judged']} / BPM {res['bpm_judged']} / 声 {res['vocal'] * 100:.0f}% / {sec}秒")
            if ok or t == tries:
                final = f"song{i + 1:02d}"
                os.replace(mp3, os.path.join(out, final + ".mp3"))
                json.dump(meta, open(os.path.join(out, final + ".json"), "w"), ensure_ascii=False, indent=1)
                results.append({"name": final, **{k: meta[k] for k in ("ok", "key_judged", "bpm_judged", "vocal", "sec", "length")}})
                if not ok:
                    judge_fails.append(f"曲{i + 1}（{tries}回作って合格なし・最後の回）: " + "／".join(res["judge_fail"]))
                break
            os.remove(mp3)
    json.dump(results, open(os.path.join(out, "results.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"range_failures": 0, "judge_fails": judge_fails}, open(os.path.join(out, "generate_result.json"), "w"), ensure_ascii=False)


def run_edit(job, out, log):
    song = job["song"]
    key, scale, bpm = song.get("key"), song.get("scale", "major"), song.get("bpm")
    session = song.get("flow_session")
    if not session:
        json.dump({"ok": False, "error": "この曲を作った Flow Music の会話が記録に残っていないので、直せません"},
                  open(os.path.join(out, "edit_result.json"), "w"), ensure_ascii=False)
        return
    # ユーザーの頼みをそのまま送る。キー・BPM は守らせたい条件なので、毎回書き添える
    keep = []
    if key:
        keep.append(f"key of {key_words(key, scale)}")
    if bpm:
        keep.append(f"{bpm} BPM")
    msg = job["request"] + ("\n\n(Keep " + " and ".join(keep) + ".)" if keep else "")
    tries = job.get("max_tries", 2)
    last = None
    for t in range(1, tries + 1):
        log(f"Flow Music に直しを頼みます（{t}回目）")
        reply, paths = flow_browser.ask(session, msg, out, f"edit_try{t}", log=log)
        mp3 = paths[-1]
        ok, res = judge(mp3, key, scale, bpm)
        fitted = None
        if not ok and res["vocal"] >= 0.2:
            new, fitted, again = fit(mp3, res, key, scale, bpm, log)
            if new:
                ok, res = True, dict(res, **again, judge_fail=[])
                os.remove(mp3); mp3 = new
            else:
                res["judge_fail"].append(fitted); fitted = None
        log(f"直した曲（{t}回目）{'合格' if ok else '不合格'}: {res['key_judged']} / BPM {res['bpm_judged']} / 声 {res['vocal'] * 100:.0f}%")
        meta = dict(song, engine="flow", flow_session=session, ok=ok, **res, length=length(mp3), request=job["request"], flow_reply=reply[-800:], fitted=fitted)
        if ok:
            os.replace(mp3, os.path.join(out, "edit_song.mp3"))
            json.dump(meta, open(os.path.join(out, "edit_song.json"), "w"), ensure_ascii=False, indent=1)
            json.dump({"ok": True, "name": "edit_song", "summary": job.get("summary") or job["request"]},
                      open(os.path.join(out, "edit_result.json"), "w"), ensure_ascii=False, indent=1)
            return
        last = res
        # 外れたときは、測った値を伝えてもう一度頼む
        msg = (f"The song you just made was measured as {res['key_judged']}, {res['bpm_judged']} BPM. "
               f"Please make it again in {' and '.join(keep)}, keeping everything else from my last request: {job['request']}")
    json.dump({"ok": False, "reason": "直した曲が判定に落ちました:\n・" + "\n・".join(last["judge_fail"])},
              open(os.path.join(out, "edit_result.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
