"""Kaggle の無料の GPU（T4 ×2）で YuE2 を動かす（2026-12-27 ユーザー「設定画面から Modal と Kaggle のどっちを使うか選択」）。中身は Modal と同じ yue2_job.py

使い方: python kaggle_yue2.py job.json 出力フォルダ      （modal_yue2.py と同じ。出力フォルダに outputs/・log.txt・done を書く）
  - 「【状態】queued / preparing / running」の行で、順番待ち・準備中・作曲中を知らせる（server.py が画面に出す）
  - 【経過】の行は、Kaggle で動いている途中の記録から読んで、そのまま流す
  - 送る前に、Kaggle の処理の名前を 出力フォルダ/remote.json に書く。このファイルがある状態で起動すると、送らずに、その処理を続きから待って受け取る
    （2026-12-28: アプリの更新・Mac の再起動・サーバーの作り直しで受け取り係が消えても、曲を受け取れるように）
  - 止められても（SIGINT・SIGTERM）、Kaggle の処理は消さない。消すのは、出力フォルダに cancel というファイルがあるとき（画面のキャンセル）だけ
  - --cancel を付けると、remote.json の処理を消して終わる（受け取り係がいないときのキャンセル）
  - 1 回ごとに非公開のノートブックを 1 つ作り、結果を受け取ったら消す
"""
import base64
import glob
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

from why import SKIP_LINE

HERE = os.path.dirname(os.path.abspath(__file__))
KAGGLE = os.path.join(os.path.dirname(sys.executable), "kaggle")
YOMI = "music-gen-yomi"   # 歌詞の読みの辞書（2.5MB。プログラムと一緒には送れない大きさなので、非公開のデータとして置いてある）
MARK = "@@MG"             # Kaggle の途中の記録は日本語が化けるので、英数字だけの JSON にして流す

RUNNER = r'''
import base64, glob, gzip, io, json, os, queue, shutil, subprocess, sys, tarfile, threading, time
T0 = time.time(); MARK = "@@MG"; lock = threading.Lock(); seq = [0]
def say(kind, **k):
    with lock:
        seq[0] += 1
        print(MARK + json.dumps(dict(k, kind=kind, n=seq[0])), flush=True)
P = json.loads(base64.b64decode("__PAYLOAD__"))
W = "/kaggle/working"; A = "/tmp/ace"; os.makedirs(A, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(P["code"])), mode="r:xz").extractall(A)
say("state", state="preparing")
for f in glob.glob("/kaggle/input/**/yomi_jmdict*", recursive=True):
    if os.path.isdir(f): continue
    if f.endswith(".tsv"):
        gzip.open(A + "/yomi_jmdict.tsv.gz", "wb").write(open(f, "rb").read())
    else:
        shutil.copy(f, A)
env = dict(os.environ, PATH=os.path.expanduser("~/.local/bin") + ":" + os.environ["PATH"])
r = subprocess.run("""set -e
cd /tmp/ace
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1
W=yue2_infer-0.1.5-py3-none-any.whl
curl -sL -o $W https://huggingface.co/m-a-p/YuE2-3B/resolve/main/$W
uv venv -q --python 3.11 /tmp/yv
uv pip install -q --python /tmp/yv/bin/python ./$W __PIP__
/tmp/yv/bin/python -c "import yue2, essentia, demucs, librosa, beat_this; print('ok')"
""", shell=True, executable="/bin/bash", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
open(W + "/setup.txt", "w").write(r.stdout[-6000:])
if r.returncode:
    say("error", text=r.stdout[-600:]); sys.exit(1)
if P["dry"]:   # 送る・受け取る仕組みだけの確かめ（GPU を使わない）
    r = subprocess.run(["/tmp/yv/bin/python", "-c", "import sys; sys.path.insert(0,'/tmp/ace'); import yue2_job, bgm_score, yomi, align, keyjudge, section_keys, speed_frame, why; print('import ok')"], cwd=A, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(env, OUT=W, JOB="x"))
    say("state", state="running")
    for k in range(3):
        say("progress", line="\u3010\u7d4c\u904e\u3011" + json.dumps({"case": None, "kind": "line", "text": "\u78ba\u304b\u3081 %d" % k})); time.sleep(4)
    d = W + "/case1"; os.makedirs(d, exist_ok=True); open(d + "/log.txt", "w").write(r.stdout + str(os.listdir(A))); open(d + "/results.json", "w").write("[]"); open(d + "/generate_result.json", "w").write("{}")
    say("done"); sys.exit(0)
subprocess.run(["/tmp/yv/bin/python", "-c", "from huggingface_hub import snapshot_download as s; s('m-a-p/YuE2-3B'); s('m-a-p/YuE2-Vae')"], env=env)
gpus = max(1, subprocess.run("nvidia-smi -L", shell=True, stdout=subprocess.PIPE, text=True).stdout.count("GPU "))
say("state", state="running")
q = queue.Queue()
for i, j in enumerate(P["jobs"], 1): q.put((i, j))
def step(i, text, kind="line"):
    say("progress", line="\u3010\u7d4c\u904e\u3011" + json.dumps({"case": i if len(P["jobs"]) > 1 else None, "kind": kind, "text": text}))
if len(P["jobs"]) > 1:   # wait lines for the cases that do not fit on the GPUs
    for i in range(1, len(P["jobs"]) + 1):
        step(i, "\u4f5c\u66f2\u4e2d\u2026" if i <= gpus else "Kaggle\u306e\u540c\u6642\u7a3c\u50cd\u6570\u306e\u4e0a\u9650\u304c%d\u3064\u307e\u3067\u306e\u305f\u3081\u4f5c\u66f2\u5f85\u6a5f\u4e2d\u2026" % gpus, "start")
def work(g):
    time.sleep(g * 90)   # 2 つ同時に読み込むと本体のメモリが足りなくなるおそれがあるので、ずらして始める
    while True:
        try: i, j = q.get_nowait()
        except queue.Empty: return
        d = W + "/case%d" % i; os.makedirs(d, exist_ok=True)
        if os.path.exists("/tmp/stop_all"):   # 先の案で同じエラーが 2 回続いた。まだ始めていない案は作らない
            why = __SKIP__
            step(i, why)
            if j["mode"] == "edit": json.dump({"ok": False, "ops": j.get("ops") or [], "summary": j.get("summary", ""), "reason": why}, open(d + "/edit_result.json", "w"))
            else: json.dump([], open(d + "/results.json", "w")); json.dump({"range_failures": 0, "judge_fails": [], "case_fails": ["%d\u6848\u76ee: %s" % (i, why)]}, open(d + "/generate_result.json", "w"))
            open(d + "/log.txt", "w").write(why + "\n")
            continue
        jp = "/tmp/job%d.json" % i; json.dump(j, open(jp, "w"))
        left = 11.4 - (time.time() - T0) / 3600
        e = dict(env, CUDA_VISIBLE_DEVICES=str(g), OUT=d, JOB=jp, MPLBACKEND="Agg", STOP_FILE="/tmp/stop_all", PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONPATH=A, BUDGET_HOURS="%.2f" % left, EST_SEC="1800" if j.get("bgm") else "4000")
        p = subprocess.Popen(["/tmp/yv/bin/python", "-u", A + "/yue2_job.py"], cwd=A, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        t = time.time()
        with open(d + "/log.txt", "w") as f:
            for l in p.stdout:
                f.write(l); f.flush()
                if l.startswith("\u3010\u7d4c\u904e\u3011"): say("progress", line=l.rstrip("\n"))
            if p.wait(): step(i, "\u9014\u4e2d\u3067\u6b62\u307e\u3063\u305f\u305f\u3081\u5931\u6557")
            f.write("\n\u7d42\u4e86\u30b3\u30fc\u30c9 %d / \u5168\u4f53 %d\u79d2\n" % (p.wait(), time.time() - t))
th = [threading.Thread(target=work, args=(g,)) for g in range(min(gpus, len(P["jobs"])))]
[t.start() for t in th]; [t.join() for t in th]
say("done")
'''
PIP = ('"essentia==2.1b6.dev1389" "demucs==4.1.0" "torchaudio==2.10.0" bitsandbytes "stable-ts==2.19.1" "openai-whisper==20250625" "librosa==0.11.0" '
       '"beat_this @ https://github.com/CPJKU/beat_this/archive/main.zip"')


def kaggle(*a, timeout=180):
    p = subprocess.run([KAGGLE, *a], capture_output=True, text=True, timeout=timeout, errors="replace")
    return p.returncode, "\n".join(x for x in (p.stdout + p.stderr).splitlines() if "outdated `kaggle`" not in x)


def quota_left():
    """今週の GPU の無料枠の残り（時間）。分からなければ None"""
    try:
        m = re.search(r"^GPU\s+([\d.]+)h\s+([\d.]+)h", kaggle("quota", timeout=30)[1], re.M)
        return float(m.group(2)) if m else None
    except Exception:  # noqa: BLE001
        return None


def forget(out_dir, timeout=25):
    """キャンセル: Kaggle の処理を消し、続きから受け取るための記録も消す"""
    f = os.path.join(out_dir, "remote.json")
    try:
        ref = json.load(open(f))["ref"]
    except Exception:  # noqa: BLE001
        return
    print("Kaggle の処理を消しています", flush=True)
    for _ in range(2):
        try:
            code, text = kaggle("kernels", "delete", ref, "-y", timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        if code == 0 or GONE.search(text):
            os.remove(f)
            return


GONE = re.compile(r"was denied|don.t have access|\b404\b")   # Kaggle にもうない


def main(job_path, out_dir, dry=False):
    from modal_yue2 import split_cases   # 案の分け方・送るファイルの一覧・まとめ方は Modal と同じ
    say = lambda *a: print(*a, flush=True)
    jobs = split_cases(json.load(open(job_path)))
    os.makedirs(os.path.join(out_dir, "outputs"), exist_ok=True)

    def fail(msg):
        open(os.path.join(out_dir, "log.txt"), "w").write(msg + "\n")
        say(msg)
        sys.exit(1)
    remote = os.path.join(out_dir, "remote.json")
    stopping = [False]

    def stop(*_):
        if not stopping[0]:
            stopping[0] = True
            if os.path.exists(os.path.join(out_dir, "cancel")):
                forget(out_dir, timeout=12)
            os._exit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if os.path.exists(remote):
        ref = json.load(open(remote))["ref"]
        say("続きから待ちます: " + ref)
    else:
        ref = push(jobs, dry, remote, fail)
    say("【状態】queued")
    wait_and_take(ref, jobs, out_dir, say, fail)


def push(jobs, dry, remote, fail):
    """Kaggle に送って、処理の名前を返す"""
    from modal_yue2 import FILES
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for f in FILES:
            if not f.startswith("yomi_jmdict"):
                t.add(os.path.join(HERE, f), arcname=f)
        t.add(os.path.join(HERE, "..", "app", "sing_speed.py"), arcname="sing_speed.py")
    payload = base64.b64encode(json.dumps({"code": base64.b64encode(buf.getvalue()).decode(), "jobs": jobs, "dry": dry}).encode()).decode()
    user = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
    slug = "music-generator-" + time.strftime("%Y%m%d-%H%M%S")
    ref = f"{user}/{slug}"
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "run.py"), "w").write(RUNNER.replace("__PAYLOAD__", payload).replace("__PIP__", PIP).replace("__SKIP__", json.dumps(SKIP_LINE)))
        meta = {"id": ref, "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not dry,
                "enable_tpu": False, "enable_internet": True, "dataset_sources": [f"{user}/{YOMI}"], "kernel_sources": [], "competition_sources": [], "model_sources": []}
        if not dry:
            meta["machine_shape"] = "NvidiaTeslaT4"
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"))
        with open(remote + ".tmp", "w") as f:   # 送った直後に消えても見つけられるよう、送る前に書く
            json.dump({"ref": ref}, f)
        os.replace(remote + ".tmp", remote)
        code, text = kaggle("kernels", "push", "-p", d, *([] if dry else ["--accelerator", "NvidiaTeslaT4"]))
    if code or "successfully pushed" not in text:
        os.remove(remote)
        if re.search(r"maximum.*session|session count", text, re.I):
            fail("Kaggle で同時に動かせる GPU の処理の数がいっぱいです。先に送った処理が終わってから、もう一度作ってください。")
        fail("Kaggle に送れませんでした: " + text[-400:])
    return ref


def wait_and_take(ref, jobs, out_dir, say, fail):
    """終わるまで待って、結果を出力フォルダに置く"""
    from modal_yue2 import merge
    seen, done, err, cur = set(), threading.Event(), [], ["queued"]

    def state(s):
        if cur[0] != s:
            cur[0] = s
            say("【状態】" + s)

    def follow():   # 動いている間の記録を読み続ける（途切れたらつなぎ直す。番号で重なりを除く）
        while not done.is_set():
            p = subprocess.Popen([KAGGLE, "kernels", "logs", "-f", ref], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
            for l in p.stdout:
                k = l.find(MARK)
                if k < 0:
                    continue
                try:
                    e = json.loads(l[k + len(MARK):])
                except ValueError:
                    continue
                if e["n"] in seen:
                    continue
                seen.add(e["n"])
                if e["kind"] == "state":
                    state(e["state"])
                elif e["kind"] == "progress":
                    say(e["line"])
                elif e["kind"] == "error":
                    err.append(e["text"])
            p.wait()
            done.wait(10)
    st, th, gone = "", None, 0
    while True:
        try:
            _, text = kaggle("kernels", "status", ref, timeout=60)
            m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text)
            st = m.group(1) if m else st
            gone = gone + 1 if not m and GONE.search(text) else 0
        except Exception:  # noqa: BLE001  通信が切れたら、次の回に聞き直す
            pass
        if st == "RUNNING" and th is None:
            state("preparing")
            th = threading.Thread(target=follow, daemon=True)
            th.start()
        if gone >= 12:   # 2 分続けて「ない」と返ってきた
            done.set()
            fail("Kaggle: 送った処理が Kaggle に見つかりませんでした。")
        if st in ("COMPLETE", "ERROR") or st.startswith("CANCEL"):
            break
        time.sleep(10)
    done.set()
    got = os.path.join(out_dir, "_kaggle")
    for i in range(4):   # 結果の受け取り（失敗したら間をあけてやり直す）
        try:
            if kaggle("kernels", "output", ref, "-p", got, "-o", timeout=900)[0] == 0:
                break
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10 * (i + 1))
    results = []
    for i in range(1, len(jobs) + 1):
        d = os.path.join(got, f"case{i}")
        fs = {os.path.basename(f): open(f, "rb").read() for f in glob.glob(d + "/*") if os.path.isfile(f)}
        results.append(fs if fs else RuntimeError("結果がありません"))
    if st != "COMPLETE" or not any(isinstance(r, dict) for r in results):
        logs = "".join(open(f, errors="replace").read()[-1500:] for f in sorted(glob.glob(got + "/case*/log.txt")))
        why = {"ERROR": "エラーで止まりました", "COMPLETE": "結果を受け取れませんでした"}.get(st, "Kaggle 側で止められました")
        if st != "COMPLETE":
            kaggle("kernels", "delete", ref, "-y")
        fail(f"Kaggle: {why}。\n" + ("\n".join(err) or logs))
    files = results[0] if len(jobs) == 1 else merge(results, jobs[0]["mode"])
    for name, data in files.items():
        open(os.path.join(out_dir, name if name == "log.txt" else os.path.join("outputs", name)), "wb").write(data)
        say("保存:", name)
    open(os.path.join(out_dir, "done"), "w").write("ok")   # 消した後に止まると受け取り直せないので、先に印を付ける
    kaggle("kernels", "delete", ref, "-y")


if __name__ == "__main__":
    if "--cancel" in sys.argv:
        forget(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], dry="--dry" in sys.argv)
