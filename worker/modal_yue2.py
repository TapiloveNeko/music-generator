"""Modal で YuE2 を動かす（曲を作る・修正する）。中身は yue2_job.py

使い方: python modal_yue2.py job.json 出力フォルダ
  - job.json の書き方は yue2_job.py と同じ（mode: generate / edit）
  - 出力フォルダに、できた曲（mp3）・曲ごとの情報（json）・log.txt を書く
  - Ctrl+C（またはプロセスを止める）と、Modal 側の処理も止まる

Modal の準備:
  - インストール済みの状態（イメージ）は Modal が保存するので、2回目からはインストールしない
  - YuE2 と Qwen のファイルは、Modal の保存場所（Volume「music-gen-models」）に置き、2回目からはダウンロードしない
"""
import json
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
WHEEL = "https://huggingface.co/m-a-p/YuE2-3B/resolve/main/yue2_infer-0.1.5-py3-none-any.whl"
FILES = ["check_song.py", "vocal_check.py", "keyjudge.py", "key_analysis.py", "fastviterbi.py", "sections.py", "lyricmora.py", "abc_tools.py", "abc_edit.py", "abc_chords.py", "section_keys.py", "speed_frame.py", "pitch_range.py", "why.py", "bgm_score.py", "llm.py", "align.py", "yue2_job.py",
         "yomi.py", "yomi_jmdict.tsv.gz", "yomi_jmdict_LICENSE.txt", "rmvpe.py", "vocal_pitch.py"]
GPU = os.environ.get("MODAL_GPU", "L40S")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(WHEEL, "essentia==2.1b6.dev1389", "demucs==4.1.0", "torchaudio==2.10.0", "bitsandbytes", "stable-ts==2.19.1", "openai-whisper==20250625", "librosa==0.11.0")
    # 声の判定に使う Demucs のモデルも、イメージに入れておく
    .run_commands("python -c \"from demucs.pretrained import get_model; get_model('htdemucs'); get_model('htdemucs_6s')\"")
    # 歌声だけのキーの判定に使う、歌声の高さを読むモデル（RMVPE）もイメージに入れておく
    .run_commands("python -c \"from huggingface_hub import hf_hub_download; hf_hub_download('lj1995/VoiceConversionWebUI', 'rmvpe.pt')\"")
    # 曲の構成の推定で、A・B メロの境目を休符と小節の頭の前の弱起で決めるための、拍と小節の頭を取るモデル（beat_this。2026-12-12）
    .pip_install("beat_this @ https://github.com/CPJKU/beat_this/archive/main.zip")
    .run_commands("python -c \"from beat_this.inference import load_checkpoint; load_checkpoint('final0')\"")
)
for f in FILES:
    image = image.add_local_file(os.path.join(HERE, f), f"/root/ace/{f}")
image = image.add_local_file(os.path.join(HERE, "..", "app", "sing_speed.py"), "/root/ace/sing_speed.py")   # 歌詞の音の数え方（speed_frame.py が使う）

models = modal.Volume.from_name("music-gen-models", create_if_missing=True)
app = modal.App("music-generator-yue2", image=image)


# scaledown_window=2: 処理が終わったあと、GPU を待たせておく時間を最短（2 秒）にする。Modal の標準は 60 秒で、その待ち時間も料金がかかる。
# 1 回の修正で呼ぶのは 1 回だけなので、待たせておいても使い回すことはない（2026-11-28 ユーザー「重複して消費してたら大損」）
@app.function(gpu=GPU, timeout=12 * 3600, volumes={"/models": models}, scaledown_window=2)
def run(job: dict) -> dict:
    import glob
    import subprocess
    import time
    os.makedirs("/root/out", exist_ok=True)
    json.dump(job, open("/root/job.json", "w"), ensure_ascii=False)
    env = dict(os.environ, OUT="/root/out", JOB="/root/job.json", MPLBACKEND="Agg",
               PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/ace",
               HF_HOME="/models/huggingface", EST_SEC="300")
    t = time.time()
    # 1 行ずつ受け取り、生成中の画面に出す経過（【経過】の行）はすぐ流す。全部の行はこれまでどおり最後に log.txt で返す
    # （2026-12-02 ユーザー「今何曲目を作っていて、何が理由で失敗したかをリアルタイムで表示して」）
    p = subprocess.Popen([sys.executable, "-u", "/root/ace/yue2_job.py"], cwd="/root/ace", env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if line.startswith("【経過】"):
            print(line.rstrip("\n"), flush=True)
    p.wait()
    log = "".join(lines) + f"\n終了コード {p.returncode} / 全体 {time.time() - t:.0f}秒\n"
    models.commit()   # ダウンロードした AI のファイルを保存して、次回から使い回す
    files = {os.path.basename(f): open(f, "rb").read() for f in glob.glob("/root/out/*")}
    files["log.txt"] = log.encode()
    return files


def split_cases(job):
    """作る案（新しく作る・作り直す。作り直しは 2026-12-28 から）が 2 つ以上なら、1 案ずつの依頼に分ける（2026-12-02 ユーザー「複数案のときは同時並行にして」）。
    案ごとに GPU を 1 台ずつ使い、同時に作る。作り直しは、それぞれの GPU の中で行う"""
    n = int(job.get("n_songs", 1))
    if job.get("mode") not in ("generate", "edit") or n <= 1:
        return [job]
    jobs = []
    for i in range(n):
        j = dict(job, n_songs=1, case_index=i + 1, case_total=n)
        if job.get("lyrics_list"):
            j["lyrics_list"] = [job["lyrics_list"][min(i, len(job["lyrics_list"]) - 1)]]
        jobs.append(j)
    return jobs


def lost(f):
    """結果を書かずに止まった案の理由"""
    from why import crash_reason, plain
    return crash_reason(f.get("log.txt", b"").decode(errors="replace")) if isinstance(f, dict) else plain(type(f).__name__, str(f))


def merge_edit(results):
    """作り直しの、案ごとの結果を 1 つにまとめる。曲のファイル（edit_try1 など）は案ごとに同じ名前なので、案の番号を付ける。
    edit_result.json の cases に案ごとの結果を並べる"""
    files, logs, cases = {}, [], []
    for k, f in enumerate(results, 1):
        r = None
        if isinstance(f, dict):
            logs.append(f"===== {k}案目 =====\n".encode() + f.get("log.txt", b""))
            new = lambda x: f"edit_try_case{k}_" + x[len("edit_try"):].lstrip("_")
            for name, data in f.items():
                if name.startswith("edit_try"):
                    files[new(name)] = data
            if "edit_result.json" in f:
                r = json.loads(f["edit_result.json"])
                if str(r.get("name") or "").startswith("edit_try"):
                    r["name"] = new(r["name"])
        else:
            logs.append(f"===== {k}案目 =====\n途中で止まりました: {f!r}\n".encode())
        cases.append(dict(r or {"ok": False, "reason": lost(f)}, case=k))
    first = next((c for c in cases if c.get("ops")), {})
    files["edit_result.json"] = json.dumps({"ok": any(c.get("ok") for c in cases), "ops": first.get("ops", []), "summary": first.get("summary", ""), "cases": cases},
                                           ensure_ascii=False, indent=1).encode()
    files["log.txt"] = b"\n".join(logs)
    return files


def merge(results, mode="generate"):
    """案ごとの結果を 1 つにまとめる。曲のファイルは案の番号付き（song2_try1 など）なので重ならない。
    結果の一覧（results.json・generate_result.json）はつなげ、log.txt は案ごとに区切って並べる"""
    if mode == "edit":
        return merge_edit(results)
    files, logs, res_all, judge_fails, range_fail, case_fails = {}, [], [], [], 0, []
    for k, f in enumerate(results, 1):
        if not isinstance(f, dict):   # その案の GPU が途中で止まった
            logs.append(f"===== {k}案目 =====\n途中で止まりました: {f!r}\n".encode())
            judge_fails.append(f"{k}案目: {lost(f)}")
            case_fails.append(judge_fails[-1])
            continue
        if "generate_result.json" not in f:
            case_fails.append(f"{k}案目: {lost(f)}")
        for name, data in f.items():
            if name == "log.txt":
                logs.append(f"===== {k}案目 =====\n".encode() + data)
            elif name == "results.json":
                res_all += json.loads(data)
            elif name == "generate_result.json":
                g = json.loads(data)
                judge_fails += g.get("judge_fails") or []
                range_fail += g.get("range_failures") or 0
                case_fails += g.get("case_fails") or []
            else:
                files[name] = data
    files["results.json"] = json.dumps(res_all, ensure_ascii=False, indent=1).encode()
    files["generate_result.json"] = json.dumps({"range_failures": range_fail, "judge_fails": judge_fails, "case_fails": case_fails}, ensure_ascii=False).encode()
    files["log.txt"] = b"\n".join(logs)
    return files


def main(job_path, out_dir):
    job = json.load(open(job_path))
    os.makedirs(os.path.join(out_dir, "outputs"), exist_ok=True)
    jobs = split_cases(job)
    remote = os.path.join(out_dir, "remote.json")
    if os.environ.get("MG_STORE"):   # サーバーに置いたとき: サーバーが起動し直しても、続きから受け取れるように作る
        files = detached(job, jobs, remote)
    else:
        files = attached(job, jobs)
    for name, data in files.items():
        dst = os.path.join(out_dir, name if name == "log.txt" else os.path.join("outputs", name))
        open(dst, "wb").write(data)
        print("保存:", name, flush=True)
    open(os.path.join(out_dir, "done"), "w").write("ok")   # 最後まで受け取れた印（アプリが確かめる）


def detached(job, jobs, remote):
    """こちらが止まっても Modal の処理が続くように頼み、処理の番号を remote.json に残す。remote.json があれば、新しく頼まずに続きを受け取る"""
    def take(calls):
        got = []
        for c in calls:
            try:
                got.append(c.get())
            except Exception as e:  # noqa: BLE001  1 案が途中で止まっても、ほかの案の曲は受け取る
                if len(calls) == 1:
                    raise
                got.append(e)
        return got[0] if len(got) == 1 else merge(got, job["mode"])
    calls = []
    try:
        if os.path.exists(remote):
            print("前に頼んだ処理の続きを受け取ります", flush=True)
            calls = [modal.FunctionCall.from_id(i) for i in json.load(open(remote))["calls"]]
            return take(calls)
        with modal.enable_output(), app.run(detach=True):
            for j in jobs:
                calls.append(run.spawn(j))
            with open(remote + ".tmp", "w") as f:
                json.dump({"calls": [c.object_id for c in calls]}, f)
            os.replace(remote + ".tmp", remote)
            return take(calls)
    except KeyboardInterrupt:   # 画面の「キャンセル」。頼んだ処理を止める（止めないと料金がかかり続ける）
        for c in calls:
            c.cancel(terminate_containers=True)
        raise


def attached(job, jobs):
    with modal.enable_output(), app.run():
        if len(jobs) == 1:
            files = run.remote(jobs[0])
        else:
            # 案の数だけ GPU を同時に使う。1 案が途中で止まっても、ほかの案の曲は受け取る
            files = merge(list(run.map(jobs, order_outputs=True, return_exceptions=True)), job["mode"])
    return files


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
