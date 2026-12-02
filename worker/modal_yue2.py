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
FILES = ["check_song.py", "vocal_check.py", "abc_tools.py", "abc_edit.py", "abc_chords.py", "llm.py", "align.py", "yue2_job.py",
         "yomi.py", "yomi_jmdict.tsv.gz", "yomi_jmdict_LICENSE.txt"]
GPU = os.environ.get("MODAL_GPU", "L40S")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(WHEEL, "essentia==2.1b6.dev1389", "demucs==4.1.0", "torchaudio==2.10.0", "bitsandbytes", "stable-ts==2.19.1", "openai-whisper==20250625", "librosa==0.11.0")
    # 声の判定に使う Demucs のモデルも、イメージに入れておく
    .run_commands("python -c \"from demucs.pretrained import get_model; get_model('htdemucs')\"")
)
for f in FILES:
    image = image.add_local_file(os.path.join(HERE, f), f"/root/ace/{f}")

models = modal.Volume.from_name("music-gen-models", create_if_missing=True)
app = modal.App("music-gen-yue2", image=image)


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


def main(job_path, out_dir):
    job = json.load(open(job_path))
    os.makedirs(os.path.join(out_dir, "outputs"), exist_ok=True)
    with modal.enable_output(), app.run():
        files = run.remote(job)
    for name, data in files.items():
        dst = os.path.join(out_dir, name if name == "log.txt" else os.path.join("outputs", name))
        open(dst, "wb").write(data)
        print("保存:", name, flush=True)
    open(os.path.join(out_dir, "done"), "w").write("ok")   # 最後まで受け取れた印（アプリが確かめる）


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
