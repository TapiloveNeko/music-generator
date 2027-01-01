"""できた曲をサーバー側に残す（2026-12-28 ユーザー「スマホから、自分だけが使えるように」）

Mac では使わない（曲は今までどおりブラウザに保存する）。環境変数 MG_STORE（置き場所のフォルダ）を決めたときだけ動く。
  MG_STORE_REPO … Hugging Face の非公開の保存場所（データセット）の名前。無料のサーバーのディスクは起動し直すと消えるので、
                  変わったぶんをここへ送り、起動したときに取り戻す。鍵は環境変数 HF_TOKEN（コードには書かない）
settings/ は設定・試した結果の記録・作っている途中の状態、work/ は作っている途中の曲（起動し直しても続きから受け取るため）。
runs/<回の id>.json が 1 回ごとの情報、audio/<回の id>/<ファイル名> が曲の音。画面の IndexedDB と同じ分け方。
"""
import json
import os
import threading
import time

ROOT = os.environ.get("MG_STORE", "")
REPO = os.environ.get("MG_STORE_REPO", "")
WAIT = 5              # 続けて変わる分をまとめて送るために待つ秒数
SCAN = 10             # settings/ と work/ の変わったものを探す間隔（秒）
SLOW = {"settings/state.json": 60}   # 作っている間ずっと変わるもの。送る回数を減らす
_lock = threading.RLock()
_dirty = {}           # まだ送っていないファイル（変わるたびに番号を増やす。送っている間に変わったものを取りこぼさないため）
_seq = 0
_wake = threading.Event()
_send = threading.Lock()
ready = False         # 起動のときの取り戻しが終わったか。終わるまでは読み書きさせない（空の一覧を「曲が消えた」と見せない）
problem = ""


def place(kind, name, default):
    """設定などの置き場所。サーバーでは起動し直しても残る所、Mac では今までの場所"""
    if not ROOT:
        return default
    p = os.path.join(ROOT, kind, name) if name else os.path.join(ROOT, kind)
    os.makedirs(os.path.dirname(p) if name else p, exist_ok=True)
    return p


def when_ready(work):
    """保存したものを取り戻してから work を動かす（Mac ではすぐ動かす）"""
    if not ROOT:
        work()
        return

    def run():
        while not ready:
            time.sleep(0.5)
        work()
    threading.Thread(target=run, daemon=True).start()


def _seen():
    """settings/ と work/ にあるファイル {場所: 変わった時刻と大きさ}。書きかけ・取り直せるもの（結果の受け取り先・ログ）は送らない"""
    out = {}
    for kind in ("settings", "work"):
        for d, dirs, names in os.walk(os.path.join(ROOT, kind)):
            dirs[:] = [x for x in dirs if x not in ("outputs", "_kaggle")]
            for n in names:
                if n.endswith((".tmp", ".part", ".log")):
                    continue
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out[os.path.relpath(p, ROOT)] = (st.st_mtime_ns, st.st_size)
    return out


def _scan(old, sent):
    """変わったもの・消えたものに印を付ける"""
    new, now = _seen(), time.time()
    for rel in set(old) | set(new):
        if old.get(rel) == new.get(rel):
            continue
        if rel in new and now - sent.get(rel, 0) < SLOW.get(rel, 0):
            new[rel] = old.get(rel)   # まだ送らない。次に見たときも「変わった」と分かるように、前の印のままにする
            continue
        sent[rel] = now
        with _lock:
            _mark(os.path.join(os.path.realpath(ROOT), rel))
    return {k: v for k, v in new.items() if v}


def _watch():
    old, sent = _seen(), {}
    while True:
        time.sleep(SCAN)
        try:
            old = _scan(old, sent)
        except Exception as e:  # noqa: BLE001
            print("設定の変化を調べられませんでした:", e, flush=True)


def path(kind, *parts):
    """置き場所の中のパスだけを許す（外に出ようとしたら None）"""
    base = os.path.realpath(os.path.join(ROOT, kind))
    p = os.path.realpath(os.path.join(base, *parts))
    return p if p.startswith(base + os.sep) else None


def _mark(p):
    global _seq
    if REPO:
        _seq += 1
        _dirty[os.path.relpath(p, os.path.realpath(ROOT))] = _seq
        _wake.set()


def write(p, data):
    with _lock:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)   # 書いている途中で止まっても、前の中身が残る
        _mark(p)


def delete(p):
    with _lock:
        if os.path.exists(p):
            os.remove(p)
            _mark(p)


def all_runs():
    d = os.path.join(ROOT, "runs")
    with _lock:
        return [json.load(open(os.path.join(d, n), encoding="utf-8")) for n in sorted(os.listdir(d)) if n.endswith(".json")]


def _api():
    from huggingface_hub import HfApi
    return HfApi()


def push():
    """変わったぶんを 1 回にまとめて送る。送れたものだけを「送っていない」から外す"""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    with _send:
        with _lock:
            todo = dict(_dirty)
            ops = []
            for rel in todo:
                p = os.path.join(ROOT, rel)
                if os.path.exists(p):
                    # 音はパスで渡す（書き換わることはない）。情報は送っている間に変わりうるので、今の中身を渡す
                    ops.append(CommitOperationAdd(rel, p if rel.startswith("audio") else open(p, "rb").read()))
                else:
                    ops.append(CommitOperationDelete(rel))
        if not ops:
            return
        api = _api()
        gone = [o.path_in_repo for o in ops if isinstance(o, CommitOperationDelete)]
        if gone:   # 送る前に消した曲は向こうにないので、消す指示から外す（あると全体が断られる）
            there = {i.path for i in api.get_paths_info(REPO, gone, repo_type="dataset")}
            ops = [o for o in ops if not isinstance(o, CommitOperationDelete) or o.path_in_repo in there]
        if ops:
            api.create_commit(REPO, ops, commit_message="曲の保存", repo_type="dataset")
        with _lock:
            for rel, n in todo.items():
                if _dirty.get(rel) == n:
                    del _dirty[rel]


def _loop():
    global problem
    while True:
        _wake.wait()
        time.sleep(WAIT)
        _wake.clear()
        try:
            push()
            problem = ""
        except Exception as e:  # noqa: BLE001  つながらない・混んでいるなど。1 分後に送り直す
            problem = f"曲を保存場所へ送れていません（自動で送り直します）: {type(e).__name__}"
            print(problem, e, flush=True)
            time.sleep(60)
            _wake.set()


def _restore():
    global ready, problem
    while not ready:
        try:
            if REPO:
                from huggingface_hub import snapshot_download
                snapshot_download(REPO, repo_type="dataset", local_dir=ROOT, allow_patterns=["runs/**", "audio/**", "settings/**", "work/**"])
                threading.Thread(target=_watch, daemon=True).start()
            ready, problem = True, ""
        except Exception as e:  # noqa: BLE001
            problem = f"保存した曲を取り戻せていません（自動でやり直します）: {type(e).__name__}"
            print(problem, e, flush=True)
            time.sleep(20)
    if REPO:
        _loop()


def install(api):
    if not ROOT:
        return
    from fastapi import Request
    from fastapi.responses import FileResponse, JSONResponse
    for k in ("runs", "audio", "settings", "work"):
        os.makedirs(os.path.join(ROOT, k), exist_ok=True)
    threading.Thread(target=_restore, daemon=True).start()

    def bad(code, msg):
        return JSONResponse(status_code=code, content={"error": msg})

    @api.middleware("http")
    async def wait_restore(request, call_next):
        # 取り戻し終わる前に設定を変えたり曲を作り始めたりすると、取り戻したものと混ざるので待たせる
        if not ready and request.method not in ("GET", "HEAD", "OPTIONS"):
            return bad(503, problem or "保存した曲を取り戻しています。少し待ってください")
        return await call_next(request)

    def where(kind, name):
        if not ready:
            return None, bad(503, problem or "保存した曲を取り戻しています。少し待ってください")
        p = path(kind, name)
        return p, None if p else bad(400, "名前が違います")

    @api.get("/store/runs")
    def runs():
        return all_runs() if ready else bad(503, problem or "保存した曲を取り戻しています。少し待ってください")

    @api.get("/store/state")
    def state():
        return {"ready": ready, "waiting": len(_dirty), "problem": problem}

    @api.put("/store/run/{rid}")
    async def put_run(rid: str, request: Request):
        p, e = where("runs", rid + ".json")
        if e:
            return e
        data = await request.body()
        try:
            if json.loads(data)["id"] != rid:
                raise ValueError
        except Exception:  # noqa: BLE001
            return bad(400, "曲の情報の形が違います")
        write(p, data)
        return {"ok": True}

    @api.delete("/store/run/{rid}")
    def del_run(rid: str):
        p, e = where("runs", rid + ".json")
        if e:
            return e
        delete(p)
        return {"ok": True}

    @api.get("/store/audio/{key:path}")
    def get_audio(key: str):
        p, e = where("audio", key)
        if e:
            return e
        if not os.path.isfile(p):
            return bad(404, "曲の音がありません")
        ext = p.rsplit(".", 1)[-1].lower()
        return FileResponse(p, media_type={"mp3": "audio/mpeg", "flac": "audio/flac"}.get(ext, "audio/wav"))

    @api.put("/store/audio/{key:path}")
    async def put_audio(key: str, request: Request):
        p, e = where("audio", key)
        if e:
            return e
        data = await request.body()
        if not data:
            return bad(400, "音のデータが空です")
        write(p, data)
        return {"ok": True}

    @api.delete("/store/audio/{key:path}")
    def del_audio(key: str):
        p, e = where("audio", key)
        if e:
            return e
        delete(p)
        return {"ok": True}

    @api.on_event("shutdown")
    def last():   # サーバーが止まる前に、残りを送る
        if REPO and _dirty:
            try:
                push()
            except Exception as e:  # noqa: BLE001
                print("止まる前に送れませんでした:", e, flush=True)
