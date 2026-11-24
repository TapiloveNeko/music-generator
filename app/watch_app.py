# 曲生成アプリの見張り（Claude が使う）。見つけたことを 1 行ずつ画面に出し、_logs/watch_app.log にも残す。
# 1 秒ごと: サーバーが応えるか、作曲・修正の段階が変わったか・終わったか、サーバーの記録に失敗やエラーが出たか
# 1 分ごと: 固まっていないか（作曲・修正が同じ段階のまま長すぎる）
import json, os, socket, sys, time, urllib.request

APP = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(APP, "_logs", "watch_app.log")
SERVER_LOG = sys.argv[1] if len(sys.argv) > 1 else None   # サーバーの画面の出力を書いているファイル（あれば）
STUCK_MIN = {"Modal で生成中": 25}   # この段階がこれより長ければ固まっている可能性（分）。ほかの段階は 10 分


def emit(msg):
    line = time.strftime("%m/%d %H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "a").write(line + "\n")


def status():
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8765/status", timeout=5))
    except Exception:
        return None


emit("見張りを始めました")
pos = os.path.getsize(SERVER_LOG) if SERVER_LOG and os.path.exists(SERVER_LOG) else 0
last, since, down, last_warn = None, time.time(), False, 0
while True:
    s = status()
    if s is None:
        if not down:
            emit("サーバーが応えません（アプリが止まっている可能性）")
        down = True
    else:
        if down:
            emit("サーバーが応えるようになりました")
        down = False
        cur = (s.get("running"), s.get("phase"), s.get("folder"))
        if cur != last:
            if last is not None:
                emit(f"段階: {'動作中' if s.get('running') else '待機'} / {s.get('phase')} / {s.get('folder')}"
                     + (f" / {str(s.get('detail'))[:200]}" if s.get("phase") == "失敗" else ""))
            last, since = cur, time.time()
        elif s.get("running"):
            lim = STUCK_MIN.get(s.get("phase"), 10) * 60
            if time.time() - since > lim and time.time() - last_warn > 600:
                last_warn = time.time()
                emit(f"固まっている可能性: 「{s.get('phase')}」のまま {int((time.time() - since) / 60)} 分 / {s.get('folder')}")
    if SERVER_LOG and os.path.exists(SERVER_LOG):
        if os.path.getsize(SERVER_LOG) < pos:
            pos = 0   # サーバーを起動し直して、記録が新しくなった
        with open(SERVER_LOG, errors="replace") as f:
            f.seek(pos)
            new = f.read()
            pos = f.tell()
        for l in new.splitlines():
            if any(k in l for k in ("失敗", "Error", "Traceback", "エラー", "動画: できた")):
                emit("サーバーの記録: " + l.strip()[:300])
    time.sleep(1)
