"""サーバーに置いて、ユーザー本人だけがスマホなどから使うための決まり（2026-12-28 ユーザー「サーバーでも自分が使えるようにする」）

環境変数で切り替える。何も決めていなければ（Mac で使うとき）、今までと何も変わらない。
  MG_PASSWORD … 合言葉。決めてあると、合言葉のない呼び出しを全部断る。コードや GitHub には書かない（サーバーの秘密の設定欄に入れる）
  MG_ORIGIN   … 画面を置いている所（例 https://tapiloveneko.github.io）。ここからの呼び出しだけをブラウザに許す
  MG_HOST / MG_PORT … 受け付ける場所（初期値 127.0.0.1 / 8765）
"""
import hashlib
import hmac
import os
import time
from urllib.parse import unquote

PASSWORD = os.environ.get("MG_PASSWORD", "")
ORIGIN = os.environ.get("MG_ORIGIN", "").rstrip("/")
HOST = os.environ.get("MG_HOST", "127.0.0.1")
PORT = int(os.environ.get("MG_PORT", "8765"))
MISS_MAX, MISS_SEC = 10, 600   # 合言葉の間違いが 10 分に 10 回を超えたら、10 分間は正しくても受け付けない（総当たりを防ぐ）
_miss = []


def _same(a, b):
    return hmac.compare_digest(hashlib.sha256(a.encode()).digest(), hashlib.sha256(b.encode()).digest())


def check(auth):
    """(通してよいか, 断る理由, HTTP の番号)"""
    now = time.time()
    _miss[:] = [t for t in _miss if now - t < MISS_SEC]
    if len(_miss) >= MISS_MAX:
        return False, "合言葉の間違いが続いたので、しばらく受け付けません。10 分ほど待ってください", 429
    given = unquote(auth[7:]) if auth.startswith("Bearer ") else ""   # 画面は日本語の合言葉も送れるように % の形にして送る
    if given and _same(given, PASSWORD):
        return True, "", 200
    if given:
        _miss.append(now)
    return False, "合言葉が違います" if given else "合言葉を入れてください", 401


def install(api):
    """FastAPI のアプリに、合言葉の確認と、画面を置いている所からの呼び出しの許可を付ける"""
    if ORIGIN and not PASSWORD:
        raise SystemExit("MG_ORIGIN を決めるときは、MG_PASSWORD（合言葉）も決めてください")
    if HOST != "127.0.0.1" and not PASSWORD:
        raise SystemExit("ほかの機械から受け付けるときは、MG_PASSWORD（合言葉）を決めてください")
    if PASSWORD:
        from fastapi.responses import JSONResponse

        @api.middleware("http")
        async def guard(request, call_next):
            ok, why, code = check(request.headers.get("authorization", ""))
            return await call_next(request) if ok else JSONResponse(status_code=code, content={"error": why, "need_password": True})
    if ORIGIN:   # あとから付けたものが外側になるので、断るときの返事にも許可の印が付く
        from fastapi.middleware.cors import CORSMiddleware
        api.add_middleware(CORSMiddleware, allow_origins=[ORIGIN], allow_methods=["*"], allow_headers=["*"], max_age=86400)
