"""曲生成アプリ（別のプログラム）への入口。/generator/… に来た呼び出しを、同じサーバーの中で動く曲生成アプリに渡す（2026-12-28）

無料のサーバーは外から入れる口が 1 つ（7860）しかないため。server/space.py から使う。環境変数 GENERATOR_URL（例 http://127.0.0.1:8765）を決めたときだけ動く。
合言葉の確認は曲生成アプリ側（music-generator の app/online.py）がする。ここは中身を見ずに渡すだけ。
"""
import os

URL = os.environ.get("GENERATOR_URL", "").rstrip("/")
# つなぎ方の見出しと、こちら側（曲分離AI の main.py）が付け直す CORS の見出しは渡さない
SKIP = {"host", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization", "proxy-authenticate"}


def install(app):
  if not URL:
    return
  import httpx
  from fastapi import Request
  from fastapi.responses import JSONResponse, StreamingResponse
  from starlette.background import BackgroundTask
  client = httpx.AsyncClient(base_url=URL, timeout=httpx.Timeout(None, connect=10), limits=httpx.Limits(max_connections=100))

  @app.api_route("/generator/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD"])
  async def generator(path: str, request: Request):
    raw = request.scope.get("raw_path", b"").split(b"?")[0]
    raw = raw[len(b"/generator"):] or b"/"   # 日本語や / を含む名前を、% の形のまま渡す
    head = [(k, v) for k, v in request.headers.raw if k.decode("latin-1").lower() not in SKIP]
    req = client.build_request(request.method, httpx.URL(URL + raw.decode("latin-1") + ("?" + request.url.query if request.url.query else "")), headers=head,
                               content=request.stream() if request.method in ("POST", "PUT", "DELETE") else None)
    try:
      res = await client.send(req, stream=True)
    except httpx.TransportError:
      return JSONResponse(status_code=503, content={"error": "曲生成アプリを準備しています。少し待ってから、もう一度お試しください"})
    out = StreamingResponse(res.aiter_raw(), status_code=res.status_code, background=BackgroundTask(res.aclose))
    out.raw_headers = [(k.lower(), v) for k, v in res.headers.raw
                       if k.decode("latin-1").lower() not in SKIP and not k.lower().startswith(b"access-control-")]
    return out
