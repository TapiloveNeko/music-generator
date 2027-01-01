"""サーバーに上げる Dockerfile を作る。曲分離AI の Dockerfile を読み、曲生成アプリの分を足したものを書き出す（2027-01-01。曲分離AI のファイルは書き換えない）

使い方: python server/make_space.py 曲生成アプリの版の番号（GitHub のコミット） 書き出す場所
読むのは、曲分離AI のコミット済みの版（作業中の変更は入れない）。曲分離AI の Dockerfile の形が変わって足す場所が分からなければ、作らずに止まる。
"""
import os
import re
import subprocess
import sys

SEP = os.path.expanduser("~/Downloads/music-separator")
COPY = "# アプリケーションコードをコピー\n"
CMD = re.compile(r'^CMD \["gunicorn", "-k", "uvicorn\.workers\.UvicornWorker", "app\.main:app", "--bind", "0\.0\.0\.0:7860", "--timeout", "0"\]$', re.M)
ADD = '''# 曲生成アプリ（別のプログラム https://github.com/TapiloveNeko/music-generator）。この部分は music-generator/server/make_space.py が足した
# procps・fonts-noto-cjk・nodejs・npm: 受け取り係の確認・歌詞の動画の日本語・相談する AI
RUN apt-get update && apt-get install -y procps fonts-noto-cjk nodejs npm && rm -rf /var/lib/apt/lists/* \\
    && pip install --no-cache-dir httpx==0.27.2
ENV MG_MODEL_DIR=/models/separator
RUN npm install -g @anthropic-ai/claude-code @openai/codex \\
    && git clone https://github.com/TapiloveNeko/music-generator.git generator && git -C generator checkout @COMMIT@ \\
    && sh generator/server/install.sh && chmod -R a+rwX /models generator/app generator/worker
ENV MG_SEPARATOR_PY=/usr/local/bin/python MG_SEPARATOR_APP=/app/app MG_STORE=/tmp/mg-store MG_HEAVY_LOCK=/tmp/heavy.lock \\
    MG_ORIGIN=https://tapiloveneko.github.io GENERATOR_URL=http://127.0.0.1:8765

'''
RUN = 'CMD ["sh", "-c", "HOME=/tmp/home sh generator/server/start.sh & exec gunicorn --pythonpath generator/server -k uvicorn.workers.UvicornWorker space:app --bind 0.0.0.0:7860 --timeout 0"]'


def build(src, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        sys.exit("曲生成アプリの版の番号（40 文字）を渡してください")
    if src.count(COPY) != 1 or len(CMD.findall(src)) != 1:
        sys.exit("曲分離AI の Dockerfile の形が変わっていて、足す場所が分かりません")
    return CMD.sub(lambda m: RUN, src.replace(COPY, ADD.replace("@COMMIT@", commit) + COPY))


if __name__ == "__main__":
    src = subprocess.run(["git", "-C", SEP, "show", "HEAD:backend/Dockerfile"], capture_output=True, text=True, check=True).stdout
    open(sys.argv[2], "w").write(build(src, sys.argv[1]))
    print("書き出しました:", sys.argv[2])
