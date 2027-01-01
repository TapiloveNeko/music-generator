"""重い処理（曲の分離・キーの判定・参考曲の分析・動画）を 1 つずつ動かすための順番待ち（2026-12-28）

無料のサーバーは CPU 2 つなので、曲分離AI と曲生成アプリの重い処理が重なると、どちらも進まなくなる。
環境変数 MG_HEAVY_LOCK に同じファイルを決めた 2 つのアプリの間で、1 つずつ動かす。決めていなければ（Mac では）何もしない。
曲分離AI の側では、サーバーの起動口（server/space.py）がこのファイルを使う。曲分離AI のファイルは書き換えない（2027-01-01）。
"""
import contextlib
import fcntl
import os
import time

PATH = os.environ.get("MG_HEAVY_LOCK", "")


@contextlib.contextmanager
def turn(check=lambda: None, waiting=lambda: None):
    """順番が来るまで待つ。check: 待っている間に毎回呼ぶ（キャンセルなら例外を出す）。waiting: 待つことになったときに 1 回呼ぶ"""
    if not PATH:
        yield
        return
    with open(PATH, "a") as f:
        told = False
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not told:
                    told = True
                    waiting()
                check()
                time.sleep(0.5)
        yield   # ファイルを閉じると、順番を次に渡す（処理が途中で落ちても、必ず渡る）
