"""曲分離AI と同じサーバーで曲生成アプリを動かすときの起動口（2027-01-01。Mac では使わない）

曲分離AI のファイルは書き換えない（ユーザーの指定）。読み込んでから、サーバーの中だけで 2 つを足す:
  1. /generator/… への呼び出しを曲生成アプリに渡す（gateway.py）
  2. 曲の分離を始める前に、曲生成アプリの重い処理が終わるのを待つ（app/heavy.py）
起動: gunicorn --pythonpath generator/server … space:app（曲分離AI の app フォルダがある場所で動かす）
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
sys.path.append(os.path.join(HERE, "..", "app"))   # heavy.py
import gateway  # noqa: E402
import heavy  # noqa: E402
from app import main  # noqa: E402  曲分離AI

separate = main.demucs_separation


def queued(audio_data, job_id, original_ext):
    def check():
        if main.cancel_events[job_id].is_set():
            raise main.JobCancelled()
    try:
        with heavy.turn(check):
            separate(audio_data, job_id, original_ext)
    except main.JobCancelled:   # 順番待ちの間のキャンセル（分離を始めたあとのキャンセルは、曲分離AI が片付ける）
        main.cancel_events.pop(job_id, None)
        main.processing_status.pop(job_id, None)


main.demucs_separation = queued   # 曲分離AI は、始めるたびにこの名前を引く
app = main.app
gateway.install(app)
