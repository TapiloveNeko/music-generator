#!/bin/sh
# サーバーで曲生成アプリを動かす。落ちたら 5 秒後に起動し直す。server/make_space.py が作る Dockerfile の CMD から、裏で呼ぶ。Mac では使わない
# 鍵は Hugging Face の秘密の設定欄（環境変数）から受け取る。中身は画面にも記録にも出さない
cd "$(dirname "$0")/.."
if [ -z "$MG_PASSWORD" ]; then echo "合言葉（MG_PASSWORD）がないので、曲生成アプリは動かしません"; exit 0; fi
umask 077
mkdir -p "$HOME" "$MG_STORE"
if [ -n "$KAGGLE_JSON" ]; then mkdir -p "$HOME/.kaggle"; printf '%s' "$KAGGLE_JSON" > "$HOME/.kaggle/kaggle.json"; fi
if [ -n "$GEMINI_KEY_JSON" ]; then printf '%s' "$GEMINI_KEY_JSON" > app/gemini_key.json; fi
while true; do
  MG_NO_BROWSER=1 .venv-server/bin/python app/server.py
  echo "曲生成アプリが止まりました。5 秒後に起動し直します"
  sleep 5
done
