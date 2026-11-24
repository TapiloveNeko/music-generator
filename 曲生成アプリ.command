#!/bin/zsh
# ダブルクリックで曲生成アプリを起動する
cd "$(dirname "$0")"
exec ./.venv311/bin/python app/server.py
