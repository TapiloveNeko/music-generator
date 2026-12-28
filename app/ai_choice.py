"""相談・歌詞・曲調の指示・タイトルを書く AI の切り替え（設定画面の「相談する AI」。2026-12-28 ユーザー）

- claude : この Mac の Claude Code（claude_bridge.py）
- chatgpt: この Mac の Codex（ChatGPT にログインしたもの）。API キーは使わない。枠は ChatGPT のプランの Codex の分
- gemini : Google AI Studio の API キー（無料枠）。キーは app/gemini_key.json（本人だけが読める設定）にだけ置く
- 選んだものは app/ai_choice.json に置く。上限に達しても、別の会社の AI に勝手に切り替えない（その場所に赤字で知らせる）
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

import llm_bridge
from llm_bridge import LLMError

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "ai_choice.json")
GEMINI_KEY = os.path.join(HERE, "gemini_key.json")
NAMES = {"claude": "Claude", "chatgpt": "ChatGPT", "gemini": "Gemini"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
TRY_MODELS = 4   # Gemini で、上限・混雑のときに試すモデルの数


def current():
    try:
        ai = json.load(open(FILE)).get("ai")
    except Exception:  # noqa: BLE001
        ai = None
    return ai if ai in NAMES else "claude"


def choose(ai):
    if ai not in NAMES:
        raise LLMError("選べない AI です")
    if ai == "gemini" and not gemini_key():
        raise LLMError("Gemini を使うには、API キーを入れてください")
    if ai == "chatgpt":
        chatgpt_ready()
    with open(FILE + ".tmp", "w") as f:
        json.dump({"ai": ai}, f)
    os.replace(FILE + ".tmp", FILE)


def status():
    k = gemini_key()
    return {"ai": current(), "name": NAMES[current()], "gemini_key": (k[:4] + "…" + k[-4:]) if len(k) > 12 else ""}


def _wait(work, cancelled, timeout, late):
    """work を裏で動かして待つ。キャンセルされたら、返事を待たずに終わる"""
    box = {}

    def run():
        try:
            box["out"] = work()
        except Exception as e:  # noqa: BLE001
            box["err"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    end = time.time() + timeout
    while th.is_alive():
        th.join(0.2)
        if cancelled():
            raise LLMError("キャンセルしました")
        if time.time() > end:
            raise LLMError(late)
    if "err" in box:
        raise box["err"]
    return box["out"]


def ask_json(ai, system, prompt, schema, timeout=300, effort="medium", cancelled=lambda: False, started=lambda p: None):
    """(schema に合う dict, 書いた AI の名前)。形が合わなければ、誤りを伝えて 1 回だけ書き直させる"""
    import jsonschema
    base = system + "\n\n返事は、次の JSON スキーマに合う JSON だけにしてください（説明の文章や ``` は付けない。使わない任意の項目は書かない。null も入れない）:\n" + \
        json.dumps(schema, ensure_ascii=False)
    name, note, bad = NAMES[ai], "", ""
    for _ in range(2):
        if ai == "gemini":
            text, model = _gemini(base, prompt + note, timeout, cancelled)
        else:
            text, model = _chatgpt(base, prompt + note, timeout, effort, cancelled, started)
        try:
            out = _drop_null(llm_bridge.extract_json(text))
            errs = [f"{'/'.join(map(str, e.path)) or '全体'}: {e.message[:200]}" for e in jsonschema.Draft202012Validator(schema).iter_errors(out)]
        except LLMError as e:
            errs = [str(e)[:300]]
        if not errs:
            return out, name + (f"（{model}）" if model else "")
        bad = errs[0]
        note = "\n\n前のあなたの返事は、決まった形に合っていませんでした。直して、JSON の全文を書き直してください:\n" + "\n".join("- " + e for e in errs[:8])
    raise LLMError(f"{name} の返事が決まった形になっていませんでした（2 回試しました）: {bad[:150]}")


def _drop_null(v):
    if isinstance(v, dict):
        return {k: _drop_null(x) for k, x in v.items() if x is not None}
    return [_drop_null(x) for x in v if x is not None] if isinstance(v, list) else v


# ---------------- ChatGPT（この Mac の Codex） ----------------
def codex():
    b = os.environ.get("CODEX_BIN") or shutil.which("codex") or os.path.expanduser("~/.local/bin/codex")
    return b if os.path.exists(b) else None


def chatgpt_ready():
    b = codex()
    if not b:
        raise LLMError("この Mac に Codex が見つからないため、ChatGPT を使えません")
    try:
        p = subprocess.run([b, "login", "status"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise LLMError("Codex が応答しないため、ChatGPT を使えません")
    if "ChatGPT" not in p.stdout + p.stderr:   # API キーでのログインは、API 料金がかかるので使わない
        raise LLMError("この Mac の Codex が ChatGPT にログインしていないため、使えません")


def _limit_text(s):
    m = re.search(r"try again (?:at|in) ([^\n\"]+?)\.?(?:\"|\n|$)", s)
    when = m.group(1).strip() if m else ""
    try:
        from datetime import datetime
        d = datetime.strptime(re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", when), "%b %d, %Y %I:%M %p")
        when = f"{d.year}年{d.month}月{d.day}日 {d.hour}:{d.minute:02d}"
    except ValueError:
        pass
    return "ChatGPT（Codex）の使用量の上限に達しました。" + (f"{when} に戻ります。" if when else "") + "右上の設定で、別の AI に切り替えられます"


def _chatgpt(system, prompt, timeout, effort, cancelled, started):
    chatgpt_ready()
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")}   # API 料金がかかる呼び方にしない
    with tempfile.TemporaryDirectory() as d:   # このフォルダの中身を読ませないよう、空のフォルダで動かす
        out = os.path.join(d, "answer.txt")
        cmd = [codex(), "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "-s", "read-only", "--disable", "shell_tool",
               "-c", f"model_reasoning_effort={effort}", "-o", out, "-"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=d, env=env)
        started(p)
        try:
            so, se = _wait(lambda: p.communicate(system + "\n\n" + prompt), cancelled, timeout, "ChatGPT の返事が時間内に来ませんでした")
        finally:
            if p.poll() is None:
                p.kill()
        log = se + "\n" + so
        text = open(out).read() if os.path.exists(out) else ""
    if cancelled():
        raise LLMError("キャンセルしました")
    if p.returncode or not text.strip():
        errs = [l for l in log.splitlines() if l.startswith("ERROR")] or [log.strip()[-200:]]   # 記録には送った文も入っているので、誤りの行だけを見る
        if re.search(r"usage limit|rate limit", errs[-1], re.I):
            raise LLMError(_limit_text(errs[-1]))
        raise LLMError("ChatGPT を呼び出せませんでした: " + errs[-1][:250])
    m = re.search(r"^model:\s*(\S+)", log, re.M)
    return text, m.group(1) if m else ""


# ---------------- Gemini（Google AI Studio の API キー） ----------------
def gemini_key():
    try:
        return json.load(open(GEMINI_KEY)).get("key") or ""
    except Exception:  # noqa: BLE001
        return ""


def _g(path, key, body=None, timeout=60):
    # キーはアドレスではなく見出しに入れる（エラーの文や記録に残らないように）
    return llm_bridge._http(GEMINI_URL + path, body, headers={"x-goog-api-key": key}, timeout=timeout)


def gemini_models(key):
    """文章を書けるモデルを、使う順に並べる: 版の新しい Flash → 版の新しい Flash-Lite（Pro は無料枠がないことが多いので使わない）"""
    got, page = [], ""
    while True:
        j = _g("/models?pageSize=1000" + (f"&pageToken={page}" if page else ""), key)
        got += j.get("models") or []
        page = j.get("nextPageToken")
        if not page:
            break
    c = []
    for m in got:
        mid = str(m.get("name", "")).removeprefix("models/")
        # 版の番号だけの正式なもの（試験版・画像・音声などは名前の後ろに言葉が付く）
        v = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?", mid)
        if v and "generateContent" in (m.get("supportedGenerationMethods") or []):
            c.append((bool(v.group(2)), -float(v.group(1)), mid))
    return [mid for *_, mid in sorted(c)]


def _code(e):
    m = re.search(r"（(\d{3})）", str(e))
    return int(m.group(1)) if m else 0


def _gemini_error(e):
    c, s = _code(e), str(e)
    if c in (401, 403) or "API key" in s or "API_KEY" in s:
        return "Gemini の API キーが使えませんでした。右上の設定で、キーを入れ直してください"
    if c == 429:
        return "Gemini の無料枠の上限に達しました。少し待つか（1 日の回数は毎日戻ります）、右上の設定で別の AI に切り替えてください"
    if c in (500, 502, 503, 504):
        return "Gemini が混み合っていて返事が来ませんでした。少し待ってから、もう一度お試しください"
    return s.replace("AI", "Gemini", 1)[:300]


def save_gemini(key):
    """キーが本当に使えるかを Google に確かめてから保存する（文章は書かせないので、回数は減らない）"""
    key = key.strip()
    if not re.fullmatch(r"[\x21-\x7e]{20,300}", key):
        raise LLMError("API キーの形ではありません。Google AI Studio で発行したキーを、そのまま貼ってください")
    try:
        models = gemini_models(key)
    except LLMError as e:
        raise LLMError("この API キーは使えませんでした。貼り間違いがないか確かめてください" if _code(e) in (400, 401, 403) else _gemini_error(e))
    if not models:
        raise LLMError("このキーで使える、文章を書くモデルが見つかりませんでした")
    fd = os.open(GEMINI_KEY, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"key": key}, f)


def clear_gemini():
    if os.path.exists(GEMINI_KEY):
        os.remove(GEMINI_KEY)
    if current() == "gemini":
        choose("claude")


def _gemini(system, prompt, timeout, cancelled):
    key = gemini_key()
    if not key:
        raise LLMError("Gemini の API キーが入っていません。右上の設定で入れてください")
    late = "Gemini の返事が時間内に来ませんでした"
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    try:
        models = _wait(lambda: gemini_models(key), cancelled, 90, late)
        err = None
        for m in models[:TRY_MODELS]:
            try:
                j = _wait(lambda: _g(f"/models/{m}:generateContent", key, body, timeout), cancelled, timeout, late)
                break
            except LLMError as e:   # 上限・混雑・そのモデルが無料で使えないときだけ、Gemini の次のモデルで試す
                if _code(e) not in (404, 429, 500, 503):
                    raise
                err = e if err is None or _code(e) == 429 else err
        else:
            raise err or LLMError("Gemini で、文章を書けるモデルが見つかりませんでした")
    except LLMError as e:
        raise LLMError(_gemini_error(e) if _code(e) else str(e))
    c = (j.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts") or [] if not p.get("thought"))
    if not text.strip():
        raise LLMError("Gemini が返事を書きませんでした（理由: " + str(c.get("finishReason") or (j.get("promptFeedback") or {}).get("blockReason") or "不明") + "）")
    return text, j.get("modelVersion") or m
