"""相談・歌詞・曲調の指示・タイトルを書く AI の切り替え（設定画面の「相談する AI」。2026-12-28 ユーザー）

- claude : この Mac の Claude Code（claude_bridge.py）
- chatgpt: この Mac の Codex（ChatGPT にログインしたもの）。API キーは使わない。枠は ChatGPT のプランの Codex の分
- gemini : Google AI Studio の API キー（無料枠）。キーは app/gemini_key.json（本人だけが読める設定）にだけ置く
- モデルも AI ごとに選べる（2026-12-28 ユーザー）。「おまかせ」は、Gemini なら混んでいるモデルを飛ばす。モデルを決めたときは、混雑・上限でも別のモデルに変えない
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
import store
from llm_bridge import LLMError

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = store.place("settings", "ai_choice.json", os.path.join(HERE, "ai_choice.json"))
GEMINI_KEY = os.path.join(HERE, "gemini_key.json")
NAMES = {"claude": "Claude", "chatgpt": "ChatGPT", "gemini": "Gemini"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
TRY_MODELS = 6   # 混んでいるモデルがあれば次へ。新しい 3 つが同時に混んでいて返事が来ないことがあった（2026-12-28）
MODEL_WAIT = 100  # 1 つのモデルを待つ秒数。混んでいるモデルは、断りもせず黙ったままのことがある（2026-12-28: 3.8 を 10 分待っていた。3.6 は歌詞を約 30 秒で返した）
SKIP_SEC = 600    # 混んでいた・黙っていたモデルを、後回しにする秒数
_busy = {}        # モデル → 混んでいた時刻
# モデルの一覧は、賢い順（上が賢い）。Claude は公式の位置づけの順。Gemini と ChatGPT は使えるものを調べて並べ、調べられないときだけ下の控えを使う
CLAUDE_MODELS = [("claude-fable-5-2", "Fable 5.2"), ("claude-opus-5-6", "Opus 5.6"), ("claude-sonnet-5-6", "Sonnet 5.6"), ("claude-haiku-5-5", "Haiku 5.5")]
CHATGPT_MODELS = ["gpt-6-luna", "gpt-5.6-luna"]
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
GEMINI_SAME = {"gemini-3.5-flash"}   # 指定しても Google が 3.6 Flash で返事をする（2026-12-28 に 3 回とも）。同じものを 2 つ並べない
CODEX_CACHE = os.path.expanduser("~/.codex/models_cache.json")
_gemini_list = {"at": 0, "ids": []}


def _load():
    try:
        d = json.load(open(FILE))
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def current():
    ai = _load().get("ai")
    return ai if ai in NAMES else "claude"


def model(ai):
    """その AI で選んでいるモデル。"" は「おまかせ」"""
    m = (_load().get("models") or {}).get(ai)
    return m if isinstance(m, str) else ""


def label(mid):
    """モデルの表示名"""
    if mid in dict(CLAUDE_MODELS):
        return dict(CLAUDE_MODELS)[mid]
    if mid.startswith("gemini-"):
        return mid.removeprefix("gemini-").replace("-flash", " Flash").replace("-lite", "-Lite")
    return "-".join(w.upper() if w == "gpt" else w.capitalize() for w in mid.split("-"))


def models(ai):
    """選べるモデルを、賢い順に [{id, name}] で返す"""
    if ai == "claude":
        ids = [m for m, _ in CLAUDE_MODELS]
    elif ai == "chatgpt":   # この Mac の Codex で選べるもの。並びは Codex の一覧の順（新しい・上位のものが先）
        try:
            got = [m for m in json.load(open(CODEX_CACHE))["models"] if m.get("visibility") == "list"]
            ids = [m["slug"] for m in sorted(got, key=lambda m: m.get("priority", 999))]
        except Exception:  # noqa: BLE001
            ids = []
        ids = ids or CHATGPT_MODELS
    else:
        if gemini_key() and time.time() - _gemini_list["at"] > 3600:
            try:
                _gemini_list.update(at=time.time(), ids=gemini_models(gemini_key(), 10))
            except LLMError:
                _gemini_list["at"] = time.time() - 3540   # 1 分後にもう一度調べる
        ids = _gemini_list["ids"][:TRY_MODELS] or GEMINI_MODELS
    return [{"id": m, "name": label(m)} for m in ids]


def choose(ai, mid=None):
    """AI とモデルを選ぶ。mid が None ならモデルの選択は前のまま、"" なら「おまかせ」"""
    if ai not in NAMES:
        raise LLMError("選べない AI です")
    if ai == "gemini" and not gemini_key():
        raise LLMError("Gemini の API キーがありません（app/gemini_key.json）")
    if ai == "chatgpt":
        chatgpt_ready()
    if mid and mid not in [m["id"] for m in models(ai)]:
        raise LLMError(f"{NAMES[ai]} で選べないモデルです")
    picked = {k: v for k, v in (_load().get("models") or {}).items() if k in NAMES}
    if mid is not None:
        picked[ai] = mid
    with open(FILE + ".tmp", "w") as f:
        json.dump({"ai": ai, "models": picked}, f)
    os.replace(FILE + ".tmp", FILE)


def status():
    ai = current()
    mid, ms = model(ai), models(ai)
    if mid and mid not in [m["id"] for m in ms]:   # 選んだあとに提供が終わったモデル。黙って別のものに変えず、そのまま見せる
        ms.append({"id": mid, "name": label(mid) + "（今の一覧にありません）"})
    return {"ai": ai, "name": NAMES[ai], "model": mid, "models": ms}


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
    name, note, bad, mid = NAMES[ai], "", "", model(ai)
    for _ in range(2):
        if ai == "gemini":
            text, used = _gemini(base, prompt + note, timeout, cancelled, mid)
        else:
            text, used = _chatgpt(base, prompt + note, timeout, effort, cancelled, started, mid)
        try:
            out = _drop_null(llm_bridge.extract_json(text))
            errs = [f"{'/'.join(map(str, e.path)) or '全体'}: {e.message[:200]}" for e in jsonschema.Draft202012Validator(schema).iter_errors(out)]
        except LLMError as e:
            errs = [str(e)[:300]]
        if not errs:
            return out, name + (f"（{used}）" if used else "")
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
        raise LLMError("Codex が見つからないため、ChatGPT を使えません")
    try:
        p = subprocess.run([b, "login", "status"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise LLMError("Codex が応答しないため、ChatGPT を使えません")
    if "ChatGPT" not in p.stdout + p.stderr:   # API キーでのログインは、API 料金がかかるので使わない
        raise LLMError("Codex が ChatGPT にログインしていないため、使えません")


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


def _chatgpt(system, prompt, timeout, effort, cancelled, started, mid=""):
    chatgpt_ready()
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")}   # API 料金がかかる呼び方にしない
    with tempfile.TemporaryDirectory() as d:   # このフォルダの中身を読ませないよう、空のフォルダで動かす
        out = os.path.join(d, "answer.txt")
        cmd = [codex(), "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "-s", "read-only", "--disable", "shell_tool",
               "-c", f"model_reasoning_effort={effort}", *(["-m", mid] if mid else []), "-o", out, "-"]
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


def gemini_models(key, timeout=60):
    """文章を書けるモデルを、使う順に並べる: 版の新しい Flash → 版の新しい Flash-Lite（Pro は無料枠がないことが多いので使わない）"""
    got, page = [], ""
    while True:
        j = _g("/models?pageSize=1000" + (f"&pageToken={page}" if page else ""), key, timeout=timeout)
        got += j.get("models") or []
        page = j.get("nextPageToken")
        if not page:
            break
    c = []
    for m in got:
        mid = str(m.get("name", "")).removeprefix("models/")
        # 版の番号だけの正式なもの（試験版・画像・音声などは名前の後ろに言葉が付く）
        v = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?", mid)
        # 2.5 以前は、一覧に出ても提供が終わっていて使えない（404。2026-12-28）
        if v and float(v.group(1)) >= 3 and mid not in GEMINI_SAME and "generateContent" in (m.get("supportedGenerationMethods") or []):
            c.append((bool(v.group(2)), -float(v.group(1)), mid))
    return [mid for *_, mid in sorted(c)]


def _code(e):
    m = re.search(r"（(\d{3})）", str(e))
    return int(m.group(1)) if m else 0


def _gemini_error(e, mid=""):
    c, s = _code(e), str(e)
    if mid and c in (404, 429, 500, 502, 503, 504):   # モデルを決めているとき。別のモデルには変えずに知らせる
        why = "は、今は使えません" if c == 404 else "の無料枠の上限に達しました" if c == 429 else "が混み合っていて返事が来ませんでした"
        return f"Gemini {label(mid)} {why}。右上の設定の「モデル」で、別のモデルか「おまかせ」を選べます"
    if c in (401, 403) or "API key" in s or "API_KEY" in s:
        return "Gemini の API キーが使えなくなっています。app/gemini_key.json のキーを入れ直す必要があります"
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


def _gemini(system, prompt, timeout, cancelled, mid=""):
    key = gemini_key()
    if not key:
        raise LLMError("Gemini の API キーがありません（app/gemini_key.json）")
    late = "Gemini の返事が時間内に来ませんでした"
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    j = None
    try:
        if mid:
            late = f"Gemini {label(mid)} の返事が時間内に来ませんでした。右上の設定の「モデル」で、別のモデルか「おまかせ」を選べます"
        order = [mid] if mid else _wait(lambda: gemini_models(key), cancelled, 90, late)
        err, now = None, time.time()
        order = sorted(order[:TRY_MODELS], key=lambda m: now - _busy.get(m, 0) < SKIP_SEC)   # さっき混んでいたモデルは後ろへ
        end = now + timeout
        for i, m in enumerate(order):
            left = end - time.time()
            if left <= 0:
                break
            sec = left if i == len(order) - 1 else min(left, MODEL_WAIT)
            try:
                j = _wait(lambda: _g(f"/models/{m}:generateContent", key, body, sec), cancelled, sec + 5, late)
                break
            except LLMError as e:   # 上限・混雑・黙ったまま・そのモデルが無料で使えないときだけ、Gemini の次のモデルで試す
                silent = str(e) == late or "timed out" in str(e)
                if cancelled() or not (silent or _code(e) in (404, 429, 500, 503)):
                    raise
                _busy[m] = time.time()
                e = LLMError(late) if silent else e
                err = e if err is None or _code(e) == 429 else err
        if j is None:
            raise err or LLMError("Gemini で、文章を書けるモデルが見つかりませんでした")
    except LLMError as e:
        raise LLMError(_gemini_error(e, mid) if _code(e) else str(e))
    c = (j.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts") or [] if not p.get("thought"))
    if not text.strip():
        raise LLMError("Gemini が返事を書きませんでした（理由: " + str(c.get("finishReason") or (j.get("promptFeedback") or {}).get("blockReason") or "不明") + "）")
    return text, j.get("modelVersion") or m
