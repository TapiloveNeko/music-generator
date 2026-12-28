"""API キーで呼び出す言語 AI（Gemini・ChatGPT・OpenRouter・Claude など）

- 画面で選べるのは Claude / ChatGPT / Gemini（ai_choice.py）。ここは、それ以外の AI のキーを app/llm_key.json に置いたとき（save(キー)）に使う
- API キーの形から、どの AI のキーかを判定し、呼び出し先を決める
  sk-or- → OpenRouter / sk-ant- → Claude（Anthropic）/ AIza → Gemini（Google）/ そのほかの sk- → ChatGPT（OpenAI）
  形で分からないキーは、呼び出し先のアドレス（OpenAI と同じ呼び出し方のもの）も渡す
- Claude 以外は、OpenAI と同じ呼び出し方（/chat/completions）で送る
  （Gemini の公式の互換用アドレス: https://ai.google.dev/gemini-api/docs/openai
    OpenRouter: https://openrouter.ai/docs/guides/features/compatibility）
- モデルは、その AI の「使えるモデルの一覧」から自動で選ぶ。どの AI が答えたかは、返事に付いてくるモデル名を記録する
- キーは、この Mac の中（app/llm_key.json、本人だけが読める設定）にだけ置く
"""
import json
import os
import re
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, "llm_key.json")

KNOWN = [   # (キーの書き出し, AI の名前, 呼び出し先)。上から順に調べる
    ("sk-or-", "OpenRouter", "https://openrouter.ai/api/v1"),
    ("sk-ant-", "Claude", "https://api.anthropic.com/v1"),
    ("AIza", "Gemini", "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("sk-", "ChatGPT", "https://api.openai.com/v1"),
]
# 文章を書くのに使えないモデル（音声・画像・埋め込みなど）の名前に入っている言葉
NOT_TEXT = re.compile(r"embed|tts|whisper|dall-e|image|audio|realtime|transcri|moderation|search|vision|speech|"
                      r"imagen|veo|aqa|guard|rerank|babbage|davinci|instruct|computer-use|codex", re.I)


class LLMError(RuntimeError):
    pass


def detect(key, base_url=""):
    """(AI の名前, 呼び出し先)。分からなければ (None, None)"""
    if base_url:
        return host_name(base_url), base_url.rstrip("/")
    for prefix, name, url in KNOWN:
        if key.startswith(prefix):
            return name, url
    return None, None


def host_name(url):
    """呼び出し先のアドレスから、仮の名前（ドメイン）を作る。実際に答えた AI の名前は、返事のモデル名で記録する"""
    m = re.match(r"https?://([^/:]+)", url)
    return m.group(1) if m else url


def load():
    """設定（{"key": ..., "base_url": ...}）。なければ None"""
    try:
        cfg = json.load(open(KEY_FILE))
        return cfg if cfg.get("key") else None
    except Exception:
        return None


def save(key, base_url="", model=""):
    key, base_url = key.strip(), base_url.strip()
    name, url = detect(key, base_url)
    if not name:
        raise LLMError("このキーの形からは、どの AI のキーか分かりませんでした。呼び出し先のアドレスも入れてください")
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # 本人だけが読める
    with os.fdopen(fd, "w") as f:
        json.dump({"key": key, "base_url": base_url, "model": model}, f)
    return name


def clear():
    if os.path.exists(KEY_FILE):
        os.remove(KEY_FILE)


def summary():
    """画面に出す設定の状態。キーは最初と最後の 4 文字だけ見せる"""
    cfg = load()
    if not cfg:
        return {"set": False}
    name, url = detect(cfg["key"], cfg.get("base_url", ""))
    if cfg.get("base_url") and cfg.get("model"):   # アドレスを入れた AI は、アドレスではなく、選んだモデルの名前で見せる
        name = cfg["model"]
    k = cfg["key"]
    return {"set": True, "name": name, "url": url, "key": k[:4] + "…" + k[-4:] if len(k) > 12 else "…"}


def _http(url, body=None, headers=None, timeout=300):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers=dict({"Content-Type": "application/json"}, **(headers or {})),
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise LLMError(f"AI がエラーを返しました（{e.code}）: " + e.read().decode(errors="replace")[:300])
    except Exception as e:
        raise LLMError(f"AI を呼び出せませんでした: {e}")


def _headers(name, key):
    if name == "Claude":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"Authorization": "Bearer " + key}


def pick_model(name, url, key):
    """使えるモデルの一覧から、文章を書くモデルを 1 つ選ぶ。作られた日が分かれば、いちばん新しいもの"""
    data = _http(url + "/models", headers=_headers(name, key), timeout=60)
    items = data.get("data") or data.get("models") or []
    cands = []
    for m in items:
        mid = str(m.get("id") or m.get("name") or "").removeprefix("models/")
        if not mid or NOT_TEXT.search(mid):
            continue
        when = m.get("created") or m.get("created_at") or 0
        if isinstance(when, str):   # Claude は "2025-01-01T00:00:00Z" の形
            when = int(re.sub(r"\D", "", when)[:14] or 0)
        cands.append((when, mid))
    if not cands:
        raise LLMError("この AI で、文章を書けるモデルが見つかりませんでした")
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def extract_json(text):
    """返事の文章から、最初の { から最後の } までを JSON として読む"""
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise LLMError("AI の返事に JSON がありませんでした: " + text[:200])
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        raise LLMError("AI の返事の JSON を読めませんでした: " + text[a:a + 200])


def ask_json(system, prompt, schema, timeout=300):
    """system と prompt を渡し、schema の形の dict と、答えたモデルの名前を返す"""
    cfg = load()
    if not cfg:
        raise LLMError("API キーが設定されていません")
    key = cfg["key"]
    name, url = detect(key, cfg.get("base_url", ""))
    model = pick_model(name, url, key)
    sys_all = system + "\n\n返事は、次の JSON スキーマに合う JSON だけにしてください（説明の文章や ``` は付けない）:\n" + \
        json.dumps(schema, ensure_ascii=False)
    if name == "Claude":
        out = _http(url + "/messages", {"model": model, "max_tokens": 16000, "system": sys_all,
                                        "messages": [{"role": "user", "content": prompt}]},
                    headers=_headers(name, key), timeout=timeout)
        text = "".join(c.get("text", "") for c in out.get("content", []) if c.get("type") == "text")
        return extract_json(text), label(name, cfg, out.get("model") or model)
    body = {"model": model, "messages": [{"role": "system", "content": sys_all}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}}
    try:
        out = _http(url + "/chat/completions", body, headers=_headers(name, key), timeout=timeout)
    except LLMError as e:
        if "response_format" not in str(e) and "json" not in str(e).lower():
            raise
        body.pop("response_format")   # JSON だけで返す指定に対応していない AI もあるので、指定なしで送り直す
        out = _http(url + "/chat/completions", body, headers=_headers(name, key), timeout=timeout)
    try:
        text = out["choices"][0]["message"]["content"] or ""
    except Exception:
        raise LLMError("AI の返事の形が想定と違いました: " + json.dumps(out, ensure_ascii=False)[:200])
    return extract_json(text), label(name, cfg, out.get("model") or model)


def label(name, cfg, model):
    """記録する「書いた AI」の名前。形で分かる AI は「Gemini（モデル名）」、アドレスを入れた AI はモデル名そのもの"""
    if cfg.get("base_url"):
        return str(model)
    return f"{name}（{model}）"
