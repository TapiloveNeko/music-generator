"""試した結果の記録（2026-12-28 ユーザー「試したのにまた同じこと言われたりしないの？」）

- 作り直しが終わると、アプリが結果（何を変えたか・最後まで作れたか・失敗の理由）を app/_logs/ のログに残す（result）。これはログで、AI には渡らない
- AI に渡る記録は app/trial_log.json だけ。書き足すのは、画面で「はい」を押したときだけ（2026-12-28 ユーザー「書き換えてもいいですか？って聞くように」）
- 設定の「AI による書き換え」が OFF の間は、聞きも書きもしない。ON にすると、まだ聞いていない結果をまとめて聞く
- 自動で分かるのは「最後まで作れたか」だけ。出来の良し悪しは、ユーザーが相談の欄に書いた感想（note）だけを根拠にする
"""
import glob
import json
import os
import re
import threading
import time
import uuid

import store

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = store.place("settings", "trial_log.json", os.path.join(HERE, "trial_log.json"))
LOGS = store.place("settings", "results", os.path.join(HERE, "_logs"))   # 作り直しの結果のログ
_lock = threading.RLock()
COMMON = {"style": "曲調の変更", "tempo": "速さの変更", "key": "キーの変更"}
SONG = dict(COMMON, rewrite="区切りのメロディーの書き直し", new_melody="メロディーの全部の作り直し", range="歌の高さの指定", notes="一部の音の高さの変更",
            entry="歌の入りの位置の変更", melody="区切りの歌を1オクターブ動かす", lyrics="歌詞の変更", pace="早口・ゆったりの指定", section_key="区切りごとのキーの指定")
BGM = dict(COMMON, new_melody="メロディーとコードの全部の作り直し", replay="別の演奏への変更", **{"from": "途中から最後までの作り直し"})


def _load():
    try:
        d = json.load(open(FILE, encoding="utf-8"))
    except FileNotFoundError:
        d = {}
    return {"rows": d.get("rows") or [], "skipped": d.get("skipped") or []}


def _save(d):
    with open(FILE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(FILE + ".tmp", FILE)


def what(ops, bgm):
    """直した内容の名前（例「曲調の変更＋速さの変更」）"""
    names = BGM if bgm else SONG
    out = []
    for o in ops:
        n = names.get(o.get("type"))
        if n and n not in out:
            out.append(n)
    return "＋".join(out)


def result(name, job, folder):
    """作り直しが終わったときに呼ぶ。結果をログに残す（AI にはまだ渡らない）"""
    p = os.path.join(folder, "edit_result.json")
    if not os.path.exists(p):   # 途中で止まった（GPU の上限・アプリの不具合など）。機能を試した結果ではないので数えない
        return
    r = json.load(open(p, encoding="utf-8"))
    cases = [{"ok": bool(c.get("ok")), "reason": "" if c.get("ok") else str(c.get("error") or c.get("reason") or "")[:300]} for c in r.get("cases") or [r]]
    os.makedirs(LOGS, exist_ok=True)
    json.dump({"bgm": bool(job.get("bgm")), "ops": [{"type": o.get("type")} for o in job.get("ops") or []], "cases": cases},
              open(os.path.join(LOGS, name + ".result.json"), "w", encoding="utf-8"), ensure_ascii=False)


def _old(name):
    """この仕組みより前の作り直し。ログの文から結果が分かるものだけを使う（案ごとに、最後の回の結果）"""
    try:
        job = json.load(open(os.path.join(LOGS, name + ".job.json"), encoding="utf-8"))
        lines = open(os.path.join(LOGS, name + ".txt"), encoding="utf-8", errors="replace").read().splitlines()
    except (OSError, ValueError):
        return None
    done = [l for l in lines if re.match(r"修正（\d+回目）(合格|不合格)|修正 \d+回目 (合格|不合格)|修正 \d+回目: .*書けませんでした", l)]
    if not done:
        return None
    n = int(job.get("n_songs") or 1)
    good = [l for l in done if re.match(r"修正（\d+回目）合格|修正 \d+回目 合格", l)]
    if n > 1 and len(good) != n:   # 案が 2 つ以上で失敗が混ざると、どの案の結果かがログから分からない
        return None
    if good:
        cases = [{"ok": True, "reason": ""}] * n
    else:
        m = re.search(r"'judge_fail': \[(.+?)\]", done[-1])
        why = m.group(1).replace("'", "") if m else done[-1].split(": ", 1)[-1] if "書けませんでした" in done[-1] else ""
        cases = [{"ok": False, "reason": why[:300]}]
    return {"bgm": bool(job.get("bgm")), "ops": job.get("ops") or [], "cases": cases}


def _found():
    """ログに残っている作り直しの結果 {回の名前: 記録の行}"""
    out = {}
    for name in sorted({os.path.basename(p).split(".")[0] for k in ("job", "result") for p in glob.glob(os.path.join(LOGS, f"*_修正.{k}.json"))}):
        try:
            r = json.load(open(os.path.join(LOGS, name + ".result.json"), encoding="utf-8"))
        except (OSError, ValueError):
            r = _old(name)
        w = what(r["ops"], r["bgm"]) if r else ""
        if w:
            out[name] = {"id": name, "at": f"{name[:4]}-{name[4:6]}-{name[6:8]}", "type": "result", "bgm": r["bgm"], "what": w,
                         "made": sum(c["ok"] for c in r["cases"]), "total": len(r["cases"]),
                         "reasons": list(dict.fromkeys(c["reason"] for c in r["cases"] if c["reason"]))}
    return out


def line(x):
    """1 件を 1 行の日本語にする"""
    k = "BGM" if x["bgm"] else "歌"
    if x["type"] == "note":
        return f"{x['at']} 感想（{k}）: {x['text']}"
    n = f"{x['total']}案のうち{x['made']}案を最後まで作れた" if x["total"] > 1 else "最後まで作れた" if x["made"] else "作れなかった"
    return f"{x['at']} {k}の{x['what']}: {n}" + (f"（理由: {'／'.join(x['reasons'])}）" if x["reasons"] else "")


def view(enabled):
    """画面に出すもの。pending = まだ聞いていない結果（OFF の間は聞かない）"""
    with _lock:
        d = _load()
        seen = {x["id"] for x in d["rows"]} | set(d["skipped"])
        pend = [x for i, x in _found().items() if i not in seen] if enabled else []
        return {"rows": [{"id": x["id"], "text": line(x)} for x in reversed(d["rows"])], "pending": [{"id": x["id"], "text": line(x)} for x in pend]}


def answer(ids, yes):
    """「はい」なら記録に書き足す。「いいえ」なら、もう聞かない"""
    with _lock:
        d, found = _load(), _found()
        seen = {x["id"] for x in d["rows"]} | set(d["skipped"])
        for i in ids:
            if i in found and i not in seen:
                d["rows"].append(found[i]) if yes else d["skipped"].append(i)
        _save(d)


def note(text, bgm):
    """ユーザーが「はい」を押した感想を書き足す"""
    with _lock:
        d = _load()
        d["rows"].append({"id": uuid.uuid4().hex[:12], "at": time.strftime("%Y-%m-%d"), "type": "note", "bgm": bool(bgm), "text": " ".join(text.split())[:300]})
        _save(d)


def delete(rid):
    with _lock:
        d = _load()
        if any(x["id"] == rid and x["type"] == "result" for x in d["rows"]):
            d["skipped"].append(rid)   # 消したものを、もう一度聞かない
        d["rows"] = [x for x in d["rows"] if x["id"] != rid]
        _save(d)


def text():
    """相談の AI に渡す文。記録がなければ空"""
    rows = _load()["rows"]
    if not rows:
        return ""
    sums = {}
    for x in rows:
        if x["type"] == "result":
            s = sums.setdefault((x["bgm"], x["what"]), [0, 0, "", ""])
            s[0] += x["total"]; s[1] += x["made"]
            if x["at"] >= s[2]:
                s[2] = x["at"]
            if x["reasons"]:
                s[3] = x["reasons"][-1]
    out = [f"- {'BGM' if b else '歌'}の{w}: {n}案を試して{m}案を最後まで作れた（最後に試した日 {at}" + (f"。失敗の理由の例: {why}" if why else "") + "）" for (b, w), (n, m, at, why) in sums.items()]
    out += ["- " + line(x) for x in rows if x["type"] == "note"][-30:]
    return ("\n\n試した結果の記録（このアプリで実際に作り直した結果。上の一覧より新しいので、食い違うときはこちらを優先する）:\n" + "\n".join(out) +
            "\n- ここに記録がある作り直しを「まだ試していない」と言わない。必要なら「BGM の○○は 2 案試して 2 案作れています」のように、記録の数のとおりに言う。歌と BGM、変えた内容の組み合わせが違うものは別に扱う。"
            "\n- 「最後まで作れた」は、曲ができたことだけを表す。良い曲になった・頼んだとおりになったとは言わない。出来については、感想の記録にあることだけを言う。")
