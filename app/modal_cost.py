"""Modal の料金の見積もりと記録（2026-11-28 ユーザーの指示）

★ Modal を使わなくなったら、このファイルと、ほかのファイルの「modal_cost」と書いた行を消すだけで外せる
  （server.py の 6 か所・index.html の 2 か所。どれも「Modal の料金の見積もり」の印を付けてある）

やること
  1. 見積もり: 曲を作る・直すボタンを押す前に、Modal を何ドル使いそうかを出す
     ・必ずかかる分（起動・楽譜・曲の最後まで作る・最後の確かめ）
     ・歌い出しの指定ごとの作り直しの分（1 回で合う確率と、1 回の作り直しの時間から、何回かかるかを見込む）
       同じ歌い出しの作り直しは STEP_BUDGET_USD（0.3 ドル）で止まる（worker/yue2_job.py と同じ決まり）
     ・目安（真ん中の値）・運が悪いとき（10 回に 1 回）・0.3 ドルで止まって失敗する確率 を、くじ引きを何度もして出す
  2. 記録: 作り終わったら、見積もり・実際にかかった時間・歌い出しごとの作り直しの回数と合否を、記録のファイルに足す
  3. 実際の料金: Modal の料金の明細（modal billing report）から、その回の本当の料金を取ってきて、記録に書き足す
     （明細は 1 日ごとの区切りで、その日が終わるまで出ないので、翌日以降に取る。それまではログの時間 × GPU の料金）
  4. 見積もりに使う数字（確率・時間）は、記録がたまるほど実際の値に近づける（最初は過去の記録から決めた値）
"""
import glob
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import date, datetime, timedelta

import store

APP = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(APP, "_logs")
RECORDS = store.place("settings", "modal_cost_records.jsonl", os.path.join(LOGS, "modal_cost_records.jsonl"))   # 1 行 = 1 回
MODAL = os.path.join(os.path.dirname(sys.executable), "modal")   # 今動いている Python と同じ所

GPU_USD_PER_SEC = 0.000542    # L40S（Modal の料金表 2026-11-28。worker/modal_yue2.py の GPU）
OTHER_FACTOR = 1.05           # GPU のほかの CPU・メモリ・通信の分（11 月の明細で GPU の約 5%）
STEP_BUDGET_USD = 0.30        # 同じ歌い出しの作り直しの上限（worker/yue2_job.py の STEP_BUDGET_USD と同じ）
GENERATE_TRIES = 3            # 新しく作るとき、1 曲につき作る回数の上限（server.py の TRIES_PER_SONG と同じ）

# 最初の値（記録がないときに使う）。2026-11-16〜27 の記録から決めた
DEFAULTS = {
    "overhead_sec": 60,          # Modal の起動・AI の読み込み（ログの「全体」に入らない分を含む）
    "generate_try_sec": 150,     # 新しく作るとき、1 回作る（楽譜・音・判定）時間
    "generate_keys_sec": 265,    # 区切りごとにキーを変えるとき、1 回作る時間（楽譜を 24 通りずつ書かせる分が約 115 秒。2026-12-25 の 10 曲）
    "generate_keys_pass": 0.7,   # 区切りごとにキーを変えるとき、1 回で通る確率（同じ 10 曲中 7 曲）
    "generate_pass": 0.7,        # 新しく作るとき、1 回でキー・BPM の判定に通る確率
    "bgm_sec": 100,              # BGM を 1 曲作る時間（2026-12-27 の試し作りからの目安。記録がたまると実際の時間に近づく）
    "edit_base_sec": 250,        # 直すとき、作り直しの分を除いた時間（楽譜の書き直し・曲の最後まで作る・最後の確かめ）
    "step_sec_a": 15.0,          # 歌い出しの作り直し 1 回の時間 = a + b × 歌い出しの位置（秒）
    "step_sec_b": 0.25,
    # 歌い出しが 1 回で合う確率（指定の種類ごと）。過去の結果: 高さは約 9 割、拍は 4〜6 割
    "pass": {"pitch": 0.9, "beat": 0.5, "both": 0.45},
}
PRIOR_WEIGHT = 5   # 記録が少ないうちは最初の値を重んじる（最初の値を 5 回分の記録とみなして平均する）


# ---------------- 記録から、見積もりに使う数字を作る ----------------
def _records():
    if not os.path.exists(RECORDS):
        return []
    out = []
    for line in open(RECORDS, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _blend(default, values, weight=PRIOR_WEIGHT):
    values = [v for v in values if v is not None]
    return (default * weight + sum(values)) / (weight + len(values))


def model():
    """見積もりに使う数字（最初の値に、記録の実際の値を混ぜたもの）"""
    rs = _records()
    m = json.loads(json.dumps(DEFAULTS))
    gen_all = [r for r in rs if r.get("mode") == "generate" and r.get("gpu_sec")]
    gen = [r for r in gen_all if not r.get("section_keys")]
    gk = [r for r in gen_all if r.get("section_keys")]
    m["generate_keys_sec"] = _blend(DEFAULTS["generate_keys_sec"], [r["gpu_sec"] / max(1, r.get("tries") or 1) for r in gk])
    m["generate_keys_pass"] = _blend(DEFAULTS["generate_keys_pass"], [r.get("passed", 0) / max(1, r.get("tries") or 1) for r in gk])
    m["generate_try_sec"] = _blend(DEFAULTS["generate_try_sec"], [r["gpu_sec"] / max(1, r.get("tries") or 1) for r in gen])
    m["generate_pass"] = _blend(DEFAULTS["generate_pass"], [r.get("passed", 0) / max(1, r.get("tries") or 1) for r in gen])
    m["bgm_sec"] = _blend(DEFAULTS["bgm_sec"], [r["gpu_sec"] / max(1, r.get("songs") or 1) for r in rs if r.get("mode") == "bgm" and r.get("gpu_sec")])
    ed = [r for r in rs if r.get("mode") == "edit" and r.get("gpu_sec")]
    m["edit_base_sec"] = _blend(DEFAULTS["edit_base_sec"], [(r["gpu_sec"] - sum(a.get("sec", 0) for a in r.get("steps", []))) / max(1, r.get("songs") or 1) for r in ed])
    steps = [a for r in ed for a in r.get("steps", []) if a.get("sec")]
    if len(steps) >= 3:
        # 1 回の時間を、歌い出しの位置に比例する形に合わせる（最小二乗）。最初の値も 5 回分として混ぜる
        xs = [a.get("pos", 0) for a in steps] + [20.0] * PRIOR_WEIGHT + [100.0] * PRIOR_WEIGHT
        ys = [a["sec"] for a in steps] + [DEFAULTS["step_sec_a"] + DEFAULTS["step_sec_b"] * 20] * PRIOR_WEIGHT \
            + [DEFAULTS["step_sec_a"] + DEFAULTS["step_sec_b"] * 100] * PRIOR_WEIGHT
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx if vx else DEFAULTS["step_sec_b"]
        m["step_sec_a"], m["step_sec_b"] = max(1.0, my - b * mx), max(0.0, b)
    for kind in ("pitch", "beat", "both"):
        tries = [a for a in steps if a.get("kind") == kind]
        m["pass"][kind] = _blend(DEFAULTS["pass"][kind], [1.0 if a.get("ok") else 0.0 for a in tries])
    m["n_records"] = len(rs)
    return m


# ---------------- 見積もり ----------------
def entries(ops, abc):
    """修正の操作から、歌い出しの指定を集める: [(種類 pitch|beat|both, 楽譜の上での位置 秒)]（yue2_job.entry_targets と同じ読み方）"""
    sys.path.insert(0, os.path.join(os.path.dirname(APP), "worker"))
    import abc_edit
    starts = {s[0]: s[3] for s in abc_edit.sections(abc)} if abc else {}
    t = {}
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        if op.get("type") == "rewrite":
            for x in (op.get("pin") or []) + [dict(y, where="first") for y in (op.get("starts") or [])]:
                if isinstance(x, dict) and x.get("where", "first") == "first" and x.get("note"):
                    t.setdefault(int(x["section"]), set()).add("pitch")
            for x in op.get("beat") or []:
                if isinstance(x, dict) and x.get("beat") in ("on", "off"):
                    t.setdefault(int(x["section"]), set()).add("beat")
    return [("both" if k == {"pitch", "beat"} else next(iter(k)), float(starts.get(i, 0.0))) for i, k in sorted(t.items())]


def estimate(mode, ops=None, abc=None, n_songs=1, sims=4000, section_keys=False):
    """{目安・運が悪いとき・失敗する確率・文}。mode: generate（新しく作る）か edit（直す）"""
    m = model()
    if mode == "bgm":
        mid = max(1, int(n_songs)) * (m["overhead_sec"] + m["bgm_sec"]) * GPU_USD_PER_SEC * OTHER_FACTOR   # 案ごとに GPU を 1 台使う
        return {"mid": round(mid, 3), "p90": round(mid * 2, 3), "fail_prob": 0.0, "entries": 0, "text": f"Modal の料金: およそ {mid:.2f} ドル"}
    try_sec, try_pass = (m["generate_keys_sec"], m["generate_keys_pass"]) if section_keys else (m["generate_try_sec"], m["generate_pass"])
    usd = lambda sec: sec * GPU_USD_PER_SEC * OTHER_FACTOR
    rng = random.Random(0)
    costs, fails = [], 0
    ent = entries(ops, abc) if mode == "edit" else []
    for _ in range(sims):
        sec, failed = m["overhead_sec"], False
        if mode == "generate":
            for _s in range(max(1, int(n_songs))):
                for _t in range(GENERATE_TRIES):
                    sec += try_sec
                    if rng.random() < try_pass:
                        break
        else:
            sec += m["edit_base_sec"]
            for kind, pos in ent:
                one = m["step_sec_a"] + m["step_sec_b"] * pos   # 作り直し 1 回の時間
                spent = 0.0
                while True:
                    sec += one; spent += one
                    if rng.random() < m["pass"][kind]:
                        break
                    if usd(spent) >= STEP_BUDGET_USD:
                        failed = True
                        break
                if failed:
                    break   # ここで止めて、曲は最後まで作らない
            if failed:
                sec -= m["edit_base_sec"] * 0.6   # 最後まで作る・最後の確かめの分はかからない（楽譜の書き直しの分は残る）
        costs.append(usd(sec)); fails += failed
    costs.sort()
    mid, bad = costs[len(costs) // 2], costs[int(len(costs) * 0.9)]
    if mode == "edit":   # 案ごとに GPU を 1 台使う
        mid, bad = mid * max(1, int(n_songs)), bad * max(1, int(n_songs))
    fail_p = fails / sims
    text = f"Modal の料金: およそ {mid:.2f} ドル"   # 画面に出す文（2026-11-29 ユーザー「およそ◯ドルだけでいい」）
    return {"mid": round(mid, 3), "p90": round(bad, 3), "fail_prob": round(fail_p, 3), "entries": len(ent), "text": text}


# ---------------- 記録 ----------------
def record_run(folder, job, client_log_text, ok):
    """作り終わった回を記録に足す。folder: 曲の一時置き場（_inbox/名前）。client_log_text: Modal の手元の記録の全文"""
    name = os.path.basename(folder)
    log_p = os.path.join(LOGS, name + ".txt")
    log = open(log_p, errors="replace").read() if os.path.exists(log_p) else ""
    # 案ごとに GPU を 1 台使うので、案ごとの時間を足す
    m_ = [int(x[-1]) for x in (re.findall(r"終了コード -?\d+ / 全体 (\d+)秒", c) for c in re.split(r"^===== \d+案目 =====$", log, flags=re.M)) if x]
    cases = max(1, len(m_))
    rec = {"name": name, "mode": "bgm" if job.get("bgm") else job.get("mode"), "at": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": bool(ok),
           "estimate": job.get("modal_cost_estimate"), "gpu_sec": sum(m_) if m_ else None,
           "app_ids": sorted(set(re.findall(r"\bap-[A-Za-z0-9]{10,}\b", client_log_text or ""))), "billed_usd": None}
    if rec["gpu_sec"]:
        rec["log_usd"] = round((rec["gpu_sec"] + DEFAULTS["overhead_sec"] * cases) * GPU_USD_PER_SEC * OTHER_FACTOR, 4)
    if rec["mode"] == "bgm":
        rec["songs"] = int(job.get("n_songs") or 1)
    elif rec["mode"] == "generate":
        rec["section_keys"] = bool(job.get("section_keys") or job.get("speed_plan"))   # 楽譜を 24 通りずつ書かせる回（転調・早口・ゆったり）
        # ログの「曲1（1回目）合格: …」「曲1（2回目）不合格: …」の行を数える
        rec["tries"] = len(re.findall(r"^曲\d+（\d+回目）(?:合格|不合格)", log, flags=re.M)) or None
        rec["passed"] = len(re.findall(r"^曲\d+（\d+回目）合格", log, flags=re.M))
    else:
        rec["songs"] = int(job.get("n_songs") or 1)
        # 歌い出しの作り直しの記録（yue2_job が回ごとの json の times.stepwise に残す）
        steps = []
        abc = (job.get("song") or {}).get("abc")
        sys.path.insert(0, os.path.join(os.path.dirname(APP), "worker"))
        import abc_edit
        starts = {s[0]: s[3] for s in abc_edit.sections(abc)} if abc else {}
        kinds = {}
        for kind, pos in entries(job.get("ops"), abc):
            kinds[round(pos, 2)] = kind
        # 作り直しの記録は、Modal の記録（ログ）の「途中の確かめ（…）: {…}」の行から数える。
        # 2026-11-29: 回ごとの json から数えていたので、途中で止まって曲ができなかった回（json が残らない）が数えられていなかった
        for m in re.findall(r"途中の確かめ（区切り \d+・\d+ 回目）: (\{.*\})", log):
            try:
                a = json.loads(m)
            except ValueError:
                continue
            pos = float(starts.get(a.get("区切り"), 0.0))
            steps.append({"pos": pos, "kind": kinds.get(round(pos, 2), "both"), "ok": bool(a.get("合った")), "sec": a.get("かかった秒")})
        rec["steps"] = steps
    os.makedirs(LOGS, exist_ok=True)
    with open(RECORDS, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def fill_billing():
    """実際の料金がまだ入っていない回（前の日までのもの）に、Modal の料金の明細から本当の料金を書き足す"""
    rs = _records()
    todo = [r for r in rs if r.get("billed_usd") is None and r.get("app_ids") and r.get("at", "")[:10] < date.today().isoformat()]
    if not todo or not os.path.exists(MODAL):
        return 0
    start = min(r["at"][:10] for r in todo)
    try:
        out = subprocess.run([MODAL, "billing", "report", "--start", start, "--end", date.today().isoformat(), "--json"],
                             capture_output=True, text=True, timeout=120).stdout
        rows = json.loads(out)
    except Exception:  # noqa: BLE001  明細が取れなければ、次の機会にまた取る
        return 0
    by_id = {}
    for x in rows:
        by_id[x["object_id"]] = by_id.get(x["object_id"], 0.0) + float(x["cost"])
    n = 0
    for r in rs:
        if r in todo and any(i in by_id for i in r["app_ids"]):
            r["billed_usd"] = round(sum(by_id.get(i, 0.0) for i in r["app_ids"]), 4); n += 1
    if n:
        with open(RECORDS, "w", encoding="utf-8") as fp:
            for r in rs:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n


def actual_usd(r):
    return r.get("billed_usd") if r.get("billed_usd") is not None else r.get("log_usd")


def last_comparison():
    """前の回の「見積もり → 実際」の一文"""
    rs = [r for r in _records() if r.get("estimate") and actual_usd(r) is not None]
    if not rs:
        return ""
    r = rs[-1]
    how = "Modal の明細" if r.get("billed_usd") is not None else "記録の時間からの計算。明細は翌日以降に反映"
    return f"前回（{r['at'][5:16]}）: 見積もり {r['estimate'].get('mid', 0):.2f} ドル → 実際 {actual_usd(r):.2f} ドル（{how}）"


if __name__ == "__main__":
    # 手元で確かめる: python modal_cost.py → 新しく 1 曲作るときと、記録の数を出す
    print(json.dumps(model(), ensure_ascii=False, indent=1))
    print(estimate("generate", n_songs=1)["text"])
