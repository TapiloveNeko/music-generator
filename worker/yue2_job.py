"""GPU（Modal）の上で YuE2 を動かす本体

job.json の mode:
  generate : 新しく曲を作る。キーと BPM は楽譜の冒頭で固定し、できた曲を Essentia で判定。外れたら作り直す
  edit     : 作った曲を修正する。Qwen が修正の指示を読み取り、abc_edit.py が楽譜を書き換え、YuE2 が作り直す
             一部分だけの修正なら、その部分の秒数を返す（元の曲への差し替えは Mac 側のサーバーで行う）
できた曲ごとに、mp3 と、修正に必要な情報（楽譜・曲調の指示・歌詞・seed など）の json を outputs に保存する
"""
import gc
from fractions import Fraction
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback

os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, "/tmp/ace")
import numpy as np
import soundfile as sf
import torch

import abc_edit
import abc_tools
import llm
import pitch_range
import section_keys as skeys
import speed_frame
import why as why_mod
from check_song import analyze
from vocal_check import vocal_ratio

OUT = os.environ.get("OUT", "/kaggle/working/outputs")   # Modal では別の場所に出す
JOB = os.environ.get("JOB", "/tmp/ace/job.json")
T_START = time.time()
BUDGET = float(os.environ.get("BUDGET_HOURS", "11")) * 3600   # Modal の1回の上限（12時間）より少し短く
EST = int(os.environ.get("EST_SEC", "2700"))   # 1曲にかかる時間の目安（秒）。T4 で約45分。残り時間がこれより短ければ、次の曲を作り始めない
SR = 48000
pipe = None


def log(*a):
    print(*a, flush=True)


def try_label(n):
    """2 回目からだけ「（2回目）」を付ける（2026-12-02 ユーザー「1回目は書かなくていい」）"""
    return f"（{n}回目）" if n > 1 else ""


def composing(n):
    """作っている最中の行。1 回目は「作曲中…」、2 回目からは「2回目：作曲中…」（2026-12-02 ユーザー）"""
    return f"{n}回目：作曲中…" if n > 1 else "作曲中…"


def fail_why(judge_fail=None, entry_check=None):
    """経過に出す失敗の理由（「N回目: 〜」の「〜」の部分）"""
    # 画面では「キーが E minorのため失敗」のように短く書く（指定の値は画面の上に出ているので書かない。2026-12-02 ユーザーの例）
    parts = [re.sub(r"\s*（.*?）\s*$", "", str(x)).strip() for x in (judge_fail or [])]
    for r in entry_check or []:
        if not r.get("合った", True):
            bits = [f"高さが {r.get('高さ') or '-'}（指定 {r.get('指定の高さ')}）" if r.get("指定の高さ") else "",
                    f"拍が{r.get('拍') or '-'}（指定 {r.get('指定の拍')}）" if r.get("指定の拍") else ""]
            parts.append(f"{r.get('区切り', '')}の歌い出し「{r.get('言葉') or '-'}」の" + "・".join(b for b in bits if b))
    return "。".join(parts) or "判定に合格しませんでした"


CUR_CASE = None   # 今作っている案の番号（generate が入れる。下の関数の経過を、その案の所にまとめるため）
ATT = {}          # 案ごとの「何回目」の数（楽譜を書き直した回も 1 回と数える。画面の「N回目：」の N。2026-12-03 ユーザー「N回目：の形だけ」）


def next_att():
    ATT[CUR_CASE] = ATT.get(CUR_CASE, 0) + 1
    return ATT[CUR_CASE]


def cur_att():
    return ATT.get(CUR_CASE, 0) or 1


def progress(text, case=None, kind="line"):
    """生成中の画面に出す経過（2026-12-02 ユーザー「今何曲目を作っていて、何が理由で失敗したかをリアルタイムで」）。
    印（【経過】）の付いた 1 行の JSON を Modal からすぐ流し、アプリ（app/server.py・index.html）が案ごとにまとめて画面に出す。
    case: 何案目か（案数が 2 以上のときだけ。画面では太字の「N案目」の下にまとめる）。
    kind: "start" = 作成中の行（その案の一番新しい行のときだけ画面に出す）／"line" = 結果の行"""
    if case is None:
        case = CUR_CASE
    print("【経過】" + json.dumps({"case": case, "kind": kind, "text": text}, ensure_ascii=False), flush=True)


def remaining():
    return BUDGET - (time.time() - T_START)


# ---------------- YuE2 ----------------
def big_gpu():
    """bf16 に対応していて、メモリが 24GB 以上ある GPU（L4・L40S・A100 など）か"""
    p = torch.cuda.get_device_properties(0)
    return p.major >= 8 and p.total_memory >= 22 * 1024 ** 3


def load_pipe():
    global pipe
    if pipe is not None:
        return pipe
    from yue2 import YuE2Pipeline
    if torch.cuda.get_device_capability(0)[0] < 8:
        # T4 は FlashAttention / cuDNN の注意機構に対応していないので、標準の SDPA を使わせる
        import yue2.cuda_graph as _cg
        _init = _cg.GraphAR.__init__

        def _patched(self, *a, **k):
            k["attention_backend"] = "sdpa"
            return _init(self, *a, **k)
        _cg.GraphAR.__init__ = _patched
    t = time.time()
    budget = 15 if not big_gpu() else max(20, int(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3) - 4)
    pipe = YuE2Pipeline.from_pretrained("m-a-p/YuE2-3B", device="cuda", backend="torch", memory_budget_gib=budget, progress=False)
    log(f"YuE2 読み込み（{time.time() - t:.0f}秒）")
    return pipe


def smaller(run, sizes, what):
    """run(大きさ) を動かし、GPU のメモリが足りなければ、一度に計算する量を減らしてその場でやり直す。
    減らすのは計算の区切り方だけで、できる音は変わらない。楽譜と歌の記号は作り直さない（2027-01-01）"""
    for k, n in enumerate(sizes):
        try:
            return run(n)
        except torch.OutOfMemoryError:   # 後始末は、例外が持っている GPU の記憶を放してから（この except を抜けたあと）行う
            if k + 1 == len(sizes):
                raise
        gc.collect(); torch.cuda.empty_cache()
        log(f"{what}で GPU のメモリが足りないので、一度に計算する量を {n or '標準'} から {sizes[k + 1]} に減らしてやり直します")


def stop_all():
    """同じエラーが 2 回続いた。まだ始めていない案もやめるよう、案を並べて動かす側（kaggle_yue2.py）に知らせる"""
    progress(why_mod.STOP_LINE)
    log(why_mod.STOP_LINE)
    if os.environ.get("STOP_FILE"):
        open(os.environ["STOP_FILE"], "w").write("1")


def header(key, scale, bpm):
    k = key + ("m" if scale == "minor" else "")
    return ('X:1\nT:\nM:4/4\nL:1/32\n' f'Q:1/4={int(bpm)}\n'
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n' f'K:{k}\n')


def yue2_input(style, lyrics, seed, abc=None, head=None, cfg=None):
    """YuE2 に渡した内容を、公式の JSON と同じ項目で残す（画面に表示する）。
    楽譜を丸ごと渡したときは abc、冒頭（キー・BPM）だけ渡して続きを YuE2 に書かせたときは abc_head"""
    d = {"style": style, "lyrics": lyrics, "cot": "full", "seed": seed}
    if cfg is not None:
        d["cfg_scale"] = cfg
    if abc is not None:
        d["abc"] = abc
    elif head is not None:
        d["abc_head"] = head
    return d


# 曲調の指示と歌詞をどれだけ強く守らせるか（YuE2 の cfg_scale。音を作る段階で効く。1.0 は強めない＝YuE2 の初期値）
# 2026-11-16: 参考曲の楽器の弾き方・歌い方を言葉で伝えても、ほぼ反映されなかったため、1.5 に強めていた
# 2026-11-22: 画面右上の設定で 0〜20 を選べるようにした。選ばれていないときは YuE2 の初期値 1.0
CFG = 1.0


def _constrained(p, style, lyrics, seed, cfg, head, chords, times):
    """参考曲のコード進行を、各小節の頭に差し込みながら楽譜を書かせる（abc_chords.py）。
    うまくいかなければ False（差し込みなしの普通の作り方に戻す）"""
    from yue2.pipeline import SymbolicPlan
    from yue2.protocol import token_prefixes
    import abc_chords
    import abc_tools
    try:
        req = p._request(style, lyrics, cot="full", seed=seed, cfg_scale=cfg)
        for attempt in range(2):   # 楽譜の決まり違反で読めなければ、楽譜だけ別の乱数で 1 回書き直す
            abc, secs, n = abc_chords.constrained_abc(p, req, head, chords, seed + attempt, log=log)
            abc, nbar = abc_chords.repair_bars(abc)
            abc, nfix = abc_chords.repair_ties(abc)
            if nbar or nfix:
                log(f"楽譜の決まり違反を直しました: 小節の長さ {nbar} か所 / 休符につながるタイ {nfix} か所")
            try:
                abc_tools.parse(abc)
                break
            except Exception as e:
                if attempt == 1:
                    raise
                log("コードを差し込んだ楽譜が読めないので、楽譜を書き直します:", str(e)[:200])
        if n == 0:
            raise RuntimeError("コードを差し込める小節がありませんでした")
        abc_ids = p.tokenizer.encode(abc)   # 修正のときに楽譜から作り直すのと同じトークンにする
        plan = SymbolicPlan(req, abc, abc_ids, token_prefixes(req, p.tokenizer, abc_ids),
                            {"seconds": secs, "output_tokens": len(abc_ids), "forced_bars": n}, False)
        times["_result"] = (req, abc, plan)
        times["chords_forced"] = n
        return True
    except Exception as e:
        log("コードの差し込みに失敗したので、差し込みなしで作ります:", str(e)[:300])
        times["chords_error"] = str(e)[:300]
        gc.collect(); torch.cuda.empty_cache()
        return False


MORE_ROUNDS = 10   # 早口・ゆったりに合う楽譜が書けずに落ちたあと、次の回で書かせる数（24 通り × 10 ＝ 240 通り。2027-01-01 から 1 回目も同じ）
SCORE_RETRY = 4   # 読めない楽譜（音をつなぐ記号の先が休みなど）だったとき、楽譜だけを書かせ直す回数


class ScoreUnreadable(Exception):
    """YuE2 の書いた楽譜が、何度書かせても決まりどおりに読めなかった"""


RANGE_TRIES = 3   # 参考曲の音域に合わない楽譜だったとき、楽譜だけ書き直させる回数の上限（1 回 40〜90 秒）。それでも合わなければ音にせず、乱数を変えて最初からやり直す（曲ごとの作り直しの回数に数える）


def _write_score(p, req, head, seed):
    from yue2.pipeline import SymbolicPlan
    from yue2.protocol import token_prefixes
    head_ids = p.tokenizer.encode(head)
    ids, timing, trunc = p._generate(token_prefixes(req, p.tokenizer) + head_ids, p.generation_config.abc, seed, "abc")
    abc_ids = head_ids + list(ids)
    abc = p.tokenizer.decode(abc_ids)
    return abc, SymbolicPlan(req, abc, abc_ids, token_prefixes(req, p.tokenizer, abc_ids), timing, trunc)


def _write_score_ranged(p, req, head, seed, rng):
    """楽譜を、参考曲の区切りごとの高さの枠の中で YuE2 に書かせる（abc_chords.ranged_abc）。(楽譜, 計画)
    2026-12-04 ユーザー「枠をはめる作りも実装して」: 書き終わってから測って捨てるのではなく、書く途中で外れる音を選ばせない"""
    import abc_chords
    from yue2.pipeline import SymbolicPlan
    from yue2.protocol import token_prefixes
    t0 = time.time()
    for k in range(SCORE_RETRY):   # 読めない楽譜だったら、乱数を変えて楽譜だけをすぐ書き直させる（曲の作り直しの回数には数えない。2026-12-31）
        text, ids, rejected = abc_chords.ranged_abc(p, req, head, rng["targets"], rng.get("floor"), seed + 1000003 * k, log, rng)
        try:
            abc_tools.parse(text)
            break
        except abc_tools.AbcError as e:
            log(f"楽譜が読めない形だったので、書き直させます（{k + 1}/{SCORE_RETRY}）:", str(e)[:200])
            if k + 1 == SCORE_RETRY:
                raise ScoreUnreadable(f"YuE2 に楽譜を {SCORE_RETRY} 回書かせましたが、どれも読めない形になりました（最後の楽譜: {why_mod.score_error(str(e))}）")
    abc_ids = p.tokenizer.encode(text)   # コードを差し込んだ楽譜と同じく、楽譜から作ったトークンにする
    return text, SymbolicPlan(req, text, abc_ids, token_prefixes(req, p.tokenizer, abc_ids),
                              {"seconds": time.time() - t0, "output_tokens": len(abc_ids), "rejected": rejected}, False)


def _write_score_keys(p, style, lyrics, seed, cfg, head, key, scale, plan_keys, rng, times, speed=None, rounds=None):
    """区切りごとにキーが違う楽譜を YuE2 に書かせる（section_keys.py）。(依頼, 楽譜, 計画)。書けなければ KeyScoreMismatch（音にしない）"""
    t0 = time.time()
    req = p._request(style, lyrics, cot="full", seed=seed, cfg_scale=cfg)
    abc, info = skeys.write(p, req, head, plan_keys, key + ("m" if scale == "minor" else ""), lyrics, seed, rng=rng, log=log, speed=speed, rounds=rounds or skeys.ROUNDS)
    gc.collect(); torch.cuda.empty_cache()
    times["section_keys"] = {"秒": round(time.time() - t0), "区切り": info}
    req = p._request(style, lyrics, cot="full", seed=seed, abc=abc, cfg_scale=cfg)   # 書けた楽譜をそのまま歌わせる（試験と同じ渡し方）
    plan = p.plan(request=req)
    return req, plan.abc, plan


def _fit_to_reference(p, style, lyrics, seed, cfg, head, req, abc, plan, rng, times):
    """YuE2 が書いた楽譜の歌の高さを、参考曲の区切りごとの音域と比べる。外れていれば、楽譜を YuE2 にもう一度書かせる（RANGE_TRIES 回まで）。
    アプリは楽譜を書き換えない（2026-12-02 ユーザー「音域が違ってたら作り直させればいい」。前は楽譜の高さを動かし、歌い出しも直していた）。
    合う楽譜が書けなければ RangeMismatch（音にしない）"""
    targets, floor, whys = rng["targets"], rng.get("floor"), []
    for k in range(RANGE_TRIES):
        if k:
            progress(composing(next_att()), kind="start")
            abc, plan = _write_score_ranged(p, req, head, seed + k, rng)
        try:
            secs_ = abc_edit.sections(abc)
            on_ = lambda i: pitch_range.wants(rng, next(s[1] for s in secs_ if s[0] == i), pitch_range.nth_of(secs_, i))   # 高さを合わせる区切りか
            rep = abc_edit.range_report(abc, targets, on_)
        except Exception as e:
            log(f"音域の確かめに失敗（{k + 1}回目の楽譜）:", str(e)[:200])
            whys.append(f"楽譜が読めない形になりました（{why_mod.score_error(str(e))}）")
            progress(f"{cur_att()}回目: {whys[-1]}")
            continue
        far = []   # 参考曲の音の内訳がある区切りは、割合と 2 小節ごとの高さまで見る（pitch_range.py。2027-01-01）
        for s_ in abc_edit.sections(abc):
            q_ = pitch_range.score_problems(abc, rng, s_[0]) if s_[1] in targets and on_(s_[0]) else None
            if q_ is not None:
                far += [f"{NAME_JA_RANGE.get(s_[1], s_[1])}の{x}" for x in q_]
                for r_ in rep["区切り"]:
                    if r_["区切り"] == s_[1]:
                        r_["中心"] = []
        ok = abc_edit.range_ok(rep, floor) and not far
        log(f"音域の確かめ（{k + 1}回目の楽譜）:", "合った" if ok else "合わない", json.dumps(rep["区切り"], ensure_ascii=False)[:600])
        if ok:
            times["range_check"] = {"楽譜を書いた回数": k + 1, "合った": True, **rep}
            return abc, plan
        if far:
            log("参考曲と違う所:", "／".join(far))
            whys.append(far[0])
            progress(f"{cur_att()}回目: {far[0]}")
            continue
        bad = [r for r in rep["区切り"] if any(abs(c - r["参考の中心"]) > abc_edit.RANGE_OK for c in r["中心"])]
        whys.append("、".join([f"{NAME_JA_RANGE.get(r['区切り'], r['区切り'])}の真ん中の音が {_nn(max(r['中心'], key=lambda c: abs(c - r['参考の中心'])))}になりました（参考曲は {_nn(r['参考の中心'])}）" for r in bad]
                             + [f"{NAME_JA_RANGE.get(r['区切り'], r['区切り'])}に低すぎる音 {_nn(r['最低音'])} がありました" for r in rep["区切り"] if floor is not None and r["最低音"] < floor - 2]))
        if not bad:
            progress(f"{cur_att()}回目: {whys[-1]}")
        if bad:
            r0 = max(bad, key=lambda r: max(abs(c - r["参考の中心"]) for c in r["中心"]))
            d = max((c - r0["参考の中心"] for c in r0["中心"]), key=abs)
            progress(f"{cur_att()}回目：{NAME_JA_RANGE.get(r0['区切り'], r0['区切り'])}の音域が参考曲より{abs(d):.0f}半音{'高く' if d > 0 else '低く'}なりました")
    raise RangeMismatch(f"参考曲の歌の高さに合う楽譜を {RANGE_TRIES} 回書かせても書けませんでした（最後の楽譜: {whys[-1]}）")


NAME_JA_RANGE = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "outro": "アウトロ"}


class RangeMismatch(Exception):
    """参考曲の高さに合う楽譜が書けなかった（音にする前に止める）"""


# 区切りの書き直しで、条件に合わなかった回の記録（区切りの番号 → [{"diff", "h_ok", "rate", "s_ok", "bad"}]）。
# 1 回の修正の中で作り直すたびに足していき、失敗したときに「何が条件で、実際はどうだったか」を画面に出す（2026-11-22）
REWRITE_LOG = {}


BEAT_JA = {"on": "表拍", "off": "裏拍", "other": "拍の途中", None: "-"}
_NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _nn(q):
    """歌う高さ（MIDI）を音名に（例: 51 → Eb3）"""
    q = int(round(q))
    return f"{_NOTE_NAMES[q % 12]}{q // 12 - 1}"


def _lead_at_beat(lead, abc, bt):
    """YuE2 に渡す書き出しの、最初の歌の音の前の部分（休み・コード）を、最初の音が表拍（bt="on"）・裏拍（"off"）に来る長さにする。
    元の位置から一番近い前の位置（前の休みを短くする）。前に休みが足りなければ、一番近い後ろの位置。コードの記号は残す"""
    unit = Fraction(1, 4) / Fraction(re.search(r"^L:\s*(\d+/\d+)", abc, re.M).group(1))   # 四分音符 1 つが楽譜の単位いくつか
    beat_u, off_u = int(abc_edit.BEAT_Q * unit), int(abc_edit.OFF_Q * unit)
    toks = list(abc_edit.TOKEN.finditer(lead))
    pos = sum(int(m.group("dur") or "1") for m in toks if m.group("note") == "z")
    r, want_r = pos % beat_u, (0 if bt == "on" else off_u)
    if r == want_r:
        return lead
    tgt = pos - r + want_r
    if tgt > pos:
        tgt -= beat_u
    if tgt < 0:
        tgt += beat_u
    out, acc, last = [], 0, 0
    for m in toks:
        out.append(lead[last:m.start()])
        last = m.end()
        if m.group("note") == "z":
            take = min(int(m.group("dur") or "1"), max(0, tgt - acc))
            acc += take
            if take:
                out.append(abc_edit._rest_tokens(take))
        else:
            out.append(m.group(0))
    out.append(lead[last:])
    if acc < tgt:
        out.append(abc_edit._rest_tokens(tgt - acc))
    return "".join(out)


def _rewrite_fail_text(label, want, base_word, need_rate, basis, stats, ref_bars=None, floor=None):
    import librosa as _lr
    nm = lambda q: _lr.midi_to_note(int(round(q)), unicode=False)   # 歌の高さ（MIDI）を音名に
    n = len(stats)
    lines = [f"{label}の新しいメロディーを YuE2 に {n} 回書かせましたが、条件に合うものができませんでした。"]
    ok_rows = [x for x in stats if not x.get("bad")]
    hs = [x for x in ok_rows if not x["h_ok"]]
    fl = [x for x in hs if x.get("floor_bad")]
    hs_center = [x for x in hs if x.get("center_bad", not x.get("floor_bad"))]   # 真ん中の高さで外れた回（一番低い音でも外れた回を含む）
    if fl and floor is not None:
        lows = sorted(x["low"] for x in fl)
        lines.append(f"・一番低い音: 条件は「参考曲の一番低い音（{nm(floor)}）より 2 半音以上低くならない」。"
                     f"{len(fl)} 回は、ここで外れました（書けた一番低い音: {nm(lows[0])}〜{nm(lows[-1])}）。")
    hs = hs_center
    far = [x for x in hs if x.get("far")]   # 参考曲の音の内訳と比べて外れた回
    if far:
        lines.append(f"・高さ: 参考曲と合いませんでした（{n} 回中 {len(far)} 回。最後の回: {far[-1]['far']}）。")
        hs = []
    if hs:
        ds = sorted(x["diff"] for x in ok_rows)
        lo, hi = ds[0], ds[-1]
        if hi < 0:
            got = f"{base_word}より {-hi:g}〜{-lo:g} 半音低い" if lo != hi else f"{base_word}より {-lo:g} 半音低い"
        elif lo > 0:
            got = f"{base_word}より {lo:g}〜{hi:g} 半音高い" if lo != hi else f"{base_word}より {lo:g} 半音高い"
        else:
            got = f"{base_word}より {lo:+g}〜{hi:+g} 半音"
        lines.append(f"・高さ（真ん中あたり）: 条件は「{want}」。書けたのは{got}もので、{n} 回中 {len(hs)} 回が外れました。")
    ss = [x for x in ok_rows if not x["s_ok"]]
    if ss and need_rate:
        lo_r, hi_r, tg_r = need_rate
        rs = sorted(x["rate"] for x in ok_rows)
        slow, fast = sum(1 for x in ss if x["rate"] < lo_r), sum(1 for x in ss if x["rate"] > hi_r)
        lines.append(f"・速さ: 条件は「1 秒に {lo_r:.1f}〜{hi_r:.1f} 音」（{basis} 1 秒 {tg_r:.1f} 音が目標）。"
                     f"書けたのは 1 秒に {rs[0]:.1f}" + (f"〜{rs[-1]:.1f}" if f"{rs[0]:.1f}" != f"{rs[-1]:.1f}" else "") + f" 音で、{n} 回中 "
                     + "・".join(x for x in (f"{slow} 回が遅すぎ" if slow else "", f"{fast} 回が速すぎ" if fast else "") if x) + "ました。")
    if ss and ref_bars and any(x.get("bars") and x["bars"] != ref_bars for x in ok_rows):
        from collections import Counter
        cnt = Counter(x["bars"] for x in ok_rows if x.get("bars"))
        got_b = "・".join(f"{b} 小節が {c} 回" for b, c in sorted(cnt.items(), key=lambda z: -z[1]))
        lines.append(f"・小節の数: 基準の区切りは {ref_bars} 小節。書けたのは {got_b}。同じ歌詞を長い小節で書くと、ゆったりした歌になります。"
                     "YuE2 には小節の数を指定する入力がないため、YuE2 の書き方で決まります。")
    h_bad = [x for x in ok_rows if not x["h_ok"]]
    both = [x for x in ok_rows if not x["h_ok"] and not x["s_ok"]]
    if h_bad and ss:
        only = len(ok_rows) - len(both)
        lines.append(f"・高さと速さの両方が外れた回: {len(both)} 回" + (f"、どちらか片方だけ外れた回: {only} 回。" if only else "（全部の回で両方外れました）。"))
    eb = [x for x in ok_rows if x.get("e_bad")]
    if eb:
        lines.append(f"・歌い出し・歌い終わりの指定: {n} 回中 {len(eb)} 回が、YuE2 の書いた楽譜で指定どおりではありませんでした（"
                     + "／".join(sorted(set("・".join(x["e_bad"]) for x in eb))) + "）。アプリは楽譜を書き換えないので、使いませんでした。")
    bad = [x for x in stats if x.get("bad")]
    if bad:
        lines.append(f"・楽譜として使えないもの（歌の音がない・書き方が壊れている）: {len(bad)} 回")
    return "\n".join(lines)


# ---------------- 区切りだけ、YuE2 に新しいメロディーを書かせる ----------------
# 2026-11-20: ユーザーの指示。音を機械的にずらすとメロディーが変わってしまうので、YuE2 にその区切りを書き直させる。
# YuE2 は楽譜を頭から順に書くので、その区切りの見出し（% verse など）までの元の楽譜を渡して続きを書かせ、
# その区切りの部分だけを取り出して元の楽譜にはめ込む。後ろの区切りは元のまま
REWRITE_TRIES = 3      # 1 つの区切りで、条件に合うメロディーが出るまで書かせる回数の上限（1 回 40〜90 秒）。ユーザーの指示: 3 回まで（2026-11-22）
SPEED_KEEP = 0.85       # （前の版の名前。今は SPEED_TOL を使う）
SPEED_TOL = 0.15        # 速さの指定があるとき: 目標の速さ（1 秒あたりの音の数）から上下 15% 以内なら使う
SPEED_TOL_KEEP = 0.25   # 速さの指定がないとき: 今の速さから上下 25% 以内なら使う（頼まれていないのに、大きく速く・遅くしない）
REWRITE_UP = (2, 7)    # 「高くする」: 歌の中心が今より何半音上なら合格か（下限, 上限）。「低くする」は符号を逆に
NAME_JA = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "outro": "アウトロ"}


def _marks(lines):
    return [i for i, l in enumerate(lines) if l.startswith("% ")]


def _block(lines, idx):
    """区切り idx の行の範囲（見出しの行から、次の見出しの手前まで）"""
    m = _marks(lines)
    return m[idx], (m[idx + 1] if idx + 1 < len(m) else len(lines))


def _bar_count(block_lines):
    n, voice = 0, None
    for l in block_lines:
        if l.startswith("V:"):
            voice = l.split()[1]
        elif voice == "Vocal" and l.endswith("|") and not re.match(r"^[A-Za-z]:", l):
            for b in l[:-1].split("|"):
                z = re.fullmatch(r"\s*Z([2-4])?\s*", b)
                n += int(z.group(1) or "1") if z else (1 if b.strip() else 0)
    return n


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2


def note_midi(name):
    """"Eb3"・"D#3"・"G#4" のような音名（オクターブ付き）を MIDI 番号に。読めなければ None"""
    m = re.fullmatch(r"\s*([A-Ga-g])([#♯b♭]?)(-?\d)\s*", str(name or ""))
    if not m:
        return None
    pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)
    return 12 * (int(m.group(3)) + 1) + pc


def rewrite_sections(style, lyrics, abc, op, cfg, rng, times):
    """op: {"type": "rewrite", "sections": [区切りの番号], "direction": "up" | "down" | None}。
    選ばれた区切りだけを YuE2 に書き直させた楽譜を返す。条件（高さ・小節の数）に合うものが出なければ RangeMismatch"""
    import abc_chords
    p = load_pipe()
    want = sorted(set(int(i) for i in op.get("sections", [])))
    d = op.get("direction")
    # 書き直す区切りの中で、高さを指定された音（[{"section": 番号, "where": "first" | "last", "note": "Eb3"}]）。
    # 最初の音は YuE2 にその音から書かせる。最後の音は、YuE2 が書いた楽譜がその高さのときだけ使う（アプリは書き換えない）。指定がなければ、高さの目安から決める
    pins = [x for x in (op.get("pin") or []) if isinstance(x, dict)] + \
           [dict(x, where="first") for x in (op.get("starts") or []) if isinstance(x, dict)]
    starts = {str(x.get("section")): x.get("note") for x in pins if x.get("where") == "first"}
    # 歌の入りの位置（[{"section": 番号, "beat": "on" | "off"}]）。on = 表拍（拍の頭）、off = 裏拍（拍の半分あと）
    beats = {str(x.get("section")): x.get("beat") for x in (op.get("beat") or []) if isinstance(x, dict) and x.get("beat") in ("on", "off")}
    ends = {str(x.get("section")): x.get("note") for x in pins if x.get("where") == "last"}
    # 歌の速さの基準にする区切り（[{"section": 書き直す番号, "match": 基準の番号}]）。修正の会話の Claude が曲ごとに決める
    # 速さの指定（[{"section": 書き直す番号, "match": 基準の番号, "factor": 倍率, "reference": 参考曲に合わせるか}]）。
    # 2026-11-23: 「遅くしない」だけを作っていたため「ゆったりに」が効かなかった。速さは「目標に合わせる」1 つの仕組みにした:
    # 目標 = 基準（指定がなければ書き直す区切りの今の速さ・match なら別の区切りの今の速さ・reference なら参考曲の比率）× factor。
    # 速すぎ・遅すぎのどちらも外し、楽譜を書く途中にも両方の向きの枠をかける
    speed_req = {}
    for x in (op.get("speed") or []):
        if isinstance(x, dict) and x.get("section") is not None:
            speed_req[str(int(x["section"]))] = {"match": int(x["match"]) if isinstance(x.get("match"), int) else None,
                                                 "factor": float(x.get("factor") or 1.0), "reference": bool(x.get("reference"))}
    speeds = {k: v["match"] for k, v in speed_req.items() if v["match"] is not None}
    orig_abc = abc
    secs = abc_edit.sections(abc)
    names = {s[0]: s[1] for s in secs}
    cur = {i: _median([q for _, q in v]) for i, v in abc_edit._vocal_by_section(abc).items()}
    done, report = set(), []
    for idx in want:
        if idx in done:
            continue
        name = names[idx]
        lines = abc.split("\n")
        a, b = _block(lines, idx)
        bars = _bar_count(lines[a:b])
        head = "\n".join(lines[:a + 1]) + "\n"   # 見出しの行まで渡して、その区切りの続きを書かせる
        # 2026-11-21: YuE2 には高さを指定する入力がなく、放っておくと今より高く書く（「低め」で 4 回とも +1〜+2 半音だった）。
        # そこで、その区切りの最初の 1 音だけを狙う高さ（主和音の音）で書いて渡し、YuE2 にその音から続けて書かせる
        seed_pitch = None
        if idx in cur:
            tgt = cur[idx] + {"up": 4, "down": -4}.get(d, 0)
            if d not in ("up", "down", "same") and rng and name in rng["targets"]:
                tgt = rng["targets"][name]
            tri = abc_edit.triad(abc_edit._key_of(abc))
            seed_pitch = min((q for q in range(int(tgt) - 6, int(tgt) + 7) if q % 12 in tri), key=lambda q: (abs(q - tgt), q))
            # 2026-11-21: 歌い出しの音をユーザーが指定したとき（「最初の音をレ#から」など）は、その音から始めさせる
            sp = note_midi(starts.get(str(idx)))
            if sp is not None:
                seed_pitch = tgt = sp
            # その区切りの中で最初に歌う音を、歌の行（V: Vocal の次の行）を順に見て探す。
            # 2026-11-21: 最初の 1〜4 小節（最初の歌の行）だけを見ていたので、イントロのように頭が休みの区切りでは
            # 音が見つからず、指定された最初の音（E♭3）を渡さないまま書かせていた（歌い出しがドになった）
            pre, ml = None, None
            key = abc_edit._key_of(abc)
            for j in range(a + 1, b - 1):
                if not lines[j].startswith("V: Vocal"):
                    continue
                mj = next((x for x in range(j + 1, b) if not re.match(r"^[A-Za-z]:", lines[x])), None)
                if mj is None:
                    continue
                bars_ = lines[mj].split("|")
                for bi, bar in enumerate(bars_):
                    mm = next((m for m in abc_edit.TOKEN.finditer(bar) if m.group("note") not in (None, "z")), None)
                    if mm:
                        lead = bar[:mm.start()]
                        bt = beats.get(str(idx))
                        if bt:
                            # 入りの位置を指定されたら、YuE2 に渡す書き出し（最初の音の前の休み）を、表拍・裏拍の位置にして渡す（続きは YuE2 が書く）。
                            # 2026-11-27: 前は 8 分休符を 1 つ足すだけで、元が拍の途中だと指定の位置にならず、YuE2 が書いたあとに
                            # アプリが楽譜の入りを動かしていた。ユーザーの指示「勝手にアプリで直すな」で、書いたあとには動かさない
                            lead = _lead_at_beat(lead, abc, bt)
                        part = abc_edit.rewrite_bar(lead + bar[mm.start():mm.end()], key, key, lambda q: seed_pitch + 12, 0)   # 楽譜は歌を 1 オクターブ上に書く
                        pre, ml = "|".join(bars_[:bi] + [part]), mj
                        break
                if pre is not None:
                    break
            if pre is not None:
                head = "\n".join(lines[:ml]) + "\n" + pre
                log(f"書き直し {name}: 最初の音を {seed_pitch}（MIDI）にして続きを書かせる / 狙い {tgt:.1f}")

        # 歌の速さ（1 秒あたりに歌う音の数）: 元のメロディーより遅くしない。2026-11-21: 小節の数の違いを許したら、
        # 同じ歌詞の A メロを 8 小節 → 16 小節で書き、同じ言葉を倍の長さで歌ってゆったりした（ユーザーの指定は早口）
        # 基準は、ふつうは書き直す区切りの今の速さ。修正の会話の Claude が「speed」で別の区切りを指定したら（例: 1 番の A メロを 2 番と同じ早口に）、
        # 書き直す前の楽譜でのその区切りの速さを基準にする（どの速さにするかは曲ごとに Claude が決める。2026-11-22）
        req_s = speed_req.get(str(idx))
        ref_i = req_s["match"] if req_s and req_s["match"] is not None else idx
        base_abc = abc if ref_i == idx else orig_abc

        def rate_of(a_, i_):
            cs_ = abc_edit.sections(a_)   # 前の区切りを書き直して時刻がずれていても正しく測れるように
            ns_ = abc_edit.section_notes(a_).get(i_) or []
            du_ = (cs_[i_][4] - cs_[i_][3]) if i_ < len(cs_) else 0
            return len(ns_) / du_ if du_ > 0 else 0

        orig_rate = rate_of(base_abc, ref_i)
        speed_basis = "今の速さ" if ref_i == idx else None   # 画面に出す基準の言い方（下で区切りの名前を付ける）
        if req_s and req_s["reference"] and rng and rng.get("rates") and name in rng["rates"]:
            # 参考曲に合わせる: 参考曲の「この区切り ÷ 目印の区切り（サビ。書き直す区切りがサビならAメロ）」の比を、この曲の目印の区切りの速さに掛ける
            # （参考曲は歌声から、この曲は楽譜から数えるので、数そのものではなく比で合わせる）
            anchor = "chorus" if name != "chorus" else "verse"
            a_idx = next((s_[0] for s_ in abc_edit.sections(orig_abc) if s_[1] == anchor and s_[0] not in want), None)
            if a_idx is not None and rng["rates"].get(anchor):
                orig_rate = rate_of(orig_abc, a_idx) * rng["rates"][name] / rng["rates"][anchor]
                speed_basis = "参考曲の比率から出した速さ"
        target_rate = orig_rate * (req_s["factor"] if req_s else 1.0)
        tol = SPEED_TOL if req_s else SPEED_TOL_KEEP
        rate_lo, rate_hi = target_rate * (1 - tol), target_rate * (1 + tol)

        def fast_enough(cand):
            if target_rate <= 0:
                return True, ""
            rate = rate_of(cand, idx)
            return rate_lo <= rate <= rate_hi, f"速さ {rate:.1f} 音/秒（目標 {target_rate:.1f}・{rate_lo:.1f}〜{rate_hi:.1f}）"

        def fits(m, lo, cand):
            if idx not in cur:
                return True, "元の歌がない区切り"
            if d == "same":   # 今と同じくらいの高さ
                return abs(m - cur[idx]) <= 2, f"今より {m - cur[idx]:+.1f} 半音"
            if d in ("up", "down"):
                sg = 1 if d == "up" else -1
                diff = (m - cur[idx]) * sg
                return REWRITE_UP[0] <= diff <= REWRITE_UP[1], f"今より {m - cur[idx]:+.1f} 半音"
            if rng and name in rng["targets"]:
                t = rng["targets"][name]
                far = pitch_range.score_problems(cand, rng, idx)
                if far is not None:
                    return not far and (rng.get("floor") is None or lo >= rng["floor"] - 2), far[0] if far else f"参考曲より {m - t:+.1f} 半音"
                ok = abs(m - t) <= abc_edit.RANGE_OK and (rng.get("floor") is None or lo >= rng["floor"] - 2)
                return ok, f"参考曲より {m - t:+.1f} 半音"
            return abs(m - cur[idx]) <= 2, f"今より {m - cur[idx]:+.1f} 半音"

        # 画面に出す区切りの名前（同じ種類が 2 つ以上あれば「1番の」「2番の」を付ける）と、高さの条件の言い方
        def label_of(i):
            kind = [s[0] for s in secs if s[1] == names.get(i)]
            return (f"{kind.index(i) + 1}番の" if len(kind) > 1 and i in kind else "") + NAME_JA.get(names.get(i), names.get(i) or "")
        label = label_of(idx)
        if d == "same" or not (d in ("up", "down") or (rng and name in rng["targets"])):
            want_txt, base_word, base_h = "今と同じくらいの高さ（今から上下 2 半音以内）", "今", cur.get(idx)
        elif d in ("up", "down"):
            want_txt = f"今より{'高め' if d == 'up' else '低め'}（今より {REWRITE_UP[0]}〜{REWRITE_UP[1]} 半音{'上' if d == 'up' else '下'}）"
            base_word, base_h = "今", cur.get(idx)
        else:
            want_txt, base_word, base_h = f"参考曲と同じくらいの高さ（参考曲から上下 {abc_edit.RANGE_OK} 半音以内）", "参考曲", rng["targets"][name]
        basis = speed_basis or f"{label_of(ref_i)}の今の速さ"
        if req_s and req_s["factor"] != 1.0:
            basis += f"の {req_s['factor']:g} 倍"
        stats = REWRITE_LOG.setdefault(idx, [])
        # 速さを別の区切りに合わせる指定があれば、その区切り（YuE2 自身が書いた楽譜）から枠の数字を取る
        shape, next_mark = None, None
        # 歌い出しを指定して、高さは参考曲に合わせるとき（2026-11-22: 2 つが両立しなかった）も、枠をかける。
        # 速さの指定がなければ、細かさ（小節の数・音の長さ）の基準はその区切り自身の今の楽譜
        pin_ref = base_word == "参考曲" and note_midi(starts.get(str(idx))) is not None
        if req_s or pin_ref:
            bl = base_abc.split("\n")
            ra, rb = _block(bl, ref_i)
            vlines = [bl[k + 1] for k in range(ra, rb - 1) if bl[k].startswith("V: Vocal")]
            shape = abc_chords.section_shape(base_abc, vlines)
            # 目標の速さから: 小節の数 = 今の音の数（歌詞はほぼ同じ）÷（目標の速さ × 1 小節の秒数）、1 小節あたりの音の数 = 目標 ±15%
            bpm_ = float((re.search(r"^Q:\s*1/4=(\d+(?:\.\d+)?)", abc, re.M) or [None, 120])[1])
            bar_sec = 4 * 60.0 / bpm_
            n_cur = len(abc_edit.section_notes(abc).get(idx) or []) or len(abc_edit.section_notes(base_abc).get(ref_i) or [])
            if target_rate > 0 and n_cur:
                per_bar = target_rate * bar_sec
                shape["bars"] = max(1, int(round(n_cur / per_bar)))
                # 枠は判定（±15%）の半分の幅にする。YuE2 は枠の端（少ない側）で書きがちで、区切りの最後の小節は音が減るため、
                # 判定と同じ幅だと速さが目標の下限を割る（2026-11-23: 目標 5.2・枠 8〜12 で、3 回とも 4.1〜4.2 音/秒）
                shape["bar_notes"] = (max(1, int(round(per_bar * (1 - SPEED_TOL / 2)))), max(1, int(round(per_bar * (1 + SPEED_TOL / 2)))))
                shape["note_max"], shape["rest_max"] = None, None   # 長い音・休みの上限は、1 小節あたりの音の数で決まる（両方の向き）
            next_mark = names.get(idx + 1)
            shape["key"] = abc_edit._key_of(abc)
            if base_word == "参考曲":
                # 高さは参考曲に合わせる指定: 歌の音を参考曲の音域の中だけで書かせる（判定と同じ基準。2026-11-22: 歌い出しを
                # レ#にすると、YuE2 はそこから上がらずに低いまま続け、参考曲より 3 半音低く・一番低い音が G#2 になって 3 回とも落ちた。
                # 参考曲もレ#から歌い出して上がっていくので、歌い出しと音域は両立する）
                if rng.get("floor") is not None:
                    shape["pitch_lo"] = rng["floor"] - 2
                shape["pitch_hi"] = rng["targets"][name] + 5
                shape["center"], shape["center_tol"] = rng["targets"][name], abc_edit.RANGE_OK
                shape["pitch"] = pitch_range.shape(rng, name, shape["key"])   # 音の内訳があれば、割合と 2 小節ごとの高さも守らせる
                if shape["pitch"]:
                    shape["pitch_hi"] = shape["pitch"]["top"]
            log(f"書き直し {name}: 速さの目標 {target_rate:.1f} 音/秒（{basis}）で書かせる（小節 {shape['bars']}・1 小節の音 {shape.get('bar_notes')}）"
                + (f"・音の高さ {shape.get('pitch_lo')}〜{shape.get('pitch_hi')}（MIDI）" if shape.get("pitch_hi") else ""))
        got = None
        # 2026-11-24: 歌のない区切りは「何を変えるか」が歌のメロディーではないだけで、同じ書き直しの仕組みで扱う（イントロ専用の仕組みは作らない）
        instrumental = idx not in cur
        for k in range(REWRITE_TRIES):
            seed = random.randrange(2 ** 31)
            req = p._request(style, lyrics, cot="full", seed=seed, cfg_scale=cfg)
            try:
                if shape is not None:
                    # 速さを別の区切りに合わせる指定: その区切りと同じ細かさ・小節の数の枠の中で書かせる
                    new = abc_chords.limited_abc(p, req, head, shape, next_mark, seed, log)[0]
                else:
                    new, _ = _write_score(p, req, head, seed)
                nl = new.split("\n")
                na, nb = _block(nl, idx)
                blk = nl[na:nb]
                nbars = _bar_count(blk)
                cand = abc_edit.fix_broken_ties("\n".join(lines[:a] + blk + lines[b:]))
                abc_tools.parse(cand)
                if instrumental:
                    # 歌のない区切り（イントロ・間奏・アウトロ）: 歌の高さ・速さの判定はない。楽器のメロディーとコードを YuE2 が書き直したものを使う
                    log(f"書き直し {name}（{k + 1}回目）: 歌のない区切りを書き直しました / 小節 {nbars}（元 {bars}）")
                    got = (cand, blk, "歌のない区切り", k + 1)
                    if nbars != bars:
                        times["rewrite_bars_changed"] = True
                    break
                v = abc_edit._vocal_by_section(cand).get(idx)
                if not v:
                    log(f"書き直し {name}（{k + 1}回目）: 歌の音がない")
                    stats.append({"bad": "歌の音がない"})
                    continue
                med = _median([q for _, q in v])
                low = min(q for _, q in v)
                ok, why = fits(med, low, cand)
                floor_bad = bool(base_word == "参考曲" and rng.get("floor") is not None and low < rng["floor"] - 2)
                center_bad = bool(not ok and (not floor_bad or (base_word == "参考曲" and abs(med - base_h) > abc_edit.RANGE_OK)))
                ok2, why2 = fast_enough(cand)
                c_cs, c_ns = abc_edit.sections(cand), abc_edit.section_notes(cand).get(idx) or []
                c_dur = c_cs[idx][4] - c_cs[idx][3]
                # 歌い出しの高さ・入りの位置・歌い終わりの高さの指定: YuE2 が書いた楽譜がそうなっているかだけを見る（アプリは書き換えない）
                e_bad = []
                sp_, ep_, bt_ = note_midi(starts.get(str(idx))), note_midi(ends.get(str(idx))), beats.get(str(idx))
                if sp_ is not None and c_ns and c_ns[0][1] != sp_:
                    e_bad.append(f"歌い出しの高さ {_nn(c_ns[0][1])}（指定 {_nn(sp_)}）")
                if bt_ and c_ns and abc_edit.first_beats(cand).get(idx) != bt_:
                    e_bad.append(f"入り {BEAT_JA[abc_edit.first_beats(cand).get(idx)]}（指定 {BEAT_JA[bt_]}）")
                if ep_ is not None and c_ns and c_ns[-1][1] != ep_:
                    e_bad.append(f"歌い終わりの高さ {_nn(c_ns[-1][1])}（指定 {_nn(ep_)}）")
                stats.append({"diff": round(med - base_h, 1) if base_h is not None else 0.0, "h_ok": ok, "s_ok": ok2,
                              "rate": len(c_ns) / c_dur if c_dur > 0 else 0, "bars": nbars,
                              "floor_bad": floor_bad, "center_bad": center_bad, "low": low, "e_bad": e_bad,
                              "far": why if not ok and not why.startswith(("参考曲より", "今より")) else ""})
                ok, why = ok and ok2 and not e_bad, (f"{why} / {why2}" if why2 else why) + (f" / {'・'.join(e_bad)}" if e_bad else "")
            except Exception as e:
                log(f"書き直し {name}（{k + 1}回目）: 楽譜を使えない {str(e)[:200]}")
                stats.append({"bad": str(e)[:100]})
                continue
            log(f"書き直し {name}（{k + 1}回目）:", "合った" if ok else "合わない", why, f"/ 小節 {nbars}（元 {bars}）")
            if ok:
                got = (cand, blk, why, k + 1)
                if nbars != bars:
                    # 2026-11-20: 歌詞を変えると、YuE2 は元と違う小節の数で書くことが多い（16 / 元 14 で 4 回とも捨てて失敗した）。
                    # 小節の数が変われば、その区切りだけを元の音に差し替えることはできないので、曲全体を音にし直す（楽譜はほかの区切りも元のまま）
                    times["rewrite_bars_changed"] = True
                break
        if not got:
            ref_lines = (abc if ref_i == idx else orig_abc).split("\n")
            ref_bars = _bar_count(ref_lines[slice(*_block(ref_lines, ref_i))])
            raise RangeMismatch(_rewrite_fail_text(label, want_txt, base_word, (rate_lo, rate_hi, target_rate) if target_rate > 0 else None, basis, stats, ref_bars,
                                                   floor=rng.get("floor") if base_word == "参考曲" and rng else None))
        abc, blk, why, n = got
        # 2026-11-27: ここで、YuE2 が書いた楽譜の歌い出しの高さ・入りの位置・歌い終わりの高さを、アプリが指定どおりに書き換えていた。
        # ユーザーの指示「勝手にアプリで直すな」で、書き換えずに、合わない楽譜は使わない（上の候補の判定で外す）ようにした
        done.add(idx)
        report.append({"区切り番号": idx, "区切り": name, "高さ": why, "書かせた回数": n, "参考曲に合わせた": base_word == "参考曲"})
        # （前は、元の楽譜で同じメロディーだった区切り（1 番と 2 番の A メロなど）を、アプリが同じ新しいメロディーにそろえていた。
        #   2026-11-29 ユーザー「同じにするか否かは YuE2 に委ねて」。区切りごとに YuE2 に書かせ、前の区切りを見て似せるかは YuE2 が決める）
    times.setdefault("rewrite", []).extend(report)   # 書き直しの操作が 2 つ以上あっても、全部の記録を残す
    return abc


def adjusted_range(rng, adjust):
    """参考曲の高さ（rng）に、修正の指示（adjust: {"free": bool, "parts": {区切りの名前 or "all": 半音}}）を当てたもの。合わせないなら None"""
    if not rng or (adjust or {}).get("free"):
        return None
    parts = (adjust or {}).get("parts") or {}
    allv = int(parts.get("all", 0))
    targets = {k: int(v) + allv + int(parts.get(k, 0)) for k, v in rng["targets"].items()}
    floor = rng.get("floor")
    if floor is not None:
        floor += allv + min([0] + [int(v) for k, v in parts.items() if k != "all"])   # 下げた区切りがあれば、最低音もその分下げる
    hist = pitch_range.shifted(rng.get("hist"), lambda n: allv + int(parts.get(n, 0)))
    only = pitch_range.clean_only(adjust["only"]) if (adjust or {}).get("only") else rng.get("only")   # 高さを合わせる区切り（指示がなければ、前の指定を引き継ぐ）
    return {"targets": targets, "floor": floor, **({"hist": hist} if hist else {}), **({"only": only} if only else {})}


def voice_range(wav, meta, rng, only=None):
    """できた歌声の高さが、参考曲と違う区切り（日本語の文）。空なら合格（pitch_range.voice_problems）。音は書き換えない"""
    if not (rng or {}).get("hist"):
        return []
    import keyjudge
    M, kj = _KEY_CACHE[wav]
    notes = [(float(n[0]), float(n[1]), int(n[2])) for n in keyjudge.ear_notes(M, int((kj.get("longest") or kj)["scale_root"]))]
    key = meta["key"] + ("m" if meta.get("scale") == "minor" else "") if meta.get("key") else pitch_range.key_at(meta["abc"]) or "C"
    bad = pitch_range.voice_problems(notes, rng, key, meta.get("lyric_timing"), meta.get("abc"), only, meta.get("section_keys"))
    log("歌声の高さの確かめ:", "／".join(bad) or "参考曲と合った")
    return bad[:1]   # 画面に出す理由は 1 つだけ。残りは記録に残す


TOK_RATE = 25            # YuE2 の音の記号は 1 秒に 25 個（48000 Hz ÷ 1920）
STEP_BUDGET_USD = 0.30   # 途中で確かめるとき、同じ歌い出しの作り直しに使ってよい GPU の料金（ドル）。超えたら失敗にする
                         # （2026-11-28 ユーザー「回数ではなく、0.3 ドル使っても同じ箇所で修正を繰り返していたら失敗判定に」）
STEP_MAX_TRIES = 40      # 料金が測れないときの安全のための上限（ふつうは料金の上限が先に来る）
# GPU の 1 秒あたりの料金（ドル。Modal の料金表 2026-11-28 に確かめた値）。名前に含まれる文字で選ぶ
GPU_USD_PER_SEC = [("H100", 0.001097), ("A100", None), ("L40S", 0.000542), ("A10", 0.000306), ("L4", 0.000222), ("T4", 0.000164)]


def gpu_usd_per_sec():
    """今の GPU の 1 秒あたりの料金（ドル）。分からなければ L40S の料金（今使っている GPU）"""
    try:
        name = torch.cuda.get_device_name(0)
        for key, usd in GPU_USD_PER_SEC:
            if key in name:
                if key == "A100":
                    return 0.000694 if torch.cuda.get_device_properties(0).total_memory > 50 * 1024 ** 3 else 0.000583
                return usd
    except Exception:  # noqa: BLE001
        pass
    return 0.000542
STEP_CUT = 6.0           # 楽譜の上で区切りが始まる位置の何秒先まで作ってから確かめるか（YuE2 の歌は楽譜より 1.2〜2.9 秒早い）


def librosa_note(m):
    import librosa
    return librosa.midi_to_note(int(m))


STEP_EXTEND = 3          # 歌い出しのあとに十分な音がないとき、作り足して確かめ直す上限
STEP_MARGIN = 4.0        # 見つかった歌い出しのあとに、これだけの秒数の音がなければ、作り足して確かめ直す
STEP_MAX_TAIL = 12.0     # 見つかった歌い出しのあとに、これより長く音があれば、短く切り直して確かめ直す


def stable_entry_check(upto, end0, meta, idx, want, bpm):
    """途中までの音で歌い出しを確かめる。(合ったか, 結果, 確かめた回数)
    まず楽譜の上で区切りが始まる位置の STEP_CUT 秒先まで作って確かめる。見つかった歌い出しのあとの音が STEP_MARGIN 秒より短い
    （本物の歌い出しがもっと後ろにあって、手前の別の音を取り違えているかもしれない）か、STEP_MAX_TAIL 秒より長い（当てはめがずれる）ときは、
    見つかった所の STEP_CUT + 1 秒先で切り直して確かめ直す。
    2026-11-28 に残っている修正の出力で確かめたこと:
      ・楽譜の開始 + 6 秒で切ると、22 か所中 20 か所で曲全体での答えと同じ。違った 2 か所は、前の区切りの歌詞がはみ出して本物の歌い出しが
        切った所より後ろにあり、切った所の 0.6〜3 秒手前の音を取り違えていた
      ・音を長く足すほど（歌詞は歌い出しの行までなので）当てはめがずれ、答えが行ったり来たりした。音は必要以上に長くしない
    upto(秒) は、その秒まで作った音のファイル・実際の長さ・曲が終わったか を返す"""
    end, r0, ok = end0, {}, False
    for k in range(STEP_EXTEND + 1):
        wav, real_end, ended = upto(end)
        ok, rs = check_entry_partial(wav, meta, idx, want, bpm)
        r0 = rs[0] if rs else {}
        t_ = r0.get("_onset") or r0.get("_t0") or r0.get("秒")
        if ended:
            return ok, r0, k + 1   # 曲の終わりまで作った（これ以上足せない）
        if t_ is None:
            end = real_end + STEP_CUT
            continue
        if float(t_) > real_end - STEP_MARGIN or real_end - float(t_) > STEP_MAX_TAIL:
            # 歌い出しのあとの音が短すぎる（本物はもっと後ろかもしれない）か、長すぎる（歌詞は歌い出しの行までなので当てはめがずれる）。
            # 見つかった所の STEP_CUT + 1 秒先で切り直して確かめ直す
            # （2026-11-28: YuE2 が楽譜より 25 秒早く歌った回で、歌い出しのあとに 31 秒の音が付き、7 秒後ろの別の音を取り違えた）
            nxt = float(t_) + STEP_CUT + 1.0
            if abs(nxt - real_end) < 0.5:
                return ok, r0, k + 1
            end = nxt
            continue
        return ok, r0, k + 1
    r0 = dict(r0, 結果="作り足しても、歌い出しのあとに十分な音がそろわなかった")
    return False, r0, STEP_EXTEND + 1


class StepwiseFailed(Exception):
    """途中で確かめながら作ったが、ある歌い出しの作り直しに STEP_BUDGET_USD ドル使っても指定どおりにならなかった"""


def _partial_audio(p, plan, tokens):
    """音の記号の途中までを音にする（曲全体を音にするときと同じ方法・同じ乱数）。48kHz の音"""
    from yue2.pipeline import SemanticResult
    from yue2.nar import synthesize as nar_synth
    gc.collect(); torch.cuda.empty_cache()
    if big_gpu():
        lat = p.synthesize(SemanticResult(plan, list(tokens), {}, False))
    else:
        torch.cuda.set_per_process_memory_fraction(1.0, 0)
        model = p._load_model(for_nar=True)
        lat = nar_synth(model, plan.prefix, list(tokens), plan.request.seed, steps=p.generation_config.ode_steps,
                        context=p.generation_config.context, offload_ar=True, query_chunk_size=512).detach().float().cpu().numpy()
        del model
    audio = p.decode(lat)
    del lat
    gc.collect(); torch.cuda.empty_cache()
    return audio


def _gen_more(p, req, plan, kept, n_more, seed):
    """kept（音の記号）の続きを n_more 個まで作る（n_more が None なら曲の終わりまで）。(新しく作った記号, 曲が終わったか)"""
    import dataclasses
    from yue2.protocol import CODEC_OFFSET, negative_prefix, resolve_sampling
    samp = resolve_sampling(None, p.generation_config.semantic)
    k = [int(x) + CODEC_OFFSET for x in kept]
    left = max(samp.min_tokens + 1, samp.max_tokens - len(kept))
    samp = dataclasses.replace(samp, max_tokens=min(left, n_more) if n_more else left,
                               min_tokens=min(samp.min_tokens, n_more - 1) if n_more else samp.min_tokens)
    neg = negative_prefix(req, p.tokenizer, plan.abc_ids) if req.guidance != 1 else None
    ids, _timing, trunc = p._generate(plan.prefix + k, samp, seed, "semantic",
                                      negative=(neg + k) if neg is not None else None, cfg_scale=req.guidance,
                                      legacy_off=req.cot == "off")
    return [int(x) - CODEC_OFFSET for x in ids], not trunc


def _stepwise_semantic(p, req, plan, lyrics, targets, bpm, keep_tokens=None, spent_by=None, st_log=None):
    """歌い出しを 1 か所ずつ確かめながら、音の記号を曲の終わりまで作る。(SemanticResult か None, 記録)
    同じ歌い出しの作り直しに STEP_BUDGET_USD ドル使っても合わなければ止める"""
    from yue2.pipeline import SemanticResult
    abc = plan.abc
    spent_by = {} if spent_by is None else spent_by   # 歌い出しごとに使った料金
    secs = abc_edit.sections(abc)
    sung = lyric_sections(lyrics, abc)
    order = []
    for idx, want in targets.items():
        j = next((i for i, *_ in secs if i >= idx and i in sung), None)
        if j is not None:
            order.append((secs[j][3], idx, want))
    order.sort()
    kept = list(keep_tokens or [])
    st_log = [] if st_log is None else st_log
    rng_ = random.Random(req.seed + len(st_log))
    for start, idx, want in order:
        n_cut = int((start + STEP_CUT) * TOK_RATE)
        if len(kept) >= n_cut:
            continue   # 前の回からそのまま使う部分に、この歌い出しが入っている（そこは前の回で合っていた）
        base = list(kept)   # この歌い出しを作り直すときに戻る所
        ok_ = False
        t_start, usd_rate, t_ = time.time(), gpu_usd_per_sec(), 0
        while t_ < STEP_MAX_TRIES:
            spent = spent_by.get(idx, 0.0) + (time.time() - t_start) * usd_rate   # この歌い出しの作り直しに使った GPU の料金（ドル）
            if t_ > 0 and spent >= STEP_BUDGET_USD:
                st_log.append({"区切り": idx, "結果": f"同じ歌い出しの作り直しに {spent:.2f} ドル使っても合わなかった", "使った料金": round(spent, 3)})
                break
            t_ += 1
            s_ = rng_.randrange(2 ** 31)
            t0 = time.time()
            new, ended = _gen_more(p, req, plan, base, n_cut - len(base), s_)
            toks = base + new
            if ended and len(toks) < n_cut:
                st_log.append({"区切り": idx, "回": t_, "結果": "歌い出しの前に曲が終わった"})
                continue
            wav = f"{OUT}/_step.wav"
            meta = {"lyrics": lyrics, "abc": abc}
            st_ = {"toks": toks, "ended": ended, "n": 0}

            def upto(end_sec):
                # end_sec 秒まで音の記号を作り足して音にする（作り足した記号は、この回の続きとしてそのまま使う）
                need = int(end_sec * TOK_RATE) - len(st_["toks"])
                if need > 0 and not st_["ended"]:
                    more, st_["ended"] = _gen_more(p, req, plan, st_["toks"], need, s_)
                    st_["toks"] = st_["toks"] + more
                # 確かめに使う音は end_sec 秒まで（短く切り直すときは、作った記号は残したまま、音だけ短くする）
                n_ = min(len(st_["toks"]), int(end_sec * TOK_RATE))
                sf.write(wav, _partial_audio(p, plan, st_["toks"][:n_]), SR)
                # 確かめに使った音を残す（あとで聴いて、測り方が正しいか確かめるため。2026-11-29: 残していなかったので確かめられなかった）
                st_["n"] += 1
                subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k",
                                f"{OUT}/edit_try_step_s{idx}_{sum(1 for x in st_log if x.get('回')) + 1:02d}_{st_['n']}.mp3"], check=False)
                return wav, n_ / TOK_RATE, st_["ended"] and n_ >= len(st_["toks"])
            ok_, r0, n_chk = stable_entry_check(upto, n_cut / TOK_RATE, meta, idx, want, bpm)
            toks = st_["toks"]
            # （2026-11-29 に 1 回だけ、途中までの音と最後まで作った音の判定を比べた。原因の特定が済んだので外した）
            st_log.append({"区切り": idx, "回": t_, "合った": ok_, "確かめた回数": n_chk, "言葉": r0.get("言葉"), "秒": r0.get("秒"), "高さ": r0.get("高さ"),
                           "拍": r0.get("拍"), "かかった秒": round(time.time() - t0)})
            log(f"途中の確かめ（区切り {idx}・{t_} 回目）:", json.dumps(st_log[-1], ensure_ascii=False))
            if not ok_:   # 外れた回だけ「N回目：〜ため失敗」を書き、その手前からの作り直しを次の回として数える
                progress(f"{cur_att()}回目：歌い出し「{r0.get('言葉') or '-'}」が {r0.get('高さ') or '-'}・{r0.get('拍') or '-'}になりました")
                progress(composing(next_att()), kind="start")
            if ok_:
                kept = toks
                break
            # 外れたら、外れた歌い出しの 1.5 秒手前まではそのまま使い、その先から作り直す（2 回続けて外れたら、前の歌い出しの所まで戻る）
            # 回ごとに交互に: 外れた歌い出しの 1.5 秒手前から作り直す回と、前の歌い出しの所まで戻って作り直す回
            on_ = r0.get("_onset") or r0.get("_t0")
            if on_ and t_ % 2 == 1 and (on_ - 1.5) * TOK_RATE > len(kept):
                base = toks[:int((on_ - 1.5) * TOK_RATE)]
            else:
                base = list(kept)
        try:
            os.remove(f"{OUT}/_step.wav")
        except OSError:
            pass
        if not ok_:
            return None, st_log
    new, _ended = _gen_more(p, req, plan, kept, None, rng_.randrange(2 ** 31))
    return SemanticResult(plan, kept + new, {}, False), st_log


def render(style, lyrics, seed, abc=None, head=None, cfg=CFG, chords=None, melody_shift=0, range_target=None, keep_tokens=None, stepwise=None, section_keys=None, synth=None):
    """abc があればその楽譜で、なければ head（冒頭）に続けて YuE2 に楽譜を書かせてから、音にする。(音, 楽譜, 時間)"""
    from yue2.pipeline import SymbolicPlan
    from yue2.protocol import token_prefixes
    from yue2.nar import synthesize as nar_synth
    p = load_pipe()
    times = {}
    t = time.time()
    if abc is not None or head is None:
        req = p._request(style, lyrics, cot="full", seed=seed, abc=abc, cfg_scale=cfg)
        plan = p.plan(request=req)
        abc = plan.abc
    elif section_keys:   # {"key", "scale", "plan"}: 区切りごとにキーを変える（2026-12-25）
        req, abc, plan = _write_score_keys(p, style, lyrics, seed, cfg, head, section_keys["key"], section_keys["scale"], section_keys["plan"], range_target, times, section_keys.get("speed"), section_keys.get("rounds"))
    elif chords and _constrained(p, style, lyrics, seed, cfg, head, chords, times):
        req, abc, plan = times.pop("_result")
    else:
        req = p._request(style, lyrics, cot="full", seed=seed, cfg_scale=cfg)
        # 参考曲があれば、高さの枠の中で書かせる（2026-12-04）。なければ YuE2 の書くまま
        abc, plan = _write_score_ranged(p, req, head, seed, range_target) if range_target else _write_score(p, req, head, seed)
        # 2026-12-02: ユーザー「YuE2 が作ったものに対してアプリが勝手に手直ししてるならやめて」。
        # 前は、YuE2 が書いた楽譜の歌の高さを参考曲の音域に合わせて動かし、歌い出しをド・ミ・ソに直していた（_fit_to_reference）。今は呼ばない
        if range_target:   # 2026-12-02: 書き換えずに確かめ、外れていれば YuE2 に書き直させる形にして戻した
            abc, plan = _fit_to_reference(p, style, lyrics, seed, cfg, head, req, abc, plan, range_target, times)
    if melody_shift and abc and not range_target and False:   # 2026-12-02: 同じ理由で、YuE2 が書いたメロディを下げる直しも呼ばない
        # YuE2 が書いた楽譜の歌のメロディを、音にする前にキーの音階に沿って下げる（伴奏とコードはそのまま）
        # 2026-11-16: YuE2 は言葉で「中低音」と伝えても、参考曲より 3〜6 半音高いメロディを書いたため
        abc = abc_edit.shift_melody(abc, [x[0] for x in abc_edit.sections(abc)], melody_shift)
        req = p._request(style, lyrics, cot="full", seed=seed, abc=abc, cfg_scale=cfg)
        plan = p.plan(request=req)
        times["melody_shift"] = melody_shift
    times["score"] = time.time() - t
    t = time.time()
    if stepwise and stepwise.get("targets"):
        # 歌い出しの指定がある区切りごとに、歌い出しの少し先まで作ったらその場で音にして確かめ、合っていれば続きを作る。
        # 外れていれば、その歌い出しの手前から乱数を変えて作り直す（同じ歌い出しの作り直しに STEP_BUDGET_USD ドル使ったら失敗）。
        # 2026-11-28: ユーザーの了承「1 の方向で進めて」。最後まで作ってから確かめて捨てていたのを、外れた所だけ作り直す形にした
        sem, st_log = _stepwise_semantic(p, req, plan, lyrics, stepwise["targets"], stepwise["bpm"], keep_tokens)
        times["stepwise"] = st_log
        if sem is None:
            raise StepwiseFailed(st_log)
    elif keep_tokens:
        # 前の回の音の記号（semantic）を、外れた歌い出しの少し手前までそのまま使い、その先だけを作り直させる。
        # 2026-11-23: 曲全体を音にし直すと、YuE2 が曲全体を作り直すので、合っていた別の歌い出しが外れた（3 回以内にそろわなかった）
        import dataclasses
        from yue2.protocol import CODEC_OFFSET, negative_prefix, resolve_sampling
        from yue2.pipeline import SemanticResult
        samp = resolve_sampling(None, p.generation_config.semantic)
        kept = [int(x) + CODEC_OFFSET for x in keep_tokens]
        samp = dataclasses.replace(samp, max_tokens=max(samp.min_tokens + 1, samp.max_tokens - len(kept)))
        neg = negative_prefix(req, p.tokenizer, plan.abc_ids) if req.guidance != 1 else None
        ids, s_timing, s_trunc = p._generate(plan.prefix + kept, samp, req.seed, "semantic",
                                             negative=(neg + kept) if neg is not None else None, cfg_scale=req.guidance,
                                             legacy_off=req.cot == "off")
        sem = SemanticResult(plan, list(keep_tokens) + [int(x) - CODEC_OFFSET for x in ids], s_timing, s_trunc)
        times["kept_tokens"] = len(keep_tokens)
    else:
        sem = p.generate_semantic(plan)
    times["semantic"] = time.time() - t
    sem_tokens = list(sem.tokens)
    if synth:   # {"style", "seed"}: 音にするときだけ、元の曲の曲調の指示と乱数を使う（BGM の「ここから先」の修正で、残した部分の音を元の曲とそろえる）
        from yue2.pipeline import SemanticResult
        sem = SemanticResult(p.plan(request=p._request(synth["style"], lyrics, cot="full", seed=synth["seed"], abc=abc, cfg_scale=cfg)), sem_tokens, {}, False)
    gc.collect(); torch.cuda.empty_cache()
    t = time.time()
    if not big_gpu():
        torch.cuda.set_per_process_memory_fraction(1.0, 0)

    def to_latent(chunk):
        if chunk is None:
            return p.synthesize(sem)   # 公式の標準の方法
        # T4 では注意機構の計算を小分けにし、使わない部分は CPU に逃がしてメモリを節約する
        return nar_synth(p._load_model(for_nar=True), sem.plan.prefix, sem.tokens, sem.plan.request.seed, steps=p.generation_config.ode_steps,
                         context=p.generation_config.context, offload_ar=True, query_chunk_size=chunk).detach().float().cpu().numpy()
    lat = smaller(to_latent, ((None,) if big_gpu() else ()) + (512, 256, 128, 64), "音にする計算")
    times["synth"] = time.time() - t
    t = time.time()
    core0 = p.vae_core_frames

    def to_audio(core):
        p.vae_core_frames = core
        return p.decode(lat)
    try:
        audio = smaller(to_audio, [core0 // d for d in (1, 2, 4, 8)], "音の仕上げ")
    finally:
        p.vae_core_frames = core0
    times["vae"] = time.time() - t
    del sem, lat
    if not big_gpu() and p._model is not None:
        p._model.to("cpu")   # T4（15GB）では、このあとの聞き取り・判定に場所を空ける。次に使う時は _load_model が戻す
    gc.collect(); torch.cuda.empty_cache()
    out_t = {k: (round(v) if isinstance(v, (int, float)) else v) for k, v in times.items()}
    out_t["_sem_tokens"] = sem_tokens   # 次の回に、手前の部分をそのまま使うため（保存する前に取り除く）
    out_t["_tok_rate"] = len(sem_tokens) / max(1e-6, len(audio) / SR)   # 1 秒あたりの音の記号の数（save と同じ長さの数え方）
    return audio, abc, out_t


_KEY_CACHE = {}   # 判定した曲の、キーの判定に使った測定（add_timing で外れ音の場所を歌詞で付けるのに使う）


def key_judge(stems, sr):
    """耳に近いキーの判定（keyjudge.py。曲全体で判定し、歌声の転調・外れ音も含む）。Essentia は使わない
    （2026-12-05: Essentia はゴールデンタイムラバーの歌声を C マイナーと誤判定した。新しい判定は 8 曲でユーザーの耳と一致）"""
    import librosa
    import keyjudge
    to = lambda a, r: librosa.resample(np.asarray(a, dtype=np.float32), orig_sr=sr, target_sr=r)
    acc = sum(stems[k] for k in ("other", "guitar", "piano") if k in stems)   # 曲分離アプリ（key_analysis.judge_key）と同じ
    v16 = to(stems["vocals"], 16000)
    # 歌声だけの判定に使う歌声の高さ（RMVPE）は、今の判定の測定と同時に裏で読む（曲分離アプリ key_analysis.judge_key と同じ）
    vp = {}
    th = None
    try:
        import vocal_pitch
        th = vocal_pitch.start(v16, int(len(v16) / 16000 / keyjudge.HOP) + 1)
    except Exception as e:
        vp["err"] = e
    M = keyjudge.measure(v16, to(stems["bass"], 16000), to(acc, 22050))
    M["vocals16"] = v16   # 歌詞の位置合わせで使い回す
    kj = keyjudge.judge(M)
    # 曲の構成（sections.py。music-separator と同じ）を推定して、長調・短調をサビで決め、区切りごとの長調・短調（例: A メロだけ F マイナー）も出す
    # （2026-12-06: 構成を使わないと、アイムアビリーバーが伴奏に引っぱられて C マイナーと判定された。曲分離アプリと同じ判定にそろえる）
    try:
        import sections
        s22 = {k: to(v, 22050) for k, v in stems.items()}
        bd = sections.downbeats(s22)   # 拍は「!」の図のバーにも使うので M に残す（estimate の中で読むものと同じ）
        if bd is not None:
            M["bt_beats"], M["bt_downbeats"] = bd
        kj["sections"] = sections.estimate(s22, M, kj)
        keyjudge.apply_sections(M, kj, kj["sections"])
    except Exception as e:
        print("曲の構成を推定できませんでした:", e, flush=True)
    # 表示するキーと転調は歌声だけの判定（曲分離アプリと同じ関数 keyjudge.use_vocal_only。歌声と楽器を合わせた判定は kj["combined"] に残す）
    vm_ = None
    if th is not None:
        try:
            import vocal_pitch
            vm_ = vocal_pitch.result(th)
            if vm_ is not None:
                M["rm"] = vm_   # 「!」の図のバーにも使う
        except Exception as e:
            vp["err"] = e
    keyjudge.use_vocal_only(M, kj, kj.get("sections"), vm_, vp.get("err"))
    return M, kj


def judge(wav, key, scale, bpm, keys_plan=None, abc=None, lyrics=None):
    """keys_plan（区切りごとのキー）があれば、キーの合否は曲全体の一番長いキーではなく、区切りごとの歌声の高さで決める（section_keys.judge_voice）"""
    import keyjudge
    from vocal_check import separate_for_key, ratio_from_stems
    _, _, _, b = analyze(wav)   # BPM は Essentia のまま（キーは使わない）
    # キーの判定は、曲分離アプリと同じ 6 つに分けた音で行う（2026-12-06: 4 つに分けた音では 8 曲 × 2 通り中 4 回誤った
    # （イマジネーションに余分な B♭ MAJOR、Into the Frontier が E MINOR、ゴールデンタイムラバーの F MINOR が出ない）。
    # 6 つに分けた音では 8 曲 × 4 通りすべて正解）
    stems, sr = separate_for_key(wav)
    vr = ratio_from_stems(stems, sr)
    M, kj = key_judge(stems, sr)
    _KEY_CACHE[wav] = (M, kj)
    # 表記（key_label）はキーを出てきた順に並べる。指定のキーで歌えているかは、一番長く歌っているキーで見る（kj["longest"]。2026-12-24）
    kl = kj.get("longest") or kj
    k = keyjudge.ASCII[kl["key"]["tonic"]]
    s = kl["key"]["mode"]
    novoc = kj.get("no_vocals") or kj.get("vocal_failed")   # 歌声が検出できない・読めない: 歌声だけのキー判定ができないので不合格
    ok_key = not novoc and (key is None or (abc_edit.tonic(k) == abc_edit.tonic(key) and s == scale))
    if not ok_key and not novoc and kl["key"].get("ambiguous"):
        # 長調・短調を決められなかった（例: G MAJOR / E MINOR）: 指定がどちらの候補でも合格にする
        r0 = kl["scale_root"]
        cand = {(r0, "major"), ((r0 + 9) % 12, "minor")}
        ok_key = (abc_edit.tonic(key) % 12, scale) in cand
    rows = None
    if keys_plan and not novoc:
        notes = [(float(n[0]), float(n[1]), int(n[2])) for n in keyjudge.ear_notes(M, int(kl["scale_root"]))]
        ok_key, rows = skeys.judge_voice(abc, notes, keys_plan, key + ("m" if scale == "minor" else ""), lyrics)
        log("区切りごとのキーの判定:", json.dumps(rows, ensure_ascii=False))
    ok_bpm = bpm is None or abs(b - bpm) <= 3
    fails = []   # 何で落ちたか（画面にそのまま出す）
    if rows is not None:
        fails += [f"{r['区切り']}のキーが違いました（指定は {r['キー']} です）" for r in rows if not r["合った"]] or ([] if ok_key else ["キーを確かめる区切りがありませんでした"])
    elif not ok_key:
        fails.append("歌声が検出できず、キーを判定できませんでした" if kj.get("no_vocals") else "歌声の高さを読めず、キーを判定できませんでした" if kj.get("vocal_failed")
                     else f"キーが {kj['label']} になりました（指定は {key} {scale} です）")
    if not ok_bpm:
        fails.append(f"BPM が {b} になりました（指定は {bpm} です）")
    if vr < 0.2:
        fails.append(f"歌声の割合が {vr * 100:.0f}%で、歌がほとんど入っていませんでした")
    return ok_key and ok_bpm and vr >= 0.2, {"key_ok": bool(ok_key), "key_judged": f"{k} {s}", "key_label": kj["label"], "key_result": keyjudge.to_json(kj),
                                             "bpm_judged": b, "vocal": round(vr, 2), "judge_fail": fails,
                                             **({"section_key_check": rows} if rows is not None else {})}


def add_views(wav, meta, mora_lines=None):
    """画面の「!」に出す、外れ音を流す範囲と図のデータを key_result に付ける（key_analysis.add_ranges。曲分離アプリと同じ計算）。
    文字の始まりは、曲分離アプリでは歌詞を聞き取って当てるが、ここでは歌詞が分かっているので、歌詞の時間合わせ（lyricmora）の時刻を使う"""
    if wav not in _KEY_CACHE or not (meta.get("key_result") or {}).get("accidentals"):
        return
    try:
        import key_analysis

        class Onset(float):
            vowel = False
        ons = []
        for l in mora_lines or []:
            for k, m in enumerate(l["morae"]):
                o = Onset(m["t"])
                o.vowel = k > 0 and str(m.get("kana")) in tuple("アイウエオあいうえお")
                ons.append(o)
        M = _KEY_CACHE[wav][0]
        M["ons"] = sorted(ons)
        t = time.time()
        key_analysis.add_ranges(meta["key_result"], M)
        log(f"外れ音の範囲と図のデータ（{time.time() - t:.0f}秒）")
    except Exception as e:
        log("外れ音の図のデータを作れませんでした:", str(e)[:300])


def add_timing(wav, meta):
    """歌詞の言葉ごとの時間を調べて meta に入れる（失敗しても曲はそのまま渡す）"""
    try:
        import lyricmora
        t = time.time()
        res, mora_lines = lyricmora.align_with_morae(wav, meta["lyrics"], meta.get("abc"),
                                                     vocals16=_KEY_CACHE[wav][0].get("vocals16") if wav in _KEY_CACHE else None)
        meta["lyric_timing"] = res["lines"]
        try:   # 一時的な外れ音の場所を、歌詞の行と 1 音ずつの読みで付ける（例: 0:50の「〜というの」の「うの」）
            import keyjudge
            if wav in _KEY_CACHE and mora_lines:
                M, kj = _KEY_CACHE[wav]
                lyricmora.set_line_heads(mora_lines, M["LD"])
                keyjudge.locate_lyrics(kj, mora_lines)
                meta["key_result"] = keyjudge.to_json(kj)
                meta["key_label"] = kj["label"]   # 歌詞のない所の外れ音を除いたあとの表記
        except Exception as e:
            log("外れ音の場所を歌詞で付けるのに失敗:", str(e)[:300])
        add_views(wav, meta, mora_lines)
        meta["lyric_match_rate"] = res["match_rate"]
        meta["lyric_timing_method"] = res.get("method", "score")
        if res.get("debug"):
            json.dump(res["debug"], open(f"{OUT}/align_debug.json", "w"), ensure_ascii=False)
        log(f"歌詞の時間合わせ: 一致 {res['match_rate'] * 100:.0f}%（{time.time() - t:.0f}秒）")
    except Exception as e:
        log("歌詞の時間合わせに失敗:", str(e)[:300])


def save(name, audio, meta):
    wav = f"/tmp/{name}.wav"
    sf.write(wav, audio, SR)
    mp3 = f"{OUT}/{name}.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", wav, "-b:a", "320k", mp3], check=True)
    meta["length"] = round(len(audio) / SR)
    json.dump(meta, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, indent=1)
    return wav


# ---------------- 歌い始めを、出来上がった音で確かめる ----------------
# 2026-11-21: 楽譜の区切りの 1 音目をレ#にしても、YuE2 は「ゴ」をそのあとのドの音で歌い、歌い始めがドになった。
# 楽譜には、どの音でどの言葉を歌うかが書かれていないため。そこで、出来上がった曲の歌詞の時間合わせの結果から、
# その区切りの最初の言葉を歌った時刻を出し、そこで実際に歌っている高さと拍を測って、指定と違えば作り直す
ENTRY_TRIES = 3          # 歌い始めを指定したときの、作り直しの上限（ユーザーの指示: 3 回までに必ず作る。毎回、出来上がった曲の上で直す）
ENTRY_PITCH_TOL = 0.6    # 高さのずれの許容（半音）


def lyric_sections(lyrics, abc):
    """歌詞のある区切りの番号の集合（区切りの名前と何回目かで、歌詞の見出しと対応させる）"""
    import align
    have, cnt = set(), {}
    for tag, lines in _blocks(lyrics):
        k = align.section_key(tag.strip("[]"))
        cnt[k] = cnt.get(k, 0) + 1
        if lines:
            have.add((k, cnt[k]))
    return {i for i, name, occ, *_ in abc_edit.sections(abc) if (align.section_key(name), occ) in have}


def entry_targets(ops):
    """修正の操作から、歌い始めの指定を集める: {区切りの番号: {"pitch": MIDI or None, "beat": "on"/"off" or None}}"""
    t = {}
    for op in ops:
        if op.get("type") == "rewrite":
            for x in (op.get("pin") or []) + [dict(y, where="first") for y in (op.get("starts") or [])]:
                if isinstance(x, dict) and x.get("where") == "first" and note_midi(x.get("note")) is not None:
                    t.setdefault(int(x["section"]), {})["pitch"] = note_midi(x["note"])
            for x in op.get("beat") or []:
                if isinstance(x, dict) and x.get("beat") in ("on", "off"):
                    t.setdefault(int(x["section"]), {})["beat"] = x["beat"]
        elif op.get("type") == "entry":
            for x in op.get("changes") or []:
                if x.get("beat") in ("on", "off"):
                    t.setdefault(int(x["section"]), {})["beat"] = x["beat"]
    return t


def section_shifts(v16, abc):
    """{区切りの番号: 実際の歌が楽譜より何秒早い／遅いか（実際の時刻 = 楽譜の時刻 + ずれ）}。
    2026-11-21: YuE2 の歌は楽譜より曲全体で 1.3〜2.5 秒早く、区切りごとにも少し違う。これを考えずに曲の頭から拍を数えると、表拍・裏拍を取り違えた"""
    import align
    secs = align.score_sections(abc)
    voiced = align.voiced_mask(v16)
    g = align.best_lag(voiced, align.score_mask_of(secs, len(voiced)), 0, len(voiced) * 0.05, 6.0)
    by_start = {}
    for name, a, b, ns in secs:
        l = align.best_lag(voiced, align.score_mask_of([(name, a, b, [(t + g, d) for t, d in ns])], len(voiced)), a + g - 1, b + g + 1, 1.5)
        by_start[round(a, 3)] = g + l
    return {i: by_start.get(round(a, 3), g) for i, name, occ, a, b, lo, hi in abc_edit.sections(abc)}


ORN_MAX = 0.2   # 歌い出しの最初の音がこの秒数以下で、次の音と 2.5 半音以内なら、しゃくり・飾りとみなして次の音を歌い出しの高さにする
SIL_MIN = 1.5   # この秒数より長く歌声が止まったあとの出始めだけを、歌い出しの候補にする


def silence_onset(v16, score_t, t_align, before=10.0, after=4.0):
    """歌声が長く（SIL_MIN 秒より長く）止まったあとに、最初に声が出た所（秒）。なければ None。
    楽譜の上で区切りが始まる位置 score_t と、歌詞の時間合わせの時刻 t_align の、前 before 秒〜後 after 秒の中で探し、
    止まっていた時間が一番長い所を選ぶ（同じなら楽譜の位置に近い所）。
    声の大きさの物差しは、この探す範囲の中だけで決める（途中までの音でも、曲全体でも同じ答えになるように）"""
    import librosa
    lo = max(0.0, min(score_t, t_align) - before)
    hi = min(len(v16) / 16000, max(score_t, t_align) + after)
    seg = v16[int(lo * 16000):int(hi * 16000)]
    if len(seg) < 16000:
        return None
    rms = librosa.feature.rms(y=seg, frame_length=640, hop_length=160)[0]
    # 物差しは楽譜の位置の前後だけで決める（歌詞の時間合わせの時刻は音の長さで変わるので、物差しに入れない）
    a_, b_ = int((max(0.0, score_t - before) - lo) / 0.01), int((min(hi, score_t + after) - lo) / 0.01)
    ref = rms[max(0, a_):max(a_ + 100, b_)] if b_ > a_ else rms
    top = np.percentile(ref if len(ref) else rms, 95) + 1e-9
    quiet, best = 0, None
    for k in range(len(rms)):
        if rms[k] < 0.12 * top:
            quiet += 1
            continue
        if quiet * 0.01 >= SIL_MIN and rms[k:k + 5].min() >= 0.3 * top:
            t = lo + k * 0.01
            # 声が立ち上がる途中も出始めに含める（立ち上がりの始まりまで戻る）
            k2 = k
            while k2 > 0 and rms[k2 - 1] >= 0.12 * top and rms[k2 - 1] < rms[k2]:
                k2 -= 1
            t = lo + k2 * 0.01
            # そのあと 2 秒のうち 7 割以上で声が出ていること（歌の行の始まり）。
            # 2026-11-29: 間奏の中の 0.6 秒だけの声（105.33 秒）を、本物の 2 番 A メロ（108.19 秒）の代わりに拾った
            if (rms[k2:k2 + 200] >= 0.12 * top).mean() < 0.7 or k2 + 200 > len(rms):
                if rms[k] >= 0.3 * top:
                    quiet = 0
                continue
            key = (round(quiet * 0.01, 1), -abs(t - score_t))
            if best is None or key > best[0]:
                best = (key, t)
        if rms[k] >= 0.3 * top:
            quiet = 0
    return best[1] if best else None


def sung_regions(v16, t_hint, center, span=0.6):
    """歌詞の時刻 t_hint のあとで実際に声が出始めた所から span 秒の間を、高さごとに区切る: [(始まり, 終わり, 高さ MIDI), ...]。
    2026-11-21: 歌い始めの言葉（「ゴング」）の 0.5 秒の中に、ソ#・ド・レ# の 3 つの高さがあった。まとめて 1 つの高さとみなすと、
    測るのも直すのも間違えた。高さが 0.7 半音より大きく変わったら区切り、0.05 秒より短い所は数えない"""
    import librosa
    # 2026-11-29: 高さを測る窓を t_hint の 0.1 秒前から始めていたため、t_hint が 0.1 秒動くだけで窓の端の測り方が変わり、
    # 同じ曲で D3（16.16 秒の 0.07 秒の音）と G♯3 と答えが変わった。窓は 0.5 秒前から取り（端の影響を避ける）、
    # 区切るのはこれまでどおり 0.1 秒前からにする
    a = max(0.0, t_hint - 0.5)
    lead = int(round((max(0.0, t_hint - 0.1) - a) / 0.01))
    seg = v16[int(a * 16000):int((t_hint + 0.9 + span) * 16000)]
    if len(seg) < 1600:
        return []
    f0, vf, _ = librosa.pyin(seg, fmin=librosa.midi_to_hz(center - 14), fmax=librosa.midi_to_hz(center + 14), sr=16000,
                             frame_length=2048, hop_length=160)
    mid = librosa.hz_to_midi(f0)
    mid[:lead] = np.nan
    # 小さすぎる声は数えない（その言葉の一番大きい所の 3 割未満）。2026-11-21: 始まりを後ろへ動かしたあと、
    # 歌声を取り出したときに残った元の声のわずかな残りを、声の出始めと取り違えた
    rms = librosa.feature.rms(y=seg, frame_length=2048, hop_length=160, center=True)[0][:len(mid)]
    if len(rms) < len(mid):
        rms = np.pad(rms, (0, len(mid) - len(rms)))
    loud = rms >= 0.3 * (rms.max() + 1e-12)
    mid = np.where(loud, mid, np.nan)
    on = next((k for k in range(len(mid) - 3) if not np.isnan(mid[k:k + 4]).any()), None)   # 4 フレーム続けて声が出た所
    if on is None:
        return []
    stop = min(len(mid), on + int(span / 0.01))
    regs, cur = [], []
    for k in range(on, stop):
        v_ = mid[k]
        if np.isnan(v_):
            if cur:
                regs.append(cur); cur = []
            continue
        if cur and abs(v_ - np.median(mid[cur])) > 0.7:
            regs.append(cur); cur = []
        cur.append(k)
    if cur:
        regs.append(cur)
    out = [(a + r[0] * 0.01, a + (r[-1] + 1) * 0.01, float(np.median(mid[r]))) for r in regs if len(r) >= 5]
    return out


def sung_onset(v16, t_hint):
    """歌い始めの言葉の、声の出始め（秒）。音の高さではなく声の強さで測る。
    2026-11-22: 高さが安定した所を出始めとみなしていたため、高さが揺れながら入る最初の 0.2 秒を見落とした。
    「ゴ」を 23.32 秒（表拍）から歌っていたのに 23.51 秒（拍の途中）と測り、直す必要のない歌い出しを 0.33 秒後ろへ動かして、
    元の入りと動かした言葉の間が途切れた。その言葉の一番大きい所の 3 割以上の声が 0.03 秒続き、その直前 0.1 秒の中に
    小さい所（前の言葉との切れ目）がある所を見つけ、立ち上がりの始まりまで戻した時刻（なければ None）"""
    import librosa
    a = max(0.0, t_hint - 0.3)
    seg = v16[int(a * 16000):int((t_hint + 0.9) * 16000)]
    if len(seg) < 1600:
        return None
    rms = librosa.feature.rms(y=seg, frame_length=640, hop_length=160, center=True)[0]
    top = rms[int(0.3 / 0.01):].max() if len(rms) > 30 else rms.max()
    loud = rms >= 0.3 * (top + 1e-12)
    quiet = rms < 0.15 * (top + 1e-12)
    for k in range(5, len(rms) - 3):
        if loud[k:k + 3].all() and quiet[max(0, k - 10):k].any():
            # 声が立ち上がる途中も出始めに含める（直前 0.1 秒の中の小さい所から、立ち上がりの所まで戻る）
            j = k
            while j > 0 and not quiet[j - 1] and rms[j - 1] < rms[j]:
                j -= 1
            return a + j * 0.01
    return None


def sung_note(v16, t_hint, center, t_next=None):
    """歌い始めの言葉の、実際に声が出始めた時刻・最初の高さの所の終わり・最初の高さ（MIDI）"""
    regs = sung_regions(v16, t_hint, center)
    if not regs:
        return None
    return regs[0]


def local_beat(wav, t, bpm, win=4.0):
    """時刻 t の前後 win 秒の曲の音（ドラムなどの立ち上がり）から、拍の頭の時刻を 1 つ返す（その前後に beat 秒おきに並ぶ）。
    (拍の頭の時刻, はっきり具合 = 拍の頭の立ち上がりが裏拍の位置の何倍か)。
    2026-11-23: 楽譜とのずれから拍を出すと、YuE2 は区切りによって楽譜より前後に伸び縮みして歌うため、音にし直すたびに物差しが
    -1.6 / +0.4 / +2.3 秒と変わり、表拍の「ゴ」「才」を裏拍と判定して、合っていた楽譜をさらにずらしていた"""
    import librosa
    beat = 60.0 / float(bpm)
    t0 = max(0.0, t - win)
    y, sr = librosa.load(wav, sr=22050, mono=True, offset=t0, duration=2 * win)
    hop = 220
    env = librosa.onset.onset_strength(y=librosa.effects.percussive(y), sr=sr, hop_length=hop)
    ht = hop / sr
    sc = []
    for ph in np.arange(0, beat, 0.01):
        ts = np.arange(ph, len(env) * ht, beat)
        sc.append((float(env[np.clip((ts / ht).astype(int), 0, len(env) - 1)].mean()), ph))
    best = max(sc)
    off = max(x for x in sc if abs((((x[1] - best[1]) / beat) + 0.5) % 1.0 - 0.5) > 0.35)
    return t0 + best[1], best[0] / (off[0] + 1e-9)


def lyric_offset(timing, abc, lyrics, bpm):
    """楽譜と実際の曲のずれ（秒）を、歌詞の時間合わせから出す: 歌詞のある区切りごとに「最初の言葉を実際に歌った時刻 − 楽譜の歌い出しの時刻」、
    その真ん中の値（1 つの区切りで時間合わせを間違えても引きずられない）。出せなければ None。
    2026-11-23: 歌声と楽譜の重なりで合わせる方法は、区切りの小節の数を変えた曲で 0.37 秒・4.17 秒などと大きく外れた"""
    import align
    beat = 60.0 / float(bpm)
    secs = abc_edit.sections(abc)
    ns = abc_edit.section_notes(abc)
    sung = lyric_sections(lyrics, abc)
    firsts = {}
    for i, name, occ, *_ in secs:
        if i not in sung or not ns.get(i):
            continue
        k, c, found = align.section_key(name), 0, False
        for ln in timing:
            if ln.get("tag"):
                if align.section_key(ln["tag"].strip("[]")) == k:
                    c += 1
                    found = c == occ
                elif found and not ln.get("units"):
                    break
                continue
            if found and ln.get("units") and ln["units"][0].get("t") is not None:
                firsts[i] = float(ln["units"][0]["t"]) - float(ns[i][0][0]) * beat
                break
    vals = sorted(firsts.values())
    return vals[len(vals) // 2] if vals else None


def steady_shifts(wav, shifts, bpm, g_hint=None):
    """区切りごとの「楽譜とのずれ」を、拍の物差しとして使える形に整える。
    2026-11-23: 区切りの小節の数を変えて書き直した曲で、区切りごとのずれが音にし直すたびに -2.05 / -0.85 / +3.5 秒と食い違い、
    拍の判定が崩れた（別の言葉を「ゴ」として測り、楽譜を何度ずらしても直らなかった）。
    (1) 区切りごとの値が、全体の真ん中の値から 1 秒以上離れていたら、真ん中の値を使う。
    (2) 拍の頭は、実際の曲の音の立ち上がり（ドラムなど）から測り直す。真ん中の値から ±0.2 拍の範囲だけ探すので、表拍と裏拍を取り違えない"""
    import librosa
    vals = sorted(v_ for k_, v_ in shifts.items() if k_ != "_beat")
    if not vals and g_hint is None:
        return shifts
    g = g_hint if g_hint is not None else vals[len(vals) // 2]   # 歌詞の時間合わせから出したずれがあれば、それを基準にする
    beat = 60.0 / float(bpm)
    try:
        y, sr = librosa.load(wav, sr=22050, mono=True)
        hop = 220
        env = librosa.onset.onset_strength(y=librosa.effects.percussive(y), sr=sr, hop_length=hop)
        ht = hop / sr
        best = (None, 0.0)
        for d in np.arange(-0.2 * beat, 0.2 * beat + 1e-9, 0.01):
            ts = np.arange((g + d) % beat, len(env) * ht, beat)   # 楽譜の拍（四分音符）の頭が、実際の曲で来る時刻
            sc = env[np.clip((ts / ht).astype(int), 0, len(env) - 1)].mean()
            if best[0] is None or sc > best[0]:
                best = (sc, d)
        g = g + best[1]
    except Exception as e:   # noqa: BLE001
        log("拍の頭を曲の音から測れませんでした:", str(e)[:200])
    out = {}
    for i, v_ in shifts.items():
        # 区切りの位置を探すのには区切りごとの値（離れすぎなら全体の値）、拍の判定には全体で合わせた値を使う
        out[i] = v_ if abs(v_ - g) <= 1.0 else g
    out["_beat"] = g
    return out


def _piled_times(timing):
    """歌詞の時間合わせで、3 つ以上の言葉が同じ時刻に詰め込まれた時刻の集合（合わせに失敗した所。2026-11-23: 2番のAメロ全体を 95.38 秒に詰めた）"""
    ts = [round(float(u["t"]), 2) for ln in timing for u in (ln.get("units") or []) if u.get("t") is not None]
    out, run = set(), 1
    for a, b in zip(ts, ts[1:]):
        run = run + 1 if b == a else 1
        if run >= 5:   # 3 つ並ぶのは普通の早口でもある（同じ曲で 28.02 秒など）。失敗は 11〜97 個
            out.add(b)
    return out


def _section_starts(timing, secs):
    """区切りの番号 → (歌詞の時間合わせでの最初の言葉の時刻, 信用できるか)"""
    import align
    piles = _piled_times(timing)
    order = {}
    for i, name, occ, *_ in secs:
        order[(align.section_key(name), occ)] = i
    cnt, cur, out = {}, None, {}
    for ln in timing:
        if ln.get("tag"):
            k = align.section_key(ln["tag"].strip("[]"))
            cnt[k] = cnt.get(k, 0) + 1
            cur = order.get((k, cnt[k]))
            continue
        if cur is not None and cur not in out and ln.get("units") and ln["units"][0].get("t") is not None:
            t = float(ln["units"][0]["t"])
            out[cur] = (t, round(t, 2) not in piles)
    return out


def _estimate_start(j, starts, secs):
    """信用できない区切りの歌い始めを、前後の信用できる区切りの時刻から、楽譜の長さの比で見積もる"""
    sc = {i: st for i, _n, _o, st, *_ in secs}
    before = [(i, t) for i, (t, ok) in starts.items() if ok and i < j]
    after = [(i, t) for i, (t, ok) in starts.items() if ok and i > j]
    if not before:
        return None
    ia, ta = max(before)
    if after:
        ib, tb = min(after)
        if sc[ib] > sc[ia]:
            return ta + (sc[j] - sc[ia]) * (tb - ta) / (sc[ib] - sc[ia])
    return ta + (sc[j] - sc[ia])


def check_entries(wav, meta, targets, bpm, fixed_shifts=None, hints=None):
    """指定した区切りの歌い始め（最初の言葉）の、実際の高さと拍を測る。(全部合ったか, [結果...])
    高さ: その言葉を歌っている間（次の言葉まで）の歌声の高さの中央の値。
    拍: 区切りごとの楽譜とのずれを引いて楽譜の時刻に直し、楽譜の拍の上で表拍・裏拍を判定する"""
    import align, librosa
    if not meta.get("lyric_timing"):
        add_timing(wav, meta)
    timing = meta.get("lyric_timing") or []
    abc = meta["abc"]
    secs = abc_edit.sections(abc)
    sung = lyric_sections(meta["lyrics"], abc)
    v = align.vocals(wav)
    # 楽譜とのずれは、直したあとの測り直しでは、直す前に測った値を使う（2026-11-21: 測り直すと 0.25 秒ほど変わり、拍の物差しがずれた）
    shifts = fixed_shifts if fixed_shifts is not None else steady_shifts(wav, section_shifts(v, abc), bpm, lyric_offset(timing, abc, meta["lyrics"], bpm))
    beat_sh = shifts.get("_beat")   # 拍の判定に使うずれ（曲全体で、曲の音の立ち上がりに合わせたもの）
    units_all = [u for ln in timing for u in (ln.get("units") or []) if u.get("t") is not None]
    beat = 60.0 / float(bpm)
    piles = _piled_times(timing)
    starts = _section_starts(timing, secs)
    out, all_ok = [], True
    for idx, want in sorted(targets.items()):
        # 歌詞のない区切り（イントロなど）を指定されていたら、そのあとで最初に歌詞のある区切りの歌い始めを見る
        j = next((i for i, *_ in secs if i >= idx and i in sung), None)
        if j is None:
            continue
        name, occ = secs[j][1], secs[j][2]
        k, c, first, found = align.section_key(name), 0, None, False
        first_line = None
        prev_end = 0.0   # この区切りより前の、最後の言葉の時刻（歌詞の時間合わせ）
        for ln in timing:
            if ln.get("tag"):
                if align.section_key(ln["tag"].strip("[]")) == k:
                    c += 1
                    found = c == occ
                elif found and not ln.get("units"):
                    break
                continue
            if found and ln.get("units"):
                first, first_line = ln["units"][0], ln
                break
            if not found and ln.get("units"):
                ts_ = [float(u["t"]) for u in ln["units"] if u.get("t") is not None and round(float(u["t"]), 2) not in piles]
                if ts_:
                    prev_end = max(prev_end, max(ts_))
        if not first or first.get("t") is None:
            out.append({"区切り": NAME_JA.get(name, name), "結果": "歌い始めの時刻が分からない", "合った": False})
            all_ok = False
            continue
        t0 = float(first["t"])
        sh = shifts.get(j, 0.0)
        expect = secs[j][3] + sh   # 楽譜の上でこの区切りが始まる位置（実際の歌の時刻に直したもの）
        # （前は、歌詞の時刻が楽譜から予想した位置と離れていたら予想した位置から探していたが、予想に使う「楽譜とのずれ」が当てにならず、
        #   2026-11-23 に正しい 23.39 秒の「ゴ」を捨てて 30.34 秒を測った。取り違いは、下の「前の歌のあとで声が出始めた所」で確かめる）
        # 2026-11-23: 歌詞の時間合わせが別の言葉を「ゴ」と取り違え（23.3 秒の「ゴ」を 30.3 秒と測った）、ずらす量も引き継ぐ範囲も間違えた。
        # 区切りの最初の言葉は、前の区切りの最後の言葉のあと、小さい所（0.25 秒以上）を挟んで最初に声が出た所のはず。
        # 歌詞の時刻がそれと 1 秒以上違えば、声の出た所を使う
        est, why_ = None, ""
        if round(t0, 2) in piles or t0 <= prev_end:
            # 歌詞の時間合わせがこの区切りの言葉を詰め込んで失敗している。前後の正しく測れた区切りから楽譜の長さの比で見積もる
            est = _estimate_start(j, starts, secs)
            why_ = f"歌詞の時間合わせが {t0:.2f} 秒に言葉を詰め込んでいるので、前後の区切りから見積もった"
        else:
            # 1 行目の前半に 3 秒を超える空きがあれば、その手前の言葉は別の音（イントロの楽器のメロディーなど）に当てはめられている
            # （2026-11-23: 「ゴングが鳴ったらも」を 7.33〜10.85 秒のイントロに、「う後戻り…」を正しい 23.71 秒からに当てた）。
            # 空きのあとの言葉から、手前の言葉の数 × 1 文字の長さだけ戻った所を見積もる
            u_ = [float(x["t"]) for x in first_line.get("units", []) if x.get("t") is not None] if first_line else []
            for i_ in range(1, (len(u_) + 1) // 2 + 1):
                if i_ < len(u_) and u_[i_] - u_[i_ - 1] > 3.0:
                    dif_ = np.diff(u_[i_:])
                    per_ = float(np.clip(np.median(dif_[dif_ > 0]) if (dif_ > 0).any() else 0.2, 0.1, 0.4))
                    est = u_[i_] - i_ * per_
                    why_ = f"歌詞の時間合わせが、最初の {i_} 文字を {t0:.2f} 秒（離れた所）に当てているので、続きの言葉から見積もった"
                    break
        if True:
            if est is not None:
                # YuE2 は間奏などを伸び縮みさせるので見積もりは数秒ずれる（2026-11-23: 見積もり 82.41 秒、実際は 79.1 秒）。
                # 見積もりの ±4 秒で、小さい所（0.12 秒以上）のあとに声が出始めた所を集め、止まっていた長さが長く、見積もりに近い所を選ぶ
                sr_v = 16000
                a0 = max(0.0, est - 10.0)
                seg_ = v[int(a0 * sr_v):int((est + 10.0) * sr_v)]
                rms_ = librosa.feature.rms(y=seg_, frame_length=640, hop_length=160)[0]
                top_ = np.percentile(rms_, 95) + 1e-9
                cand, quiet_ = [], 0
                for k_ in range(len(rms_)):
                    if rms_[k_] < 0.2 * top_:
                        quiet_ += 1
                    elif rms_[k_] < 0.3 * top_:
                        pass   # 声がゆっくり出始める途中（2026-11-23: ここで数え直して、38.7 秒の入りを見落とした）
                    else:
                        x_ = a0 + k_ * 0.01
                        if quiet_ >= 12 and rms_[k_:k_ + 10].mean() >= 0.3 * top_ and abs(x_ - est) <= 4.0:
                            cand.append((min(quiet_ * 0.01, 2.0) - 0.25 * abs(x_ - est), x_))
                        quiet_ = 0
                new_t = max(cand)[1] if cand else est
                log(f"{why_} {est:.2f} 秒の近くで声が出始めた {new_t:.2f} 秒を歌い始めにします")
                t0 = new_t - 0.05
                prev_end = None   # 見積もりで決めたので、下の確かめ直しはしない
        try:
            if prev_end is None:
                raise StopIteration
            sr_v = 16000
            a_ = int((prev_end + 0.15) * sr_v)
            seg_ = v[a_:int((max(t0, prev_end) + 3.0) * sr_v)]
            if len(seg_) > sr_v // 2:
                rms_ = librosa.feature.rms(y=seg_, frame_length=640, hop_length=160)[0]
                top_ = np.percentile(rms_, 95) + 1e-9
                quiet_, onset_ = 0, None
                for k_ in range(len(rms_)):
                    if rms_[k_] < 0.12 * top_:
                        quiet_ += 1
                    else:
                        if quiet_ >= 25 and rms_[k_:k_ + 5].min() >= 0.3 * top_:
                            onset_ = prev_end + 0.15 + k_ * 0.01
                            break
                        quiet_ = 0
                if onset_ is not None and abs(onset_ - t0) > 1.0:
                    log(f"歌い始めの時刻を、歌詞の時間合わせ {t0:.2f} 秒ではなく、前の歌のあとで声が出始めた {onset_:.2f} 秒にします")
                    t0 = onset_ - 0.05
        except StopIteration:
            pass
        except Exception as e_:   # noqa: BLE001
            log("歌い始めの位置を確かめられませんでした:", str(e_)[:200])
        # 2026-11-29: 歌詞の時間合わせ（Whisper）は、音の長さや渡す歌詞が変わると言葉の位置が変わり、同じ曲で 23.58 秒と 26.22 秒のように
        # 答えがぶれた。イントロ・間奏のあとの区切りは、歌声が長く止まったあとに最初に声が出た所が歌い出しなので、それを使う
        # （歌詞の時間合わせは、長く止まった所が見つからないときだけ使う）
        sil_ = silence_onset(v, secs[j][3], t0)
        if sil_ is not None:
            if abs(sil_ - t0) > 0.3:
                log(f"歌い始めを、歌詞の時間合わせ {t0:.2f} 秒ではなく、歌声が長く止まったあとに声が出た {sil_:.2f} 秒にします")
            t0 = sil_ - 0.05
        else:
            # 長く止まった所がない（前の区切りから歌が続いている）ときは、歌詞の時間合わせの時刻のあとで最初に高さが測れた所にそろえる。
            # 2026-11-29: 歌詞の時間合わせが 98.65 / 98.74 / 99.13 秒と音の長さで変わったが、そのあとで最初に高さが測れた所は
            # どれも 99.12 秒だった
            rg_ = sung_regions(v, t0, want.get("pitch") or 52)
            if rg_:
                t0 = rg_[0][0] - 0.05
        if hints and j in hints:
            # 直したあとの測り直しでは、動かしたあとの位置から言葉を探す（前へ動かした言葉を見落とさないように）
            t0 = min(t0, float(hints[j]))
        nxt = next((float(u["t"]) for u in units_all if float(u["t"]) > t0 + 0.05), t0 + 0.4)
        t1 = t0 + min(0.6, max(0.15, nxt - t0))
        sh = shifts.get(j, 0.0)
        r = {"区切り": f"{NAME_JA.get(name, name)}（{occ}回目）", "言葉": first["text"], "秒": round(t0, 2), "楽譜とのずれ": round(sh, 2)}
        # その言葉が実際に乗った楽譜の音（区切りをまたいで前の区切りの音に乗ることもある）
        ts = (t0 - sh) / beat   # 楽譜の時刻（拍）
        best = None
        for si, ns in abc_edit.section_notes(abc).items():
            for ni, (tq, pq) in enumerate(ns):
                d_ = abs(tq - ts)
                if d_ <= 0.6 and (best is None or d_ < best[0]):
                    best = (d_, si, ni, pq)
        r["_sec"] = j
        if best:
            r["_note"] = [best[1], best[2], best[3]]
            r["乗った楽譜の音"] = f"区切り{best[1]}の {best[2]} 番（{librosa.midi_to_note(best[3])}）"
        ok = True
        regs_ = sung_regions(v, t0, want.get("pitch") or 52)   # 歌い始めの言葉を、高さごとに区切ったもの
        sn_ = regs_[0] if regs_ else None   # 最初の高さの所（歌い始めの音）
        # 2026-11-29: 長さを小数のまま 0.12 と比べていたため、ちょうど 0.12 秒の音が計算の誤差で 0.1199… にも 0.1200… にもなり、
        # 同じ曲で C♯3 と D♯3 に答えが分かれた。0.01 秒単位に丸めて、0.12 秒以下を飾りとする
        # 2026-11-29: 11/23 の曲の「産」は、レ♯の 1.4 半音下から 0.15 秒かけてレ♯へしゃくり上げていた。ユーザーが聞いて「レ♯に聞こえる」。
        # 飾りとみなす長さを 0.12 秒から 0.2 秒に延ばす（次の音との差 2.5 半音以内はそのまま。「う」レ♯→「ぶ」ソ♯の 5 半音は飾りにしない）
        if len(regs_) > 1 and round(regs_[0][1] - regs_[0][0], 2) <= ORN_MAX and abs(regs_[0][2] - regs_[1][2]) <= 2.5:
            # 2026-11-23: 「最」を 0.13 秒だけ 1 音上から入ってすぐ G#3 に落ち着く飾りで歌ったのに、その飾りを歌い出しの音とみなして不合格にしていた。
            # 短い飾りは、次の高さの所を歌い出しの音とする（声の出始めの時刻は飾りの始まりのまま）
            # （2026-11-26: 言葉の頭で一番長く伸ばす高さにする案は、17 回目の「産（うぶ）」の「う」= レ# を、「ぶ」= ソ# と誤ったので取りやめた）
            sn_ = (regs_[0][0], regs_[1][1], regs_[1][2])
            r["_orn"] = True
        r["_regs"] = regs_; r["_abc_sec"] = j
        on_ = sung_onset(v, t0)   # 声の強さで測った出始め（高さが揺れながら入る所も含む）
        if on_ is not None and sn_ and sn_[0] - 0.35 <= on_ <= sn_[0]:
            r["_onset"] = on_
        if sn_:
            r["声の出始め"] = round(r.get("_onset", sn_[0]), 2)
        if want.get("pitch") is not None:
            if sn_ is None:
                r["高さ"] = "測れない"; ok = False
            else:
                m = sn_[2]
                r["_m"] = m; r["_t0"] = sn_[0]; r["_t1"] = sn_[1]
                r["高さ"] = librosa.midi_to_note(round(m)); r["指定の高さ"] = librosa.midi_to_note(want["pitch"])
                ok &= abs(m - want["pitch"]) <= ENTRY_PITCH_TOL
        r["_sh"] = sh; r["_beat_sec"] = beat
        r["_shb"] = beat_sh if beat_sh is not None else sh   # 拍の判定に使うずれ（曲の音から拍の頭が分からないときだけ使う）
        try:
            b0, clear = local_beat(wav, r.get("_onset") or (sn_[0] if sn_ else t0), bpm)
            # 2026-11-29: 拍の頭がはっきりしないとき（1.1 未満）は楽譜とのずれで判定していたが、そのずれは測るたびに -8.65 秒・-16.96 秒の
            # ように大きく変わり、同じ曲で表拍・裏拍の答えが入れ替わった。曲の音から測った拍の頭は、測る範囲を 2〜8 秒に変えても同じ位置に
            # なったので、いつも曲の音の拍で判定する
            if clear > 0:
                r["_shb"] = b0 - round((b0 - r["_shb"]) / beat) * beat   # 拍の頭の時刻を、物差しの「ずれ」の形に直す（拍の整数倍は同じ）
                r["拍の頭のはっきり具合"] = round(clear, 2)
        except Exception as e_:   # noqa: BLE001
            log("拍の頭を曲の音から測れませんでした:", str(e_)[:200])
        if sn_:
            r["_t0"], r["_t1"] = sn_[0], sn_[1]
        r["_pitch_ok"] = bool(ok)   # 高さ（と言葉の見つかり方）は合っているか。拍だけが違う所は、Mac の上で音を動かして直す（beat_fix.py）
        if want.get("beat"):
            t_on = r.get("_onset", sn_[0]) if sn_ else t0   # 実際に声が出始めた時刻（強さで測ったもの）で判定する
            if hints and j in hints:
                # 直したあとは、アプリが置いた位置（動かした先、または元の位置）で判定する
                # （2026-11-21: 音程を補正すると言葉の頭の声が小さくなり、声の出始めが 0.3 秒遅く測られて、表拍が裏拍と判定された）
                t_on = float(hints[j])
            ph = ((t_on - r["_shb"]) / beat) % 1.0   # 曲の拍の頭（曲の音の立ち上がりに合わせたもの）から、拍の中の位置を見る
            kind = "on" if (ph < 0.25 or ph > 0.85) else "off" if 0.35 <= ph <= 0.75 else "other"
            r["拍"] = {"on": "表拍", "off": "裏拍", "other": "拍の途中"}[kind]; r["指定の拍"] = {"on": "表拍", "off": "裏拍"}[want["beat"]]
            ok &= kind == want["beat"]
        r["合った"] = ok
        r["_want"] = want
        all_ok &= ok
        out.append(r)
    return all_ok, out, shifts


def lyrics_upto(lyrics, abc, idx):
    """区切り idx（歌詞がなければ、そのあとで最初に歌詞のある区切り）の 1 行目までの歌詞。途中まで作った音で歌い出しを確かめるため。
    見出しは区切りの名前と何回目かで対応させる（lyric_sections と同じ）"""
    import align
    secs = abc_edit.sections(abc)
    sung = lyric_sections(lyrics, abc)
    j = next((i for i, *_ in secs if i >= idx and i in sung), None)
    if j is None:
        return None
    want = (align.section_key(secs[j][1]), secs[j][2])
    out, cnt = [], {}
    for tag, lines in _blocks(lyrics):
        k = align.section_key(tag.strip("[]"))
        cnt[k] = cnt.get(k, 0) + 1
        if (k, cnt[k]) == want:
            out += [tag] + lines[:1]
            return "\n".join(out)
        out += [tag] + lines
    return None


def check_entry_partial(wav, meta, idx, want, bpm):
    """途中まで作った音（区切り idx の歌い出しの少し先まで）で、その歌い出しだけを確かめる。(合ったか, 結果)
    歌詞はその歌い出しの行までに縮めて時間を合わせる（音のない所に歌詞を当てはめないため）"""
    lyr = lyrics_upto(meta["lyrics"], meta["abc"], idx)
    if lyr is None:
        return True, []
    m2 = {k: v for k, v in meta.items() if k not in ("lyric_timing", "lyric_match_rate", "lyric_timing_method")}
    m2["lyrics"] = lyr
    ok, rs, _ = check_entries(wav, m2, {idx: want}, bpm)
    return ok, rs


def beat_shift_q(r):
    """歌い始めの確認の結果 r から、拍を指定どおりにするために楽譜の歌い出しをずらす量（四分音符単位、+ は後ろへ）。
    YuE2 は楽譜より早く（または遅く）歌い出すことが多いので、実際の声の出始めと指定の拍の位置の差だけ、楽譜をずらして音にし直す"""
    want = (r.get("_want") or {}).get("beat")
    if not want or r.get("拍") == r.get("指定の拍"):
        return 0.0
    t_on = r.get("_onset") or (r.get("_regs") or [[None]])[0][0]
    if t_on is None:
        return 0.0
    q = (float(t_on) - r.get("_shb", r["_sh"])) / r["_beat_sec"]   # 声の出始め（曲の拍で）
    target = round(q) if want == "on" else (np.floor(q) + 0.5)
    if want == "off" and abs(target + 1 - q) < abs(target - q):
        target += 1
    d = target - q
    return float(round(d * 8) / 8)   # 楽譜の最小の長さ（32 分音符 = 1/8 拍）にそろえる


def correct_entry_pitch(wav, results, abc=None):
    """歌い始めの言葉を、出来上がった曲の上で指定どおりに直す（wav を上書き）。YuE2 は 1 回だけ作り、作り直さない。
    - 高さ: その言葉の高さが指定と違えば、その言葉の歌声だけ音程をずらす
    - 拍: 声の出始めが指定の拍（表拍 = 拍の頭、裏拍 = 拍の半分あと）からずれていれば、その言葉の始まりを指定の位置へ動かす。
      言葉の終わりの位置は変えず、言葉の長さを伸び縮みさせて合わせる（後ろの言葉のタイミングは変わらない）
    2026-11-21: YuE2 は楽譜の音を、歌い始めでは 2〜5 半音・半拍ずれて歌うことが多く、楽譜だけでは守らせられない。
    戻り値: 直した所の報告（直さなかった所・直せなかった所も含む）"""
    import librosa
    from demucs.apply import apply_model
    import julius
    from vocal_check import _load
    fix = [r for r in results if not r.get("合った") and r.get("_regs")]
    if not fix:
        return []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_ = _load(device)
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    xt = torch.from_numpy(x.T.copy())
    if xt.shape[0] == 1:
        xt = xt.repeat(2, 1)
    xs = julius.resample_frac(xt, sr, m_.samplerate) if sr != m_.samplerate else xt
    ref = xs.mean(0); mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(m_, ((xs - mean) / std)[None].to(device), device=device, split=True, overlap=0.25, shifts=0)[0]
    voc = out[m_.sources.index("vocals")] * std + mean
    if sr != m_.samplerate:
        voc = julius.resample_frac(voc, m_.samplerate, sr)
    voc = voc.cpu().numpy().T[:len(x)]
    if voc.shape[1] != x.shape[1]:
        voc = voc.mean(1, keepdims=True).repeat(x.shape[1], 1)
    y = x.copy()
    rep = []
    pad = 0.03

    vw = voc.copy()   # 直している途中の歌声（高さを直したあとに拍を動かすので、直した歌声を使う）

    def place(ra, rb, n_steps, t_new):
        """[ra, rb] 秒の歌声を n_steps 半音ずらし、始まりを t_new へ動かして（終わりはそのまま）、曲に重ね直す"""
        a_old, b_ = int(max(0, ra - pad) * sr), int(min(len(x) / sr, rb + pad) * sr)
        a_new = int(max(0, t_new - pad) * sr)
        seg = vw[a_old:b_].copy()
        if len(seg) < int(0.04 * sr):
            return
        if n_steps:
            seg = np.stack([librosa.effects.pitch_shift(seg[:, c], sr=sr, n_steps=n_steps) for c in range(seg.shape[1])], 1)
        if a_new != a_old:
            rate = (b_ - a_old) / max(1, (b_ - a_new))
            seg = np.stack([librosa.effects.time_stretch(seg[:, c], rate=rate) for c in range(seg.shape[1])], 1)
            seg = librosa.util.fix_length(seg, size=b_ - a_new, axis=0)
        lo = min(a_old, a_new)
        new_voc = np.zeros((b_ - lo, x.shape[1]), np.float32)
        new_voc[a_new - lo:] = seg
        fade = min(int(0.02 * sr), (b_ - lo) // 4)
        w = np.ones(b_ - lo, np.float32)
        w[:fade] = np.linspace(0, 1, fade); w[-fade:] = np.linspace(1, 0, fade)
        d_ = (new_voc - vw[lo:b_]) * w[:, None]
        y[lo:b_] += d_   # 元の歌声を引き、直した歌声を足す（端はなめらかに）
        vw[lo:b_] += d_

    # 楽譜の音（拍の位置と高さ）を、時刻から引けるようにする
    notes_all = sorted((tq, pq) for ns in abc_edit.section_notes(abc).values() for tq, pq in ns) if abc else []

    def score_pitch(t_audio, sh, bt):
        q = (t_audio - sh) / bt + 0.1
        cand = [pq for tq, pq in notes_all if tq <= q]
        return cand[-1] if cand else None

    for r in fix:
        want = r.get("_want") or {}
        regs = r.get("_regs") or []
        if not regs:
            continue
        bt, sh = r["_beat_sec"], r["_sh"]
        # 拍: 声の出始め（強さで測ったもの。なければ最初の高さの所の始まり）を、指定の拍の位置へ
        t_on = r.get("_onset", regs[0][0])
        t_new, note = t_on, ""
        # 2026-11-22: 出来上がった音の上で拍を動かすのはやめた。歌声を取り出す道具（Demucs）は歌声を取り切れず、
        # 取り残された元の歌声と動かした歌声がずれて重なり、打ち消し合って途切れた（「ゴ」「才」のあと）。
        # 拍は、ずれを測って楽譜の歌い出しをその分ずらし、YuE2 に音にし直させる（edit の中、beat_shift_q）
        if False and want.get("beat") and r.get("拍") != r.get("指定の拍"):
            qn = (t_on - sh) / bt
            grid = np.floor(qn) + (0.5 if want["beat"] == "off" else 0.0)
            # 指定の拍の位置を近い順に試す。前へずらす所に別の声があれば、後ろの拍へずらす（2026-11-21: 前に声があって動かせなかった）
            loud = np.sqrt((voc[int(t_on * sr):int(regs[0][1] * sr)] ** 2).mean() + 1e-12)
            t_new, note = t_on, "拍は、動かせる位置がありませんでした"
            for tc in sorted(((c * bt + sh) for c in (grid - 1, grid, grid + 1, grid + 2)), key=lambda t: abs(t - t_on)):
                if abs(tc - t_on) > bt * 0.75 or tc >= regs[-1][1] - 0.08:
                    continue
                if tc < t_on:
                    gap = voc[int(max(0, tc - pad) * sr):int(max(0, t_on - 0.06) * sr)]
                    if len(gap) and np.sqrt((gap ** 2).mean()) > 0.25 * loud:
                        continue
                t_new, note = tc, ""
                break
        done_ = []
        main_k = 1 if r.get("_orn") and len(regs) > 1 else 0   # 短い飾りから入ったときは、飾りのあとの所が歌い出しの音
        for k, (ra, rb, mm) in enumerate(regs):
            if k < main_k:
                continue   # 飾りはそのまま（歌い方の味なので直さない）
            # 最初の高さの所は指定の高さへ、そのあとの所は楽譜の音の高さへ合わせる
            target = want.get("pitch") if (k == main_k and want.get("pitch") is not None) else score_pitch(ra, sh, bt)
            n_steps = float(target - mm) if (target is not None and abs(target - mm) > ENTRY_PITCH_TOL) else 0.0
            if k == main_k and abs(n_steps) >= 3:
                # 2026-11-23: 7 半音外れた「才」を音の高さだけ変えて合わせようとして合わせきれなかった。大きく外れたら変えずに、
                # その言葉の手前から引き継いで作り直す（3 回の中で）
                done_.append(f"{librosa.midi_to_note(round(mm))} は大きく外れているので、音は変えずに作り直します")
                break
            if n_steps:
                place(ra, rb, n_steps, ra)
                done_.append(f"{librosa.midi_to_note(round(mm))}→{librosa.midi_to_note(round(mm + n_steps))}")
        if t_new != t_on:
            # 拍: 出始めから次の息継ぎ（声が 0.12 秒以上小さくなる所。最長 3 秒）までをまとめて動かす。終わりはそのまま、長さを伸び縮み。
            # 2026-11-22: 最初の言葉の 0.6 秒だけを半分以下に縮めていたので、言葉の途中で切れて不自然になった
            vm = np.sqrt((vw.mean(1) ** 2)) if vw.ndim == 2 else np.abs(vw)
            hop = int(0.01 * sr)
            fr = np.array([np.sqrt((vm[i:i + hop] ** 2).mean()) for i in range(int(t_on * sr), min(len(vm), int((t_on + 3.0) * sr)), hop)])
            top_ = fr.max() if len(fr) else 0
            pe = regs[-1][1]
            k0 = int((regs[-1][1] - t_on) / 0.01)
            for k in range(k0, len(fr) - 12):
                if (fr[k:k + 12] < 0.15 * top_).all():
                    pe = t_on + k * 0.01
                    break
            else:
                pe = t_on + min(3.0, len(fr) * 0.01)
            place(t_on, pe, 0.0, t_new)
            done_.append(f"始まりを {t_new - t_on:+.2f} 秒")
        if done_ or note:
            rep.append({"区切り": r["区切り"], "言葉": r.get("言葉"), "秒": round(t_on, 2), "直した音": done_, **({"結果": note} if note else {}),
                        "_sec": r.get("_sec"), "_t_new": t_new})
    if any(x_.get("直した音") for x_ in rep):
        sf.write(wav, y, sr)
    return rep


# ---------------- 新しく作る ----------------
TOKENS_PER_SEC = 25   # YuE2 の音の記号の数（1 秒あたり）


def bgm_length(abc, got):
    """BGM の長さがおかしければ、その理由"""
    import bgm_score
    want = bgm_score.info(abc)[2]
    if got > max(want * 1.5, want + 40):   # 曲が終わらず延び続けた（2026-12-27: 楽譜 152 秒で音が 360 秒になった）
        return f"曲が終わらず延び続けた（楽譜 {want:.0f}秒・音 {got:.0f}秒）"
    return f"曲が短すぎた（{got:.0f}秒）" if got < 20 else None


def edit_bgm(job):
    """できた BGM を直す（2026-12-28 ユーザー「出来上がった曲をもとにAIに修正依頼する画面がない」）。ops は app/claude_bridge.py の bgm_chat が決める。
    from = その秒より前の音の記号を残し、続きだけを書かせる（楽譜は同じ）／ style・tempo・replay = 同じ楽譜で曲全体を演奏し直す／
    new_melody・key = 楽譜から YuE2 に書かせ直す。書き終えた楽譜の音符は書き換えない（tempo は楽譜の速さの行だけを変える）"""
    import bgm_score
    song, ops, summary = job["song"], job["ops"], job.get("summary", "")
    by = {o["type"]: o for o in ops}
    log("修正の内容:", json.dumps(ops, ensure_ascii=False), "/", summary)
    abc0, style, key, scale, bpm = song["abc"], song["style"], song["key"], song.get("scale", "major"), int(song["bpm"])
    cfg = CFG if song.get("cfg_scale") is None else max(0.0, min(20.0, float(song["cfg_scale"])))
    if "style" in by:
        style = by["style"]["style"]
    if "key" in by:
        key, scale = by["key"]["key"], by["key"].get("scale") or scale
    if "tempo" in by:
        bpm = int(by["tempo"]["bpm"])
    rescore, keep = "new_melody" in by or "key" in by, None
    if "from" in by:
        keep = song["tokens"][:round(float(by["from"]["sec"]) * TOKENS_PER_SEC)]
    elif not rescore and "tempo" in by:
        abc0 = abc_edit.set_tempo(abc0, bpm)
    fails, done, repeat = [], None, why_mod.Repeat()
    for k in range(1, int(job.get("max_tries", 3)) + 1):
        if remaining() <= EST:
            break
        # 曲調・速さだけの修正は、1 回目は元の乱数を使い、頼んでいない所の違いを小さくする
        keep_seed = k == 1 and int(job.get("case_index", 1)) == 1 and not rescore and keep is None and "replay" not in by and song.get("seed") is not None
        n_, seed, t0, why = next_att(), int(song["seed"]) if keep_seed else random.randrange(2 ** 31 - 1), time.time(), None
        if n_ > 1:
            progress(composing(n_), None, "start")
        same = False   # 同じエラーが 2 回続いたか
        try:
            abc = abc0
            if rescore:
                p = load_pipe()
                abc, wrote, ok = bgm_score.score(p, p._request(style, bgm_score.LYRICS, cot="full", seed=seed, cfg_scale=cfg), header(key, scale, bpm), seed)
                log(f"BGM の楽譜: {wrote} 通り中 {ok} 通りが歌なし（{time.time() - t0:.0f}秒）")
                gc.collect(); torch.cuda.empty_cache()
            if abc is None:
                why = "歌のない楽譜を書けなかった"
            else:
                lyrics = bgm_score.section_lyrics(abc)
                synth = (song.get("synth") or {"style": song["style"], "seed": song["seed"]}) if keep else {"style": style, "seed": seed}
                audio, abc, times = render(style, lyrics, seed, abc=abc, cfg=cfg, keep_tokens=keep, synth=synth if keep else None)
                tokens = times.pop("_sem_tokens"); times.pop("_tok_rate", None)
                why = bgm_length(abc, len(audio) / SR)
                if not why and keep and len(tokens) < len(keep) + 5 * TOKENS_PER_SEC:
                    why = "作り直した所がすぐに終わった"
        except Exception as e:  # noqa: BLE001
            why = why_mod.plain(type(e).__name__, str(e))
            traceback.print_exc(file=sys.stdout)
            same = repeat.hit(e)
            gc.collect(); torch.cuda.empty_cache()
        else:
            repeat.hit(None)
        if why:
            fails.append(why)
            log(f"修正（{k}回目）不合格: {why}")
            progress(f"{cur_att()}回目: {why}", None)
            if same:
                stop_all()
                break
            continue
        done = f"edit_try{k}"
        meta = {"bgm": True, "style": style, "lyrics": lyrics, "abc": abc, "seed": seed, "key": key, "scale": scale, "bpm": bpm, "cfg_scale": cfg,
                "description": song.get("description", ""), "times": times, "ok": True, "sec": round(time.time() - t0), "tokens": tokens, "synth": synth,
                "yue2_input": yue2_input(style, lyrics, seed, abc=abc, cfg=cfg)}
        if keep:
            meta["keep_sec"] = len(keep) / TOKENS_PER_SEC
        save(done, audio, meta)
        log(f"修正（{k}回目）合格: BGM / {meta['length']}秒 / {meta['sec']}秒 {times}")
        if int(job.get("case_total", 1)) > 1:
            progress(f"{cur_att()}回目：完成")
        break
    json.dump({"ok": bool(done), "name": done, "ops": ops, "summary": summary, **({} if done else {"reason": reasons_text(fails) if fails else "使える GPU の時間が足りず、曲を作る前に止まった"})},
              open(f"{OUT}/edit_result.json", "w"), ensure_ascii=False, indent=1)


def generate_bgm(job):
    """歌のない曲（BGM）を作る。キーと BPM は楽譜の冒頭で決め、歌のパートが空の楽譜だけを音にする（bgm_score.py）。
    歌声・キー・BPM の音での判定はしない（今の判定は歌声用で、2026-12-27 に歌のない BGM 3 曲で「声 33〜56%」と誤って出た）"""
    import bgm_score
    n, tries_max = int(job.get("n_songs", 1)), int(job.get("max_tries", 3))
    base, total = int(job.get("case_index", 1)) - 1, int(job.get("case_total", n))
    key, scale, bpm, style, lyrics = job["key"], job.get("scale", "major"), int(job["bpm"]), job["style"], None
    cfg = CFG if job.get("cfg_scale") is None else max(0.0, min(20.0, float(job["cfg_scale"])))
    log("曲調の指示:", style)
    results, fails, cfails, repeat, same = [], [], [], why_mod.Repeat(), False
    global CUR_CASE
    for i in range(n):
        no = base + i + 1
        CUR_CASE = case = no if total > 1 else None
        if same:   # 前の案で、同じエラーが 2 回続いた
            cfails.append(f"{no}案目: {why_mod.SKIP_LINE}")
            continue
        mine = []
        for k in range(1, tries_max + 1):
            if remaining() <= EST:
                break
            n_, seed, t0 = next_att(), random.randrange(2 ** 31 - 1), time.time()
            if total > 1 or n_ > 1:
                progress(composing(n_), case, "start")
            name, why = f"song{no}_try{k}", None
            try:
                p, head = load_pipe(), header(key, scale, bpm)
                abc, wrote, usable = bgm_score.score(p, p._request(style, bgm_score.LYRICS, cot="full", seed=seed, cfg_scale=cfg), head, seed)
                log(f"BGM の楽譜: {wrote} 通り中 {usable} 通りが歌なし（{time.time() - t0:.0f}秒）")
                gc.collect(); torch.cuda.empty_cache()
                if abc is None:
                    why = "歌のない楽譜を書けなかった"
                else:
                    lyrics = bgm_score.section_lyrics(abc)   # 音にするときは、楽譜の区切りと同じ見出し
                    audio, abc, times = render(style, lyrics, seed, abc=abc, cfg=cfg)
                    tokens = times.pop("_sem_tokens"); times.pop("_tok_rate", None)
                    why = bgm_length(abc, len(audio) / SR)
            except Exception as e:  # noqa: BLE001
                why = why_mod.plain(type(e).__name__, str(e))
                traceback.print_exc(file=sys.stdout)
                same = repeat.hit(e)
                gc.collect(); torch.cuda.empty_cache()
            else:
                repeat.hit(None)
            if why:
                fails.append(f"{name}: {why}")
                mine.append(why)
                log(f"曲{no}（{k}回目）不合格: {why}")
                progress(f"{cur_att()}回目: {why}", case)
                if same:
                    stop_all()
                    cfails.append(f"{no}案目: " + reasons_text(mine))
                    break
                continue
            meta = {"bgm": True, "title": job.get("title") or "BGM", "style": style, "lyrics": lyrics, "abc": abc, "seed": seed, "key": key, "scale": scale, "bpm": bpm,
                    "cfg_scale": cfg, "description": job.get("description", ""), "times": times, "ok": True, "sec": round(time.time() - t0),
                    "tokens": tokens, "synth": {"style": style, "seed": seed},   # 音の記号。「ここから先だけ作り直す」修正で、手前をそのまま使う
                    "yue2_input": yue2_input(style, lyrics, seed, abc=abc, cfg=cfg)}
            save(name, audio, meta)
            results.append({"name": name, "ok": True, "sec": meta["sec"], "length": meta["length"]})
            log(f"曲{no}（{k}回目）合格: BGM / {meta['length']}秒 / {meta['sec']}秒 {times}")
            if total > 1:
                progress(f"{cur_att()}回目：完成", case)
            break
        else:
            cfails.append(f"{no}案目: " + reasons_text(mine))
    json.dump(results, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"range_failures": 0, "judge_fails": fails, "case_fails": cfails}, open(f"{OUT}/generate_result.json", "w"), ensure_ascii=False)


def generate(job):
    if job.get("bgm"):
        return generate_bgm(job)
    key, scale, bpm = job.get("key"), job.get("scale", "major"), job.get("bpm")
    n = int(job.get("n_songs", 1))
    tries_max = int(job.get("max_tries", 3))
    keys_plan = job.get("section_keys") if key and bpm else None   # 区切りごとのキー
    speed_plan = job.get("speed_plan") if key and bpm else None    # 早口・ゆったりにする区切り（speed_frame.py）
    base = int(job.get("case_index", 1)) - 1          # 同時に作るときの、この GPU が受け持つ案の番号（0 始まり）
    total = int(job.get("case_total", n))             # 全部の案数（画面で「N案目」を付けるか決める）
    # 曲調の指示と歌詞が両方とも渡されていれば、言語 AI（Qwen）は読み込まない
    need_llm = not job.get("style") or not (job.get("lyrics") or len(job.get("lyrics_list") or []) >= n)
    if need_llm:
        llm.load()
    style = job.get("style") or llm.write_style(job["description"])
    log("曲調の指示:", style)
    lyrics_list = []
    for i in range(n):
        if job.get("lyrics_list") and i < len(job["lyrics_list"]):   # Mac 側で Claude が書いた歌詞
            lyrics_list.append(job["lyrics_list"][i])
        elif job.get("lyrics"):
            lyrics_list.append(job["lyrics"])
        else:
            lyr, cnt, why = llm.write_lyrics(job["description"])
            log(f"歌詞 {i + 1}: {cnt}回目で合格" if lyr else f"歌詞 {i + 1}: 作れなかった {why}")
            lyrics_list.append(lyr)
    if need_llm:
        llm.unload()
    queue = [i for i in range(n) if lyrics_list[i]]
    cfg = CFG if job.get("cfg_scale") is None else max(0.0, min(20.0, float(job["cfg_scale"])))   # 設定（右上の ⚙）で選んだ「YuE2 への指示の強さ」（前の版の依頼にはないので、そのときは 1.5）
    tries = {}
    results = []
    range_fail = 0   # 参考曲の高さに合う楽譜が書けず、音にしなかった回数
    speed_fail = {}   # 案ごとの、歌の速さで落ちた回数
    pitch_fail = {}   # 案ごとの、歌声の高さで落ちた回数
    repeat = why_mod.Repeat()
    fails, strict_key = {}, set()   # 案ごとの落ちた理由 / キーで落ちたので、次から区切りごとに書かせる案
    while queue and remaining() > EST:
        i = queue.pop(0)
        tries[i] = tries.get(i, 0) + 1
        seed = random.randrange(2 ** 31)
        pitch_range.again = pitch_fail.get(i, 0)
        speed_frame.again = speed_fail.get(i, 0)   # 歌の速さで落ちた案は、次の楽譜に求める音符の数をきつくする（同じ条件で作り直さない。2027-01-01）
        t0 = time.time()
        # 案数が 2 以上のときだけ、画面で案ごとにまとめる。同時に作るときは、1 台の GPU が 1 案を受け持つ（case_index が何案目か）
        no = base + i + 1
        case = no if total > 1 else None
        global CUR_CASE
        CUR_CASE = case
        n_ = next_att()
        if total > 1 or n_ > 1:   # 1 案の 1 回目は、上に「Modal で作曲中…」と出ているので書かない（2026-12-02 ユーザー）
            progress(composing(n_), case, "start")
        try:
            audio, abc, times = render(style, lyrics_list[i], seed, cfg=cfg, head=header(key or "C", scale, bpm or 120) if key and bpm else None,
                                       chords=job.get("chord_plan") if key and bpm and job.get("chord_forcing") else None,
                                       melody_shift=int(job.get("melody_shift") or 0), range_target=job.get("range_target"),
                                       section_keys={"key": key, "scale": scale, "plan": keys_plan or skeys.same_key_plan(key, scale), "speed": speed_plan, "rounds": MORE_ROUNDS}
                                       if keys_plan or speed_plan or i in strict_key or key and bpm and (job.get("range_target") or {}).get("hist") else None)   # 参考曲の高さに合わせる曲は、1 回で全部の区切りがそろうことが少ないので、区切りごとに書かせて合ったものをつなぐ（2027-01-01）
            times.pop("_sem_tokens", None); times.pop("_tok_rate", None)   # 音の記号は保存しない（修正の作り直しでだけ使う）
        except Exception as e:
            log(f"曲{no}（{tries[i]}回目）: 失敗 {str(e)[:300]}")
            if not isinstance(e, RangeMismatch):   # 音域で落ちた回は、その場で「N回目：…ため失敗」を書いてある
                progress(f"{cur_att()}回目: " + (str(e)[:300] if isinstance(e, (ScoreUnreadable, skeys.KeyScoreMismatch)) else why_mod.plain(type(e).__name__, str(e))), case)
            if isinstance(e, RangeMismatch):
                range_fail += 1
            fails.setdefault(no, []).append(str(e) if isinstance(e, (RangeMismatch, ScoreUnreadable, skeys.KeyScoreMismatch)) else why_mod.plain(type(e).__name__, str(e)))
            same = repeat.hit(e)
            traceback.print_exc(file=sys.stdout)
            gc.collect(); torch.cuda.empty_cache()
            if same:   # 残りの回も、まだ作っていない案もやめる
                stop_all()
                for j in queue:
                    fails.setdefault(base + j + 1, [why_mod.SKIP_LINE])   # もう落ちた回がある案は、その理由のまま
                break
            if tries[i] < tries_max:
                queue.append(i)
            continue
        repeat.hit(None)
        name = f"song{no}_try{tries[i]}"
        meta = {"style": style, "lyrics": lyrics_list[i], "abc": abc, "seed": seed, "key": key, "scale": scale, "bpm": bpm, "cfg_scale": cfg,
                "chord_plan": job.get("chord_plan"), "melody_shift": int(job.get("melody_shift") or 0), "range_target": job.get("range_target"),
                "description": job.get("description", ""), "times": times,
                "yue2_input": yue2_input(style, lyrics_list[i], seed, head=header(key or "C", scale, bpm or 120) if key and bpm else None, cfg=cfg)}
        if keys_plan:
            meta["section_keys"] = meta["yue2_input"]["section_keys"] = keys_plan
        if speed_plan:
            meta["speed_plan"] = meta["yue2_input"]["speed_plan"] = speed_plan
        wav = save(name, audio, meta)
        ok, res = judge(wav, key, scale, bpm, keys_plan, abc, lyrics_list[i])
        meta.update(res)   # 先に入れる（add_timing が、歌詞の場所と図のデータを付けた key_result に置き換えるため）
        if key and bpm and not keys_plan and not res.pop("key_ok", True):
            strict_key.add(i)   # 次の回は、指定のキーがはっきりした楽譜だけを使う作り方に変える（2026-12-31）
        meta.pop("key_ok", None)
        if ok:
            add_timing(wav, meta)
            bad_speed = speed_frame.voice_problems(meta.get("lyric_timing"), lyrics_list[i], speed_plan or job.get("speed_want"))   # キーか BPM の指定がない曲も、できた歌の速さは確かめる
            if bad_speed:
                speed_fail[i] = speed_fail.get(i, 0) + 1
                ok, res["judge_fail"], meta["judge_fail"] = False, bad_speed, bad_speed
            bad_pitch = voice_range(wav, meta, job.get("range_target"))
            if bad_pitch:
                pitch_fail[i] = pitch_fail.get(i, 0) + 1
                ok, res["judge_fail"] = False, bad_speed + bad_pitch
                meta["judge_fail"] = res["judge_fail"]
        meta.update(ok=ok, sec=round(time.time() - t0))
        json.dump(meta, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, indent=1)
        results.append({"name": name, **{k: meta[k] for k in ("ok", "key_judged", "bpm_judged", "vocal", "sec", "length")}})
        log(f"曲{no}（{tries[i]}回目）{'合格' if ok else '不合格'}: {res['key_judged']} / BPM {res['bpm_judged']} / 声 {res['vocal'] * 100:.0f}% / {meta['sec']}秒 {times}")
        if ok and total > 1:
            # 案数が 2 以上のときだけ、どの案ができたかを書く（ほかの案はまだ作っているため。1 案だけなら曲がそのまま画面に出るので書かない）
            progress(f"{cur_att()}回目：完成", case)
        if not ok:   # 合格した曲はそのまま画面に出るので、1 案だけのときは経過に書かない（2026-12-02 ユーザー）
            progress(f"{cur_att()}回目: {fail_why(res.get('judge_fail'))}"
                     , case)
            fails.setdefault(no, []).append("／".join(res.get("judge_fail") or []) or "判定に合格しませんでした")
        if not ok and tries[i] < tries_max:
            queue.append(i)
    json.dump(results, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
    judge_fails = [f"{r['name']}: " + "／".join(json.load(open(f"{OUT}/{r['name']}.json")).get("judge_fail") or []) for r in results if not r.get("ok")]
    good = {r["name"].split("_")[0] for r in results if r.get("ok")}
    nos = [base + i + 1 for i in range(n)]
    json.dump({"range_failures": range_fail, "judge_fails": judge_fails,
               "case_fails": [f"{no}案目: " + (reasons_text(fails[no]) if fails.get(no) else "歌詞を書けなかった" if not lyrics_list[no - base - 1] else "使える GPU の時間が足りず、曲を作る前に止まった") for no in nos if f"song{no}" not in good]}, open(f"{OUT}/generate_result.json", "w"), ensure_ascii=False)


def reasons_text(fails):
    """回ごとの落ちた理由を、画面に出す文に。1 回だけなら理由だけ。続けて同じ理由なら 1 行にまとめる"""
    rows = []
    for i, f in enumerate(fails, 1):
        if rows and re.sub(r"[\d.]+", "", rows[-1][2]) == re.sub(r"[\d.]+", "", f):
            rows[-1][1:] = [i, f]
        else:
            rows.append([i, i, f])
    return fails[0] if len(fails) == 1 else "\n".join(f"・{a}{f'〜{b}' if b > a else ''}回目: {f}" for a, b, f in rows)


# ---------------- 修正 ----------------
def key_of(text):
    m = re.match(r"\s*([A-Ga-g])\s*([#♯b♭]?)\s*(major|minor|maj|min|m)?", text or "")
    if not m:
        return None, None
    k = m.group(1).upper() + {"♯": "#", "♭": "b"}.get(m.group(2), m.group(2))
    scale = "minor" if (m.group(3) or "").startswith("m") and not (m.group(3) or "").startswith("maj") else "major"
    return k, scale


def apply_ops(song, ops):
    """(新しい楽譜, 曲調, 歌詞, キー, スケール, BPM, 一部分だけの修正なら変えた区切りの番号, 新しい楽譜を書かせるか, 合わせる高さ)"""
    abc, style, lyrics = song["abc"], song["style"], song["lyrics"]
    key, scale, bpm = song.get("key"), song.get("scale", "major"), song.get("bpm")
    changed, whole, new_melody = set(), False, False
    pace = speed_frame.set_pace(song.get("speed_plan"), ops)   # 早口・ゆったりにする区切り（元の曲の指定を引き継ぎ、今回の指定で変える）
    adjust = {"free": False, "parts": {}}   # 参考曲の高さへの合わせ方（修正の指示で変える）
    for op in ops:
        t = op.get("type")
        if t == "notes":   # 今のメロディーの、指定した音だけ高さを変える（どの区切りの何番目の音でも）
            chg = [(int(c["section"]), int(c["index"]), note_midi(c["note"])) for c in op.get("changes", []) if note_midi(c.get("note")) is not None]
            if chg:
                abc, rep = abc_edit.set_notes(abc, chg)
                log("音の高さの指定:", json.dumps(rep, ensure_ascii=False))
                changed.update(c[0] for c in chg)
            continue
        if t == "entry":   # 今のメロディーのまま、区切りの歌の入りを表拍・裏拍に動かす（最初の音の始まりだけ動かす）
            for c in op.get("changes", []):
                abc, rep = abc_edit.set_first_beat(abc, int(c["section"]), c.get("beat"))   # 動かせなければ ValueError（edit() で失敗として知らせる）
                if rep:
                    log("歌の入り:", json.dumps(rep, ensure_ascii=False))
                    changed.add(int(c["section"]))
            continue
        if t == "rewrite":   # 区切りだけ YuE2 に書き直させる（edit() で行う）
            changed.update(int(i) for i in op.get("sections", []))
            continue
        if t == "pace":
            continue   # 下でまとめて当てる（speed_frame.set_pace）
        if t == "section_key":   # 区切りごとのキー。曲全体のキーが決まったあとで、下でまとめて当てる（section_keys.set_keys）
            continue
        if t == "range":
            if op.get("free"):
                adjust["free"] = True
            elif op.get("only"):   # 高さを合わせる区切りを選ぶ（選ばなかった区切りの高さは見ない）
                adjust["only"] = (adjust.get("only") or []) + list(op["only"])
            else:
                part = op.get("part") or "all"
                adjust["parts"][part] = adjust["parts"].get(part, 0) + max(-12, min(12, int(op.get("semitones", 0))))
            continue
        if t == "melody":
            secs = [int(s) for s in op.get("sections", [])]
            steps = max(-7, min(7, int(op.get("steps", 0))))
            if secs and steps:
                abc = abc_edit.shift_melody(abc, secs, steps)
                changed.update(secs)
        elif t == "key":
            k, s = key_of(op.get("key", ""))
            if k:
                cur = abc_edit._key_of(abc)
                semis = (abc_edit.tonic(k) - abc_edit.tonic(cur) + 6) % 12 - 6
                if song.get("section_keys"):   # 区切りごとのキーも、曲と一緒に同じだけ動かす
                    song["section_keys"] = skeys.transpose_plan(song["section_keys"], semis)
                abc = abc_edit.transpose(abc, semis, abc_edit.key_name(abc_edit.tonic(k), abc_edit.is_minor(cur)))
                key = k
                whole = True
        elif t == "tempo":
            bpm = int(op["bpm"])
            abc = abc_edit.set_tempo(abc, bpm)
            whole = True
        elif t == "style":
            # 区切り（sections）を指定されたら、新しい曲調で曲全体を作り、その区切りだけを元の曲に差し替える。指定がなければ曲全体
            style = op.get("style") or style
            if op.get("sections"):
                changed.update(int(i) for i in op["sections"])
            else:
                whole = True
        elif t == "lyrics":
            new = _merge_lyrics(lyrics, op.get("lyrics") or lyrics)
            changed.update(_changed_lyric_sections(lyrics, new, abc))
            lyrics = new
        elif t == "new_melody":
            new_melody = True
            whole = True
    song["speed_plan"] = pace or None
    if any(o.get("type") == "section_key" for o in ops):
        if not (new_melody and key and bpm):
            raise ValueError("区切りごとのキーは、キーと BPM の決まった曲で、メロディーを全部作り直すときだけ変えられます")
        song["section_keys"] = skeys.set_keys(song.get("section_keys"), ops, key + ("m" if scale == "minor" else ""))
    rng = adjusted_range(song.get("range_target"), adjust)
    if adjust.get("only") and song.get("range_target"):   # 次の修正でも同じ区切りだけを合わせる
        song["range_target"] = {k: v for k, v in dict(song["range_target"], only=pitch_range.clean_only(adjust["only"])).items() if v is not None or k != "only"}
    if rng and not new_melody:   # 区切りの書き直しは、頼まれた区切りをそのまま見る
        rng.pop("only", None)
    # キーをはっきり頼まれて変えたときは、高さを参考曲へ戻さない（「キーを下げて」で下がらなくなるため。2026-11-20）
    abc_tools.parse(abc)   # YuE2 が読めない楽譜になっていないか確かめる（だめなら例外）
    return abc, style, lyrics, key, scale, bpm, (None if whole else sorted(changed)), new_melody, rng


def _blocks(lyrics):
    out, cur = [], None
    for l in lyrics.splitlines():
        if llm.TAG.match(l):
            cur = [l.strip(), []]
            out.append(cur)
        elif cur is not None and l.strip():
            cur[1].append(l.strip())
    return out


def _merge_lyrics(old, new):
    """言語モデルが変えた部分だけを返してきたときは、同じ見出しの部分だけを差し替えて、曲全体の歌詞にする"""
    a, b = _blocks(old), _blocks(new)
    if not b or len(b) >= len(a):
        return new
    repl = {}
    for tag, lines in b:
        repl.setdefault(tag.lower(), lines)
    out = []
    for tag, lines in a:
        out.append(tag)
        out.extend(repl.get(tag.lower(), lines))
        out.append("")
    return "\n".join(out).strip() + "\n"


def _changed_lyric_sections(old, new, abc):
    """歌詞の見出しごとに比べて、変わった区切りの番号を返す（歌詞の見出しと楽譜の区切りは、順番で対応させる）"""
    a, b = _blocks(old), _blocks(new)
    secs = abc_edit.sections(abc)
    if len(a) != len(b) or len(a) != len(secs):
        return list(range(len(secs)))   # 対応が取れないときは曲全体を変えたことにする
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def edit(job):
    if job.get("bgm"):
        return edit_bgm(job)
    REWRITE_LOG.clear()
    song = job["song"]
    req = job["request"]
    secs = abc_edit.sections(song["abc"])
    if job.get("ops"):   # Mac 側のチャットで Claude と決めた修正
        ops, summary = job["ops"], job.get("summary", "")
    else:
        llm.load()
        ops, summary = llm.parse_edit(req, f"{song.get('key')} {song.get('scale', 'major')}", song.get("bpm"), song["style"], song["lyrics"], secs)
        llm.unload()
    log("修正の内容:", json.dumps(ops, ensure_ascii=False), "/", summary)
    if any(o.get("type") == "unsupported" for o in ops):
        json.dump({"ok": False, "ops": ops, "summary": summary}, open(f"{OUT}/edit_result.json", "w"), ensure_ascii=False, indent=1)
        return
    # 「どこを（sections）」と「何を（op の種類）」は別々に指定できる。メロディーを作り直す指定に区切りがあれば、その区切りの書き直しにする
    ops = [dict(type="rewrite", sections=o["sections"], direction=o.get("direction") or "none") if o.get("type") == "new_melody" and o.get("sections") else o
           for o in ops]
    try:
        abc, style, lyrics, key, scale, bpm, changed, new_melody, rng = apply_ops(song, ops)
    except ValueError as e:
        log("修正の操作を楽譜に当てられませんでした:", str(e))
        reason = str(e) + ("。区切りを書き直す形なら、入りの位置を指定できます" if "入り" in str(e) or "休み" in str(e) else "")
        json.dump({"ok": False, "ops": ops, "summary": summary, "reason": reason}, open(f"{OUT}/edit_result.json", "w"), ensure_ascii=False, indent=1)
        return
    keys_plan = song.get("section_keys")   # 区切りごとのキー（key の操作があれば、apply_ops が動かしたあとのもの）
    # 同じ seed にして、変えていない部分の違いを小さくする。2 案目からは、案ごとに違う曲になるよう乱数を変える
    # メロディーを全部作り直すときは、必ず新しい乱数にする（同じ乱数だと、何度押しても同じ楽譜になり、同じ理由で落ちていた。2026-12-31）
    seed = int(song.get("seed") or random.randrange(2 ** 31)) if int(job.get("case_index", 1)) == 1 and not new_melody else random.randrange(2 ** 31)
    pace = song.get("speed_plan") if new_melody and key and bpm else None   # 早口・ゆったりにする区切り
    strict_key = False   # キーの判定で落ちたあとは、区切りごとに書かせてキーのはっきりした楽譜を採る作り方に変える
    fails = []           # 回ごとの落ちた理由（渡せなかったとき、全部画面に出す）
    result = {"ops": ops, "summary": summary}
    # 歌詞のない区切り（イントロなど）に歌い始めを指定されていたら、そのあとで最初に歌詞のある区切りへ移す
    # （歌い始めを指定したときは、歌詞のない区切りの歌の音を休みにするので、指定はそこへ行かないと効かない）
    sung0 = lyric_sections(lyrics, abc)
    secs0 = [x[0] for x in abc_edit.sections(abc)]
    for op in ops:
        if op.get("type") != "rewrite":
            continue
        for key_ in ("pin", "starts", "beat"):
            for x in op.get(key_) or []:
                if isinstance(x, dict) and int(x.get("section", -1)) not in sung0 and x.get("where", "first") == "first":
                    nxt = next((i for i in secs0 if i >= int(x["section"]) and i in sung0), None)
                    if nxt is not None:
                        log(f"歌い始めの指定を、歌詞のない区切り {x['section']} から、歌詞のある区切り {nxt} へ移します")
                        x["section"] = nxt
                        if nxt not in [int(i) for i in op.get("sections", [])]:
                            op["sections"] = sorted(set(int(i) for i in op.get("sections", [])) | {nxt})
    targets = entry_targets(ops)   # 歌い始め（高さ・表拍/裏拍）の指定

    abc_base, changed_base = abc, changed
    rw_times = {}

    def prepare():
        """書き直しを行い、歌詞のない区切りの歌の音を休みにした楽譜を返す。(楽譜, 差し替える区切り)。合わなければ RangeMismatch"""
        rw_times.clear()
        a, ch = abc_base, changed_base
        for op in [o for o in ops if o.get("type") == "rewrite"]:
            a = rewrite_sections(style, lyrics, a, op, (1.0 if song.get("cfg_scale") is None else float(song["cfg_scale"])), rng, rw_times)
        # （前は、歌い始めを指定されたとき、YuE2 が書いた楽譜の歌詞のない区切り（イントロなど）の歌の音を休みに書き換えていた。
        #   2026-11-27: ユーザー「YuE2 が作ったものをアプリで書き換えるのはやめて。指定してから YuE2 が沿って作る分にはいい」。書き換えない）
        if rw_times.get("rewrite_bars_changed") and ch is not None:
            log("書き直した区切りの小節の数が変わったので、曲全体を音にし直します（楽譜はほかの区切りも元のまま）")
            ch = None
        return a, ch


    tries = int(job.get("max_tries", 3))
    if targets:
        tries = ENTRY_TRIES   # 歌い始めの指定があるときは、作り直しは 3 回まで（毎回、出来上がった曲の上で直す）
    abc = None
    repeat = why_mod.Repeat()
    best_try = None   # (指定どおりでない所の数, 回の名前, 確認の結果)
    keep_next = None   # 次の回に、そのまま使う前の回の音の記号（外れた歌い出しの手前まで）
    last_tokens, tok_rate = None, None
    carry = None   # 歌い始めの言葉が乗った音を直した楽譜（次の回は書き直さずに、これを音にし直す）
    for attempt in range(1, tries + 1):
        if remaining() < EST:
            break
        n_ = next_att()
        if n_ > 1:   # 1 回目は、上に「Modal で作曲中…」と出ているので書かない
            progress(composing(n_), kind="start")
        if carry is not None:
            abc, carry = carry, None
            log(f"修正 {attempt}回目: 歌い始めの言葉が乗った音を指定の高さに直した楽譜で、音にし直します")
        elif abc is None:   # 楽譜の書き直しは 1 回だけ（歌い始めが合わないときは、同じ楽譜を乱数を変えて音にし直す）
            try:
                abc, changed = prepare()
            except RangeMismatch as e:
                # 2026-11-22: ここで修正全体を最初からやり直していたため、1 つの区切りを 4 回 × 3 = 12 回書かせていた。
                # 書き直しが条件に合わなければ、その時点で止めて理由を返す（数を打たない）
                log("書き直し:", str(e))
                result.update(ok=False, reason=str(e))
                break
        # 元の曲と同じ強さで作り直す（強さが違うと、差し替えた部分の音が前後と変わる。記録のない前の曲は 1.0）
        cfg = (1.0 if song.get("cfg_scale") is None else float(song["cfg_scale"]))
        sk_plan = keys_plan or (skeys.same_key_plan(key, scale) if (strict_key or pace or (rng or {}).get("hist")) and key and bpm else None)   # 早口・ゆったりは、どのみち区切りごとに書かせるので、1 回目からキーも楽譜の段階で確かめる（2027-01-01）
        fresh = new_melody and not keep_next   # 前の回の音を途中まで使うときは、楽譜も前の回のまま
        if strict_key and fresh:
            log("前の回はキーが外れたので、区切りごとに何通りも書かせて、指定のキーがはっきりした楽譜だけを使います")
        try:
            # メロディを作り直すときは、参考曲の高さ（修正の指示で上げ下げ・合わせない指定があればそれ）に合う楽譜だけを音にする
            audio, abc2, times = render(style, lyrics, seed, abc=None if fresh else abc2 if new_melody else abc,
                                        head=header(key, scale, bpm) if fresh else None, cfg=cfg,
                                        range_target=rng if fresh else None, keep_tokens=keep_next,
                                        section_keys={"key": key, "scale": scale, "plan": sk_plan or {}, "speed": pace, "rounds": MORE_ROUNDS} if (sk_plan or pace) and fresh else None,
                                        stepwise={"targets": targets, "bpm": bpm} if targets else None)
            last_tokens, tok_rate = times.pop("_sem_tokens", None), times.pop("_tok_rate", None)
            keep_next = None
        except StepwiseFailed as e:
            # 途中で確かめながら作り、ある歌い出しの作り直しに STEP_BUDGET_USD ドル使っても外れた。曲は最後まで作らずに止めて、理由を返す（渡さない）
            st_log = e.args[0] if e.args else []
            bad = [x for x in st_log if x.get("回") and not x.get("合った")]   # 確かめた回のうち外れたもの（料金の記録は除く）
            last = bad[-1] if bad else {}
            secs_ = {s[0]: s for s in abc_edit.sections(abc if abc else song["abc"])}
            nm_ = secs_.get(last.get("区切り"))
            want_ = targets.get(last.get("区切り"), {})
            result.update(ok=False, stepwise=st_log,
                          reason=(f"{(NAME_JA.get(nm_[1], nm_[1]) + '（' + str(nm_[2]) + '回目）') if nm_ else '区切り'}の歌い出しを {sum(1 for x in st_log if x.get('区切り') == last.get('区切り') and x.get('回'))} 回（{next((x.get('使った料金') for x in st_log[::-1] if x.get('使った料金') is not None), 0):.2f} ドル分）作り直しましたが、"
                                  f"指定どおりにならなかったので、曲は最後まで作らずに止めました（渡しません）。最後の回: "
                                  f"「{last.get('言葉') or '-'}」高さ {last.get('高さ') or '-'}"
                                  + (f"（指定 {librosa_note(want_['pitch'])}）" if want_.get("pitch") is not None else "")
                                  + (f"・{last.get('拍') or '-'}（指定 {'表拍' if want_.get('beat') == 'on' else '裏拍'}）" if want_.get("beat") else "")))
            log(result["reason"])   # 最後の理由は、失敗の画面に出る
            break
        except skeys.KeyScoreMismatch as e:
            repeat.hit(None)
            log(f"修正 {attempt}回目: {e}")
            progress(f"{cur_att()}回目: {e}")
            seed = random.randrange(2 ** 31)
            fails.append(str(e))
            continue
        except RangeMismatch as e:
            repeat.hit(None)
            log(f"修正 {attempt}回目: {e}")
            pass   # 音域で落ちた回は、その場で「N回目：…ため失敗」を書いてある
            seed = random.randrange(2 ** 31)
            fails.append(str(e))
            continue
        except Exception as e:  # noqa: BLE001  1 回の失敗で全体を止めず、理由を残して次の回へ進む（2026-12-31）
            traceback.print_exc(file=sys.stdout)
            r_ = str(e) if isinstance(e, ScoreUnreadable) else why_mod.plain(type(e).__name__, str(e))
            log(f"修正 {attempt}回目: {r_}")
            progress(f"{cur_att()}回目: {r_}")
            fails.append(r_)
            seed, keep_next = random.randrange(2 ** 31), None
            same = repeat.hit(e)
            gc.collect(); torch.cuda.empty_cache()
            if same:
                stop_all()
                break
            continue
        repeat.hit(None)
        result.pop("reason", None)
        times.update(rw_times)
        times.pop("rewrite_bars_changed", None)
        name = f"edit_try{attempt}"
        meta = {"style": style, "lyrics": lyrics, "abc": abc2, "seed": seed, "key": key, "scale": scale, "bpm": bpm, "cfg_scale": cfg,
                "range_target": song.get("range_target"),   # 次の修正でも同じ参考曲の高さを基準にする
                "description": song.get("description", ""), "times": times, "ops": ops, "summary": summary,
                "yue2_input": yue2_input(style, lyrics, seed, abc=None if new_melody else abc, head=header(key, scale, bpm) if new_melody else None, cfg=cfg),
                "splice_sections": [[s[3], s[4]] for s in abc_edit.sections(abc2) if changed is not None and s[0] in changed]
                if changed is not None else None}
        if keys_plan:
            meta["section_keys"] = keys_plan
            if new_melody:
                meta["yue2_input"]["section_keys"] = keys_plan
        if song.get("speed_plan"):
            meta["speed_plan"] = song["speed_plan"]   # 次の修正でも引き継ぐ
        wav = save(name, audio, meta)
        ok, res = judge(wav, key, scale, bpm, keys_plan, abc2, lyrics)
        if new_melody and not keys_plan and not res.pop("key_ok", True):
            strict_key = True
        res.pop("key_ok", None)
        if not ok:
            result["reason"] = f"{attempt} 回目の曲が判定に落ちました: " + "／".join(res.get("judge_fail") or [])
        meta.update(res)
        if ok and changed is None:   # 一部分だけの修正は、差し替えたあとの曲で Mac 側から合わせ直す
            add_timing(wav, meta)
        elif ok:
            add_views(wav, meta)
        judged = ok   # キー・BPM・歌声の有無に合格したか（落ちていれば、歌詞の時間合わせもしていない）
        if ok and pace:   # 早口・ゆったりの指定を、できた歌声の速さで確かめる
            slow_ = speed_frame.voice_problems(meta.get("lyric_timing"), lyrics, pace)
            if slow_:
                ok = False
                speed_frame.again += 1   # 次の回は、楽譜に求める音符の数をきつくする（同じ条件で作り直さない。2027-01-01）
                res["judge_fail"] = meta["judge_fail"] = slow_
        if judged:
            # できた歌声の高さ。全部を作り直した時は全部の区切り、一部を書き直した時は参考曲に合わせて書き直した区切りを見る
            only_ = None if new_melody else [x["区切り番号"] for x in times.get("rewrite") or [] if x.get("参考曲に合わせた")]
            far_ = voice_range(wav, meta, rng, only_) if new_melody or only_ else []
            if far_:
                ok = False
                pitch_range.again += 1   # 次の回は、書かせる途中の許容を狭くする（同じ条件で作り直さない）
                res["judge_fail"] = meta["judge_fail"] = (res.get("judge_fail") or []) + far_
        if ok and targets:
            # 歌い始めを、出来上がった音で確かめる（差し替える修正でも、作り直した曲全体で確かめる）
            tm = dict(meta) if changed is not None else meta
            eok, ers, shifts_ = check_entries(wav, tm, targets, bpm)
            meta["entry_check"] = ers
            log(f"歌い始めの確認（{attempt}回目）:", "合った" if eok else "合わない", json.dumps(ers, ensure_ascii=False))
            if not eok:
                # 拍は合っていて高さだけが違う所は、歌声の音程を補正して重ね直し、もう一度確かめる
                # 直す前の曲も残す（直したことで不自然になったとき、原因を確かめるため。2026-11-22）
                subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", wav, "-b:a", "320k", f"{OUT}/{name}_before_fix.mp3"], check=False)
                # 2026-11-27: 出来上がった音をアプリが書き換える直し（音程をずらす・声を動かす）はしない。
                # ユーザーは「アプリで手直しするな」「強制的に編集して不自然にならない保証はない」と判断している。外れていれば作り直すだけ
                crep = []
                if crep:
                    log("歌い始めの音程を補正しました:", json.dumps(crep, ensure_ascii=False))
                    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", wav, "-b:a", "320k", f"{OUT}/{name}.mp3"], check=True)
                    # 測り直しの基準の位置: 直さなかった所は直す前の声の出始め、直した所はアプリが置いた位置
                    # 2026-11-22: ここで高さが安定した所（_t0）を基準にしていたため、表拍だった「才」「ゴ」を「拍の途中」と誤って判定し、
                    # 合っていた歌い出しを逆向きにずらして作り直した。声の出始め（強さで測ったもの）を基準にする
                    hints_ = {r_["_sec"]: r_.get("_onset", r_["_t0"]) for r_ in ers if r_.get("_sec") is not None and r_.get("_t0") is not None}
                    hints_.update({c_["_sec"]: c_["_t_new"] for c_ in crep if c_.get("_sec") is not None and c_.get("_t_new") is not None})
                    eok, ers, _ = check_entries(wav, tm, targets, bpm, fixed_shifts=shifts_, hints=hints_)
                    meta["entry_check"] = ers
                    meta["entry_corrected"] = crep
                    log(f"補正したあとの歌い始めの確認（{attempt}回目）:", "合った" if eok else "合わない", json.dumps(ers, ensure_ascii=False))
            if not eok and attempt < tries:
                # 直しきれなかった所があれば作り直す（3 回まで）
                log(f"修正 {attempt}回目: 歌い始めを直しきれなかったので作り直します")
            elif not eok:
                # 3 回目でも指定どおりにならなければ、曲は渡さない（2026-11-26: ユーザー「指定通りじゃないのに提供してくるのはおかしい」。
                # 前は一番そろっていた回を渡し、直せなかった所を書き添えていた）。どの回で何が外れたかを理由に書く
                bad_ = [r_ for r_ in ers if not r_.get("合った")]
                result["reason"] = (f"歌い出しを {attempt} 回作り直しましたが、指定どおりの曲ができなかったので、曲は渡しません（最後の回で外れた所）:\n"
                                    + "\n".join(f"・{r_.get('区切り')}の「{r_.get('言葉')}」: 高さ {r_.get('高さ', '-')}"
                                                 + (f"（指定 {r_.get('指定の高さ')}）" if r_.get("指定の高さ") else "")
                                                 + (f"・{r_.get('拍') or '-'}（指定 {r_.get('指定の拍')}）" if r_.get("指定の拍") else "") for r_ in bad_))
                log(result["reason"])
                meta.update(res, ok=False)
                json.dump(meta, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, indent=1)
                result.update(ok=False, name=name)
                break
            if not eok and ok:
                n_bad_ = sum(1 for r_ in ers if not r_.get("合った"))
                if best_try is None or n_bad_ < best_try[0]:
                    best_try = (n_bad_, name, [dict(r_) for r_ in ers])   # 一番そろっていた回（最後まで直しきれなかったときに渡す）
            if not eok:
                ok = False
                # 2026-11-27: ここで、出来上がった歌声で外れた所に合わせて、次の回の楽譜をアプリが書き換えていた（歌い出しの音の高さ・
                # 入りの位置をずらす、前の区切りの音を休みにする）。ユーザーの指示「勝手にアプリで直すな」で、楽譜は書き換えず、
                # 同じ楽譜を乱数を変えて YuE2 に音にし直させるだけにした
                if attempt < tries:
                    log("楽譜は書き換えずに、乱数を変えて音にし直します")
                    # 一番前の外れた歌い出しの 1.5 秒手前までは、今回 YuE2 が出した音の記号をそのまま使う（合っていた歌い出しを変えないため）
                    bad_t = [float(r_.get("_onset") or (r_.get("_regs") or [[r_.get("秒") or 0]])[0][0]) for r_ in ers if not r_.get("合った")]
                    if last_tokens and tok_rate and bad_t and min(bad_t) - 1.5 > 2.0:
                        n_keep = int((min(bad_t) - 1.5) * tok_rate)
                        keep_next = last_tokens[:n_keep]
                        log(f"次の回は、{min(bad_t) - 1.5:.1f} 秒より前の音（記号 {n_keep} 個）はそのまま使い、その先だけを作り直します")
                bad = next((r for r in ers if not r.get("合った", False)), {})
                result["reason"] = (f"歌い始めを {attempt} 回作り直しましたが、指定どおりになりませんでした（{bad.get('区切り', '')}の「{bad.get('言葉', '')}」: "
                                    + "・".join(x for x in (f"高さ {bad.get('高さ')}（指定 {bad.get('指定の高さ')}）" if bad.get("指定の高さ") else "",
                                                            f"{bad.get('拍')}（指定 {bad.get('指定の拍')}）" if bad.get("指定の拍") else "") if x) + "）")
        meta.update(ok=ok)
        json.dump(meta, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, indent=1)
        log(f"修正 {attempt}回目 {'合格' if ok else '不合格'}: {res} {times}")
        if not ok:
            progress(f"{cur_att()}回目: {fail_why(res.get('judge_fail'), meta.get('entry_check'))}")
            fails.append("／".join(res.get("judge_fail") or []) or fail_why(None, meta.get("entry_check")))
        result.update(ok=ok, name=name)
        if ok:
            result.pop("reason", None)
            if int(job.get("case_total", 1)) > 1:
                progress(f"{cur_att()}回目：完成")
            break
        seed = random.randrange(2 ** 31)   # 落ちた回と同じ乱数は、二度と使わない
    if not result.get("ok"):
        result["ok"] = False
        if fails and not (targets and result.get("reason")):
            result["reason"] = reasons_text(fails)
        result.setdefault("reason", "使える GPU の時間が足りず、曲を作る前に止まった")
    json.dump(result, open(f"{OUT}/edit_result.json", "w"), ensure_ascii=False, indent=1)


def align_only(job):
    """今ある曲の音声と歌詞を受け取り、歌詞の時間だけを調べる"""
    import base64
    wav = "/tmp/align_in.mp3"
    open(wav, "wb").write(base64.b64decode(job["audio_b64"]))
    meta = {"lyrics": job["lyrics"], "abc": job.get("abc")}
    add_timing(wav, meta)
    json.dump({"lyric_timing": meta.get("lyric_timing"), "lyric_match_rate": meta.get("lyric_match_rate"),
               "lyric_timing_method": meta.get("lyric_timing_method")},
              open(f"{OUT}/align_result.json", "w"), ensure_ascii=False)


def raw(job):
    """YuE2 に曲調・歌詞（と、あれば楽譜）だけを渡して曲を作る（判定・作り直しはしない）。試しに使う。
    variants: [{"name", "seed", "cfg_scale"}, ...] があれば、同じ曲調・歌詞・楽譜で、乱数と指示の強さだけを変えて順に作る"""
    p = load_pipe()
    for v in job.get("variants") or [{}]:
        seed, cfg = int(v.get("seed", job.get("seed", 831001))), v.get("cfg_scale", job.get("cfg_scale"))
        req = p._request(job["style"], job["lyrics"], seed=seed, cfg_scale=cfg, abc=job.get("abc"))
        t = time.time()
        plan = p.plan(request=req)
        sem = p.generate_semantic(plan)
        audio = p.decode(p.synthesize(sem))
        meta = {"style": job["style"], "lyrics": job["lyrics"], "seed": seed, "cfg_scale": cfg, "abc": plan.abc or job.get("abc"),
                "bpm": job.get("bpm"), "key": job.get("key"), "scale": job.get("scale"), "seconds": round(time.time() - t)}
        name = v.get("name", job.get("name", "raw"))
        save(name, np.asarray(audio, dtype=np.float32), meta)
        log(f"作りました {name}（{meta['seconds']}秒）")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(JOB))
    log("GPU:", torch.cuda.get_device_name(0))
    if job.get("readings"):   # 辞書で読めない言葉の読み（Mac 側で Claude に聞いたもの）
        import align
        align.READINGS.update(job["readings"])
        log("読みを受け取った言葉:", job["readings"])
    if job["mode"] == "edit" and int(job.get("case_total", 1)) > 1:   # 作り直しを何案か同時に作るとき、経過を案ごとにまとめる
        CUR_CASE = int(job["case_index"])
        progress(composing(1), kind="start")
    try:
        {"generate": generate, "edit": edit, "align": align_only, "raw": raw}[job["mode"]](job)
    except Exception as e_:  # noqa: BLE001  予期しないエラーで止まっても、理由を結果に残す（2026-12-31 ユーザー「理由明示しろ」）
        traceback.print_exc(file=sys.stdout)
        why_ = why_mod.plain(type(e_).__name__, str(e_))
        progress(f"失敗（{why_}）")
        if job["mode"] == "edit":
            json.dump({"ok": False, "ops": job.get("ops") or [], "summary": job.get("summary", ""), "reason": why_}, open(f"{OUT}/edit_result.json", "w"), ensure_ascii=False)
        elif job["mode"] == "generate" and not os.path.exists(f"{OUT}/generate_result.json"):
            json.dump({"range_failures": 0, "judge_fails": [why_], "case_fails": [f"{job.get('case_index', 1)}案目: {why_}"]}, open(f"{OUT}/generate_result.json", "w"), ensure_ascii=False)
        else:
            raise
