"""曲生成アプリ（Mac 側）
ブラウザのフォームで条件を入れる → Modal（クラウドの GPU）で YuE2 が曲を作る → 曲をブラウザ（IndexedDB）に保存する。
できた曲には、修正の指示（「サビをもっと低く」など）を出せる。Modal で作り直し、一部分だけの修正なら元の曲に差し替える。
サーバーは、ブラウザが曲を受け取るまでの間だけ app/_inbox/ に一時的に預かり、受け取ったら消す。
起動: music-generator/曲生成アプリ.command をダブルクリック（または .venv311/bin/python app/server.py）
画面（index.html）と処理（API）の両方を、この FastAPI のサーバー1つで担当する。
"""
import glob, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, webbrowser

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "app")
WORKER = os.path.join(ROOT, "worker")   # GPU の上で動かすプログラム
CHORD_FORCING = False   # 参考曲のコード進行を YuE2 の楽譜に差し込むか（worker/abc_chords.py）
LOGS = os.path.join(APP, "_logs")    # Modal のログ（回ごと）
REFS = os.path.join(APP, "_refs")    # アップロードされた参考曲（uploads/）と、その分析結果（曲ごとのフォルダ）
REF_UPLOADS = os.path.join(REFS, "uploads")
os.makedirs(REF_UPLOADS, exist_ok=True)
# 参考曲として受け付けるファイル（music-separator と同じ）
REF_EXTENSIONS = {"wav", "mp3", "flac", "m4a", "ogg", "mp4"}
sys.dont_write_bytecode = True  # __pycache__ を作らない
sys.path.insert(0, APP)
import online  # noqa: E402  サーバーに置くときの合言葉・受け付ける場所（Mac では何もしない）
import splice  # noqa: E402
import store  # noqa: E402  サーバーに置いたときの曲の保存（Mac では何もしない）
import lyric_info  # noqa: E402  歌詞を数える・参考曲の歌詞
import heavy  # noqa: E402  重い処理の順番待ち（Mac では何もしない）
PORT = online.PORT
SONGS = store.place("work", "", os.path.join(APP, "_inbox"))  # ブラウザに渡すまでの一時置き場
STATE_FILE = store.place("settings", "state.json", os.path.join(APP, "state.json"))
os.makedirs(SONGS, exist_ok=True)
import claude_bridge  # noqa: E402
import trial_log  # noqa: E402  試した結果の記録
import orders  # noqa: E402  頼んだことが YuE2 への指示文に入っているかを調べる
import key_plan  # noqa: E402
import kaggle_yue2  # noqa: E402  Kaggle の無料枠の残りを聞く・Kaggle で動かす（設定で選んだとき）
import modal_cost  # noqa: E402  Modal の料金の見積もり（Modal を使わなくなったら、この行と「modal_cost」の行を消す）
sys.path.insert(0, WORKER)
import pitch_range  # noqa: E402  歌の高さを参考曲に合わせる区切り
import speed_frame  # noqa: E402  早口・ゆったりに要る歌詞の量
from why import ERR, SKIP_LINE, crash_reason  # noqa: E402  できなかった理由を記録から読む
import abc_edit  # noqa: E402
import align as align_lib  # noqa: E402  （辞書で読めない言葉を調べるのに使う）
import ref_pipeline  # noqa: E402  （参考曲の分析）

# 楽譜（ABC）に書くキーの名前（調号の少ない書き方）
ABC_MAJOR = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
ABC_MINOR = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
TRIES_PER_SONG = 3          # 1曲につき何回まで作るか（最初の1回を含む。キーや BPM が外れたら作り直す）
EDIT_TRIES = 2              # 修正のときに、判定に外れたら何回まで作り直すか

lock = threading.Lock()
state = {"running": False}


def save_state():
    with open(STATE_FILE + ".tmp", "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(STATE_FILE + ".tmp", STATE_FILE)


def set_state(**kw):
    with lock:
        state.update(kw)
        save_state()


# ---------- 自由入力の文章から、守らせる条件（キー・BPM）を読み取る ----------
# 画面に出すキーの名前（music-separator と同じく ♭ で書く）
DISPLAY = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]
KEY_NO_SCALE = re.compile(r"(?:キー|(?i:key))\s*[:：は=]?\s*([A-G])\s*" + key_plan.ACC + r"(?!\s*((?i:major|minor|maj|min)|メジャー|マイナー|m(?![A-Za-z])))")
BPM_PATTERNS = [
    re.compile(r"(?i:bpm|tempo)\s*[:：=は]?\s*(\d{2,3})"),
    re.compile(r"テンポ\s*[:：=は]?\s*(\d{2,3})"),
    re.compile(r"(\d{2,3})\s*(?i:bpm)"),
]


def strip_spans(text, spans):
    """キーと BPM の部分を取り除いた文章を作る（ACE-Step の説明に「BPM・キーは説明文に入れず専用の欄で渡す」とあるため）
    取り除く範囲は、前後のつなぎの言葉（「で」「の」「、」や英語の in / at など）まで広げる"""
    keep = [True] * len(text)
    for a, b in spans:
        left = re.search(r"(?:(?i:\b(?:in|at|with)\s+(?:the\s+key\s+of\s+|a\s+tempo\s+of\s+)?)|(?:キー|調)\s*(?:は|が|を)?\s*[:：]?\s*)$", text[:a])
        if left:
            a = left.start()
        right = re.match(r"\s*(?:くらい|ぐらい|前後|程度)?\s*(?:の|で|は|に)?", text[b:])
        b += right.end()
        for i in range(a, b):
            keep[i] = False
    out = "".join(c for c, k in zip(text, keep) if k)
    out = re.sub(r"[（(「]\s*[」)）]", "", out)            # 「（）」→ なし
    out = re.sub(r"\s+([,、。.])", r"\1", out)          # 「rock , male」→「rock, male」
    out = re.sub(r"([,、])(?:\s*[,、])+", r"\1", out)   # 「、、」→「、」
    out = re.sub(r"[,、]\s*([。.])", r"\1", out)         # 「、。」→「。」
    out = re.sub(r"([。.])\s*[,、。.]+", r"\1", out)
    out = re.sub(r"^[\s,、。.]+|[\s,、]+$", "", out)
    return re.sub(r"[ \t]{2,}", " ", out)


def parse_prompt(text):
    """文章からキーと BPM を読み取る。見つからなければ None（その項目は指定なし扱い）"""
    keys = []  # (主音の番号, major/minor)
    spans = []  # 文章から取り除く部分（キーと BPM の書かれた場所）
    for p, q, k in key_plan.find_keys(text):
        spans.append((p, q))
        keys.append(k)
    bpms, bpm_spans = [], []
    for p in BPM_PATTERNS:
        for m in p.finditer(text):
            bpms.append(int(m.group(1)))
            bpm_spans.append(m.span())
    warnings = []
    # 区切りごとのキー（2026-12-25）。どの区切りがどのキーか決められなければ KeyPlanError
    kp = key_plan.read(text, [(a, b, k) for (a, b), k in zip(spans, keys)])
    spans = kp["spans"] or spans
    keys = [kp["main"]] if kp["main"] else keys
    if not keys and KEY_NO_SCALE.search(text):
        warnings.append("キーの主音は書かれていますが、メジャーかマイナーかが分かりません（例:「Gメジャー」「Eマイナー」「Em」）。キーは指定なしとして扱います。")
    bpm = None
    if bpms:
        bpm = bpms[0]
        if len(set(bpms)) > 1:
            warnings.append(f"BPMが複数書かれています。最初の {bpm} を使います。")
        if not 60 <= bpm <= 200:
            warnings.append(f"BPM {bpm} は対応範囲（60〜200）の外なので、BPMは指定なしとして扱います。")
            bpm = None
    tonic, scale = keys[0] if keys else (None, None)
    return {"tonic": tonic, "scale": scale, "bpm": bpm, "caption": strip_spans(text, spans + bpm_spans),
            "section_keys": kp["plan"],   # {区切り: (主音の番号, major/minor)} か None
            "key_text": key_plan.text_of(kp["plan"], keys[0], lambda k: f"{DISPLAY[k[0]]} {'メジャー' if k[1] == 'major' else 'マイナー'}") if keys else None,
            "warnings": warnings}


# ---------- 歌詞の日本語の見出しを、英語の見出し（[Verse] [Chorus] など）に置き換える ----------
# YuE2 の公式の例の歌詞は、[Verse] [Chorus] などの英語の見出しで書かれているため
SECTION_NAMES = [
    (r"イントロ", "Intro"),
    (r"(?:Aメロ|Ａメロ|バース|ヴァース)", "Verse"),
    (r"(?:Bメロ|Ｂメロ|プリコーラス)", "Pre-Chorus"),
    (r"(?:大サビ|ラスサビ|落ちサビ|サビ|コーラス)", "Chorus"),
    (r"(?:Cメロ|Ｃメロ|Dメロ|Ｄメロ|ブリッジ)", "Bridge"),
    (r"(?:ギターソロ)", "Guitar Solo"),
    (r"(?:間奏|インスト)", "Instrumental"),
    (r"(?:アウトロ|エンディング)", "Outro"),
    (r"(?:フェードアウト)", "Fade Out"),
]
OPEN, CLOSE = r"[\[［【「(（<＜〈]?", r"[\]］】」)）>＞〉]?"


def convert_lyrics(text):
    """見出しだけの行（例:「サビ」「【Aメロ2】」「(間奏)」）を [Chorus] [Verse 2] [Instrumental] などに置き換える"""
    out = []
    for line in text.splitlines():
        t = line.strip()
        for jp, en in SECTION_NAMES:
            m = re.fullmatch(OPEN + r"\s*(?:\d+番)?\s*" + jp + r"\s*([0-9０-９]*)\s*" + CLOSE + r"[:：]?", t)
            if m:
                num = m.group(1).translate(str.maketrans("０１２３４５６７８９", "0123456789"))
                line = f"[{en}{' ' + num if num else ''}]"
                break
        out.append(line)
    return "\n".join(out)


def make_bgm_job(form):
    """歌のない曲（BGM）の依頼。キーと BPM は、書かれていなければ曲調の指示と一緒に Claude が選ぶ（run_job）"""
    p = parse_prompt(form["prompt"])
    if p["section_keys"]:
        raise ValueError("BGM では、キーは 1 つだけ書いてください")
    key = (ABC_MINOR if p["scale"] == "minor" else ABC_MAJOR)[p["tonic"]] if p["tonic"] is not None else None
    title = re.split(r"[。、,.\n]", (p["caption"] or form["prompt"]).strip())[0].strip()[:30]
    return {"mode": "generate", "bgm": True, "title": title or "BGM", "description": p["caption"] or form["prompt"],
            "key": key, "scale": p["scale"] or "major", "bpm": p["bpm"], "n_songs": max(1, min(10, int(form["n_songs"]))),
            "max_tries": TRIES_PER_SONG, "auto_lyrics": False, "lyrics": "",
            "cfg_scale": max(0.0, min(20.0, round(float(form.get("cfg_scale", 1.0)), 1)))}, p


def write_bgm_style(job):
    """BGM の曲調の指示を Claude に書かせて job に入れる。キー・BPM の指定がなければ、Claude が選んだものを使う"""
    fixed = []
    if job["key"]:
        fixed.append(f"キーは {job['key']} {job['scale']} に決まっています。")
    if job["bpm"]:
        fixed.append(f"BPM は {job['bpm']} に決まっています。")
    got, writer, req, table = claude_bridge.write_bgm(job["description"], "".join(fixed))
    if not job["key"]:
        job["key"], job["scale"] = got["key"], got["scale"]
    job["bpm"] = job["bpm"] or got["bpm"]
    job.update(style=got["style"], writer=writer, writer_request=req, writer_output=got, orders=table)


def make_job(form):
    if form.get("kind") == "bgm":
        return make_bgm_job(form)
    p = parse_prompt(form["prompt"])
    n_songs = max(1, min(10, int(form["n_songs"])))
    auto_lyrics = bool(form.get("auto_lyrics"))
    key = None
    if p["tonic"] is not None:
        key = (ABC_MINOR if p["scale"] == "minor" else ABC_MAJOR)[p["tonic"]]
    job = {
        "mode": "generate",
        "description": p["caption"] or ("" if p["section_keys"] else form["prompt"]),   # 曲調の指示と歌詞おまかせのもと（キーと BPM は取り除いてある）
        "key": key, "scale": p["scale"] or "major", "bpm": p["bpm"],
        "asked": form["prompt"],   # 書かれたままの文。区切りごとの速さ・音域は、キーを取り除く前の文から読む（orders.read の full）
        "n_songs": n_songs, "max_tries": TRIES_PER_SONG,
        "auto_lyrics": auto_lyrics,
        "lyrics": "" if auto_lyrics else convert_lyrics(form["lyrics"]),
    }
    if p["section_keys"]:   # 楽譜に書くキーの名前にする（section_keys.py の plan）
        if not p["bpm"]:
            raise ValueError("区切りごとにキーを変えるときは、BPMも書いてください（例: BPM125）")
        job["section_keys"] = {n: ABC_MINOR[t] + "m" if sc == "minor" else ABC_MAJOR[t] for n, (t, sc) in p["section_keys"].items()}
        if not auto_lyrics and job["lyrics"].strip():
            no = key_plan.missing(job["section_keys"], job["key"] + ("m" if job["scale"] == "minor" else ""), job["lyrics"])
            if no:
                raise ValueError(f"キーを指定した{'・'.join(no)}が、歌詞にありません。歌詞に「{no[0]}」の見出しを入れてください")
    cfg = form.get("cfg_scale")
    job["cfg_scale"] = 1.0 if cfg is None else max(0.0, min(20.0, round(float(cfg), 1)))   # 設定（右上の ⚙）の「YuE2 への指示の強さ」（0〜20、初期値 1.0）
    if form.get("melody_shift"):
        job["melody_shift"] = max(-7, min(7, int(form["melody_shift"])))
    ref = (form.get("reference") or "").strip()
    if ref:
        if not re.fullmatch(r"[0-9a-f]{16}\.[a-z0-9]+", ref) or not os.path.exists(os.path.join(REF_UPLOADS, ref)):
            raise ValueError("参考曲が見つかりません。もう一度アップロードしてください")
        job["reference"] = ref
        job["reference_name"] = form.get("reference_name") or ref
        if form.get("reference_part"):
            job["reference_part"] = form["reference_part"]
    return job, p


class Cancelled(Exception):
    pass


def run_modal_sync(job, timeout=1800):
    """Modal で job を動かして、終わるまで待ち、出てきたファイルの {名前: 中身} を返す（短い処理用）"""
    tmp = tempfile.mkdtemp(prefix="music-generator-")
    try:
        jp = os.path.join(tmp, "job.json")
        json.dump(job, open(jp, "w"), ensure_ascii=False)
        p = subprocess.run([sys.executable, os.path.join(WORKER, "modal_yue2.py"), jp, tmp], cwd=WORKER,
                           capture_output=True, timeout=timeout)
        out = {"_stderr": (p.stdout or b"")[-2000:] + (p.stderr or b"")[-2000:]}
        d = os.path.join(tmp, "outputs")
        if os.path.isdir(d):
            for f in os.listdir(d):
                out[f] = open(os.path.join(d, f), "rb").read()
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


ALIGN_CACHE = os.path.join(APP, "_align_cache")
os.makedirs(ALIGN_CACHE, exist_ok=True)
ALIGN_METHOD = "ctc27"   # 今の時間合わせのやり方の名前（worker/align.py が返す名前、index.html の TIMING_OK と同じ）
ALIGN_LOCK = threading.Lock()   # 時間合わせは 1 件ずつ（Mac の中で動かすので、同時に動かすとメモリが足りなくなる）


def align_audio(path, lyrics, abc=None):
    """曲の歌詞の、言葉ごとの時間を、このパソコンの中で調べる（worker/align_local.py。2027-01-01 から Modal は使わない）。
    (時間の表, 一致の割合, 方法) か (None, None, None)"""
    import hashlib
    raw = open(path, "rb").read()
    # 同じ音声・同じ歌詞の結果は保存して使い回す（順番待ちせずにすぐ返す）。やり方が変わったら（方法の名前が違えば）使わない
    ckey = hashlib.sha256(raw + lyrics.encode()).hexdigest()[:32]
    cpath = os.path.join(ALIGN_CACHE, ckey + ".json")

    def cached():
        if os.path.exists(cpath):
            c = json.load(open(cpath))
            if c.get("method") == ALIGN_METHOD:
                return c["timing"], c["rate"], c["method"]
        return None
    if cached():
        return cached()
    job = {"lyrics": lyrics, "abc": abc}
    add_readings(job)
    with ALIGN_LOCK, heavy.turn():
        if cached():
            return cached()
        tmp = tempfile.mkdtemp(prefix="music-generator-align-")
        try:
            inp, out = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
            json.dump(job, open(inp, "w"), ensure_ascii=False)
            p = subprocess.run(["nice", "-n", "10", sys.executable, os.path.join(WORKER, "align_local.py"), path, inp, out],
                               capture_output=True, text=True, timeout=1800, cwd=WORKER)
            if not os.path.exists(out):
                print(time.strftime("%H:%M:%S"), "時間合わせに失敗:", (p.stderr or "")[-500:], flush=True)
                return None, None, None
            r = json.load(open(out))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if r.get("lyric_timing_method") == ALIGN_METHOD:
        json.dump({"timing": r.get("lyric_timing"), "rate": r.get("lyric_match_rate"), "method": ALIGN_METHOD},
                  open(cpath, "w"), ensure_ascii=False)
    return r.get("lyric_timing"), r.get("lyric_match_rate"), r.get("lyric_timing_method")


def job_lyrics(job):
    """ジョブの中の、Modal で時間合わせに使う歌詞を全部"""
    out = [job.get("lyrics") or ""] + list(job.get("lyrics_list") or [])
    out.append((job.get("song") or {}).get("lyrics") or "")
    for op in job.get("ops") or []:
        if isinstance(op, dict) and op.get("lyrics"):
            out.append(op["lyrics"])
    return [x for x in out if x]


def add_readings(job):
    """歌詞に辞書（worker/yomi.py の読み）で読めない言葉があるときだけ、その読みを Claude に聞いて job["readings"] に入れる。
    2026-11-15: 読みがない言葉は、時間合わせで場所が決まらず、前後の言葉ごと最大 0.9 秒ずれた。
    読めない言葉がなければ何もしない（時間は増えない）。聞けなかったときは、Modal 側で「何の音でもよい枠」として扱う"""
    try:
        texts = job_lyrics(job)
        words = []
        for t in texts:
            words += [w for w in align_lib.unread_words(t) if w not in words]
        if not words:
            return
        got = claude_bridge.readings(words, "\n\n".join(texts))
        job["readings"] = got
        print(time.strftime("%H:%M:%S"), f"辞書で読めない言葉: {words} → 読み: {got}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(time.strftime("%H:%M:%S"), "読めない言葉の読みを聞けませんでした:", str(e)[:200], flush=True)


def pid_alive(pid):
    try:   # 終わった子プロセスを片付ける（片付けないと、終わっていても動いているように見える）
        os.waitpid(pid, os.WNOHANG)
    except OSError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_worker(pid, tmp):
    """その番号が、この曲の受け取り係か（Mac の再起動などのあとは、同じ番号を別のプログラムが使っていることがある）"""
    if not pid or not pid_alive(pid):
        return False
    try:
        return tmp in subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return True


def start_worker(job, tmp):
    """曲を作らせて受け取るプログラムを、アプリとは別に起動する。Kaggle は、remote.json があれば続きから待つ"""
    return subprocess.Popen([sys.executable, os.path.join(WORKER, "kaggle_yue2.py" if job.get("gpu") == "kaggle" else "modal_yue2.py"),
                             os.path.join(tmp, "job.json"), tmp],
                            stdout=open(os.path.join(tmp, "client.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=WORKER).pid


def can_take_over(job, tmp):
    """受け取り係が途中で消えていて、処理を続きから受け取れるか（remote.json は、Kaggle と、サーバーに置いたときの Modal が残す）"""
    has = lambda f: os.path.exists(os.path.join(tmp, f))
    return has("remote.json") and not has("done") and not has("log.txt")


def analyze_reference(path, bpm, quiet=False):
    """参考曲の分析（重いので順番待ちをする）"""
    def check():
        if state.get("cancel_requested") and not quiet:
            raise Cancelled()
    with heavy.turn(check, lambda: None if quiet else set_state(detail="ほかの重い処理が終わるのを待っています")):
        return _analyze_reference(path, bpm, quiet)


def _analyze_reference(path, bpm, quiet):
    """参考曲の分析を別の処理で動かす（worker/ref_pipeline.py）。キャンセルされたら止める。(分析結果, Claude に渡す文章)"""
    p = subprocess.Popen([sys.executable, "-u", os.path.join(WORKER, "ref_pipeline.py"), path, REFS, str(bpm or "")],
                         cwd=WORKER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    tail = []
    for line in p.stdout:
        if line.startswith("LOG ") and not quiet:   # 相談の欄などから呼んだとき（quiet）は、生成中の画面の表示を書き換えない
            set_state(detail=line[4:].strip())
        tail = (tail + [line])[-20:]
        if state.get("cancel_requested") and not quiet:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
            raise Cancelled()
    if p.wait() != 0:
        raise RuntimeError("参考曲を分析できませんでした:\n" + "".join(tail[-8:]))
    d = os.path.join(REFS, ref_pipeline.file_id(path))
    return json.load(open(os.path.join(d, "analysis.json"))), open(os.path.join(d, "summary.txt")).read()


KAGGLE_PHASE = {"queued": "Kaggle の順番待ち（GPU が空くのを待っています）", "preparing": "Kaggle で準備中", "running": "Kaggle で作曲中"}


def kaggle_phase(path):
    try:
        got = re.findall(r"^【状態】(\w+)", open(path, encoding="utf-8", errors="replace").read(), re.M)
    except OSError:
        return None
    return KAGGLE_PHASE.get(got[-1]) if got else None


_QUOTA = {"at": 0.0, "h": None}


def kaggle_cost():
    """Kaggle を選んでいるとき、料金の代わりに出す文（無料枠の残り。5 分は同じ値を使う）"""
    if time.time() - _QUOTA["at"] > 300:
        _QUOTA.update(at=time.time(), h=kaggle_yue2.quota_left())
    h = _QUOTA["h"]
    return {"text": "Kaggle の無料枠: " + (f"今週の残り {h:.1f} 時間" if h is not None else "残りを確かめられませんでした")}


def progress_lines(path):
    """Modal の経過（worker/yue2_job.py の progress が書く【経過】の行。1 行の JSON）を、書かれた順のリストで返す。
    画面（index.html の renderProgress）が案ごとにまとめて出す"""
    out = []
    try:
        with open(path, errors="replace") as f:
            for l in f:
                if "【経過】" not in l:
                    continue
                t = l.split("【経過】", 1)[1].strip()
                try:
                    out.append(json.loads(t))
                except ValueError:
                    out.append({"case": None, "kind": "line", "text": t})   # 前の版の書き方（ただの文）
    except OSError:
        pass
    return out


def ref_target(ana, part=None):
    """参考曲の音域の目標。曲全体なら区切りごと。曲の一部なら、ユーザーが答えた部分だけ（答えがなければ比べない）（2026-12-04）"""
    import ref_analyze
    if ref_analyze.is_full_song(ana):
        return ref_analyze.range_target(ana)
    return ref_analyze.part_target(ana, part) if part else None


def same_only(target, meta):
    """前の作り直しで選んだ「高さを参考曲に合わせる区切り」を、新しく求めた目標にも引き継ぐ"""
    only = (meta.get("range_target") or {}).get("only")
    return dict(target, only=only) if target and only else target


def part_note(ana, part):
    """曲の一部の参考曲のとき、Claude に渡す分析の頭に付ける説明"""
    import ref_analyze
    if ref_analyze.is_full_song(ana):
        return ""
    return (f"※この参考曲は曲の一部だけ（ユーザーによると {part or '不明'} の部分）。下の区切りの名前と構成は当てにならないので、"
            f"歌詞の区切りの並び・行数は参考曲に合わせず、ふつうの構成で書く。歌い方・楽器の弾き方は、{part or 'その部分'}の参考にする。\n\n")


def reference_meta(ref, bpm, part=None):
    """相談の欄で選んだ参考曲を分析して (音域の目標, Claude に渡す分析の文章) を返す。同じ曲は 2 回目から保存した分析を使う。
    （2026-12-03 ユーザー「修正の画面でも参考曲を選べるように」）"""
    if not re.fullmatch(r"[0-9a-f]{16}\.[a-z0-9]+", ref or "") or not os.path.exists(os.path.join(REF_UPLOADS, ref)):
        raise ValueError("参考曲が見つかりません。もう一度選んでください")
    ana, summary = analyze_reference(os.path.join(REF_UPLOADS, ref), bpm, quiet=True)
    return ref_target(ana, part), part_note(ana, part) + summary + lyric_info.ref_text(ana), ana


def run_job(job, folder, resume=False):
    """Modal で動かして、終わるまで待って、曲を取り込む（別スレッドで動く）
    Modal とのやり取りは別のプロセス（worker/modal_yue2.py）が行う。アプリを閉じても、そのプロセスは動き続け、
    次に開いたときに、終わっていれば結果を取り込む"""
    tmp = os.path.join(folder, "_modal")
    try:
        if not resume:
            if job["mode"] == "generate" and not job.get("style"):
                # 曲調の指示と（おまかせなら）歌詞を、Claude が書く。だめなら曲を作らずに止める
                what = "曲調の指示" if job.get("bgm") else "曲調の指示と歌詞"
                set_state(phase=f"{claude_bridge.writer_name()} が{what}を書いています", detail="")
                ref_ana = None
                try:
                    if job.get("bgm"):
                        write_bgm_style(job)
                    if job.get("reference") and not job.get("reference_summary"):
                        set_state(phase="参考曲を分析しています", detail="")
                        ana, job["reference_summary"] = analyze_reference(os.path.join(REF_UPLOADS, job["reference"]), job.get("bpm"))
                        job["reference_summary"] = part_note(ana, job.get("reference_part")) + job["reference_summary"]
                        ref_ana = ana
                        # 参考曲の区切りごとの歌の高さ。YuE2 が書いた楽譜の歌の高さを、これと比べて確かめる（外れていれば YuE2 に書き直させる。アプリは書き換えない）
                        import ref_analyze
                        job["range_target"] = ref_target(ana, job.get("reference_part"))
                        if job.get("range_only"):
                            no = pitch_range.only_missing(job["range_only"], (job["range_target"] or {}).get("targets"))
                            if no:
                                raise RuntimeError("。".join(no) + "。曲を作るのをやめました（Modal の料金はかかっていません）")
                            job["range_target"] = dict(job["range_target"], only=job["range_only"])
                        # 参考曲のコード進行（区切りの種類ごと）を、指定のキーのコード名に直して YuE2 の楽譜に差し込む
                        # 2026-11-16: 楽譜の途中でコードを書き換えると、YuE2 が毎回違う形で楽譜を崩し、6 回とも差し込めなかったので止めている
                        if CHORD_FORCING and job.get("key") and job.get("bpm"):
                            import ref_analyze, abc_chords
                            job["chord_plan"] = abc_chords.plan_names(ref_analyze.chord_plan(ana), ana.get("調性") == "minor",
                                                                      job["key"], job.get("scale", "major"))
                        if state.get("cancel_requested"):
                            raise Cancelled()
                        set_state(phase=f"{claude_bridge.writer_name()} が曲調の指示と歌詞を書いています", detail="")
                    if not job.get("bgm"):
                        if job.get("reference") and ref_ana is None:
                            ref_ana = analyze_reference(os.path.join(REF_UPLOADS, job["reference"]), job.get("bpm"))[0]
                        style, lyrics, writer, req, table = claude_bridge.write_song(job["description"], job["n_songs"], job.get("auto_lyrics"), ref_ana=ref_ana,
                                                                              reference=job.get("reference_summary"), sections=job.get("section_keys"),
                                                                              speed=job.get("speed_plan"), bpm=job.get("bpm"), full=job.get("asked"))
                        no = [x for l in lyrics for x in pitch_range.only_missing(job.get("range_only"), pitch_range.NAME_JA, l) + [f"この曲の歌詞に{y}がありません" for y in pitch_range.parts_missing(job.get("speed_plan") or job.get("speed_want"), l)]]
                        if no:
                            raise RuntimeError("。".join(dict.fromkeys(no)) + "。曲を作るのをやめました（Modal の料金はかかっていません）")
                        if job.get("section_keys"):   # キーを指定した区切りが、書かせた歌詞にあるか（なければ、料金がかかる前に止める）
                            main = job["key"] + ("m" if job["scale"] == "minor" else "")
                            no = sorted({x for l in lyrics for x in key_plan.missing(job["section_keys"], main, l)})
                            if no:
                                raise RuntimeError(f"キーを指定した{'・'.join(no)}が、AI の書いた歌詞に入らなかったので、曲を作るのをやめました（Modal の料金はかかっていません）")
                        no = [x for l in lyrics for x in speed_frame.impossible(l, job.get("speed_plan"), job.get("bpm"))]
                        if no:   # 書き直させても歌詞の量が足りない（多い）まま。何回作っても頼まれた速さにならないので、料金がかかる前に止める
                            raise RuntimeError("AI の書いた歌詞の量が、頼まれた速さに合わなかったので、曲を作るのをやめました（Modal の料金はかかっていません）: " + "／".join(dict.fromkeys(no)))
                        job["writer_request"] = req
                        job["orders"] = table   # ご指示と、YuE2 に渡す英語の対応（画面に出す）
                        job["writer_output"] = {"style": style, "lyrics": lyrics}
                        job["style"] = style
                        if lyrics:
                            job["lyrics_list"] = lyrics
                        job["writer"] = writer   # 答えた AI の名前（返事に付いてきたモデル名）
                except claude_bridge.ClaudeError as e:
                    # 2026-12-25: 前は GPU 側の Qwen に書かせて続けていた。指示が入ったか確かめていない文で曲を作らないよう、ここで止める
                    raise RuntimeError(what + "を書く AI を使えなかったので、曲を作るのをやめました（Modal の料金はかかっていません）: " + str(e)[:200])
                if state.get("cancel_requested"):
                    raise Cancelled()
            if not job.get("bgm"):
                add_readings(job)
            where = "Kaggle" if job.get("gpu") == "kaggle" else "Modal"
            set_state(phase=f"{where} に送っています", detail="")
            os.makedirs(tmp, exist_ok=True)
            jp = os.path.join(tmp, "job.json")
            json.dump(job, open(jp, "w"), ensure_ascii=False)
            # Modal に渡した内容（楽譜・歌詞・修正の操作）も残す。曲の情報はブラウザの中にしかないため、失敗したときに同じ内容で確かめ直せるように
            os.makedirs(LOGS, exist_ok=True)
            json.dump(job, open(os.path.join(LOGS, os.path.basename(folder) + ".job.json"), "w"), ensure_ascii=False)
            set_state(pid=start_worker(job, tmp), pushed_at=time.time(), running_at=time.time(), phase="Kaggle に送っています" if where == "Kaggle" else "Modal で作曲中")
        pid, again = state["pid"], 0
        if resume and not is_worker(pid, tmp):
            pid = 0
        while True:
            if not pid or not pid_alive(pid):
                # 受け取り係が、結果もエラーも残さずに消えていたら（Mac の再起動・サーバーの作り直しなど）、もう一度起動して続きから待つ
                if state.get("cancel_requested") or not can_take_over(job, tmp) or again >= 5:
                    break
                again += 1
                pid = start_worker(job, tmp)
                set_state(pid=pid)
            if state.get("cancel_requested"):
                set_state(phase="キャンセルしています")
                open(os.path.join(tmp, "cancel"), "w").close()   # 受け取り係は、この印があるときだけ Kaggle の処理を消す
                try:
                    os.killpg(pid, signal.SIGINT)   # Modal 側の処理も止まる
                except OSError:
                    pass
                for _ in range(30):
                    if not pid_alive(pid):
                        break
                    time.sleep(1)
                break
            # Modal から流れてくる経過（【経過】の行）を、生成中の画面に出す（2026-12-02 ユーザーの依頼）
            steps = progress_lines(os.path.join(tmp, "client.log"))
            if job.get("gpu") == "kaggle":   # 順番待ち・準備中・作曲中（worker/kaggle_yue2.py の【状態】の行）
                ph = kaggle_phase(os.path.join(tmp, "client.log"))
                if ph and ph != state.get("phase") and not state.get("cancel_requested"):
                    set_state(phase=ph)
            if steps and steps != state.get("progress"):
                set_state(progress=steps)
            time.sleep(1)
        if state.get("cancel_requested") and not os.path.exists(os.path.join(tmp, "done")):
            if os.path.exists(os.path.join(tmp, "remote.json")) and job.get("gpu") == "kaggle":   # 受け取り係がいなかった・消しきれなかったとき
                subprocess.run([sys.executable, os.path.join(WORKER, "kaggle_yue2.py"), os.path.join(tmp, "job.json"), tmp, "--cancel"], timeout=90)
            raise Cancelled()
        st = "COMPLETE" if os.path.exists(os.path.join(tmp, "done")) else "ERROR"
        set_state(finished_at=time.time(), phase="結果を取り込んでいます")
        out_dir = os.path.join(tmp, "outputs")
        if os.path.exists(os.path.join(tmp, "log.txt")):
            shutil.move(os.path.join(tmp, "log.txt"), os.path.join(folder, "log.txt"))
            # 曲を画面に取り込むと一時置き場は消えるので、Modal のログは別の場所にも残す（失敗の理由を後から確かめるため）
            os.makedirs(LOGS, exist_ok=True)
            shutil.copy(os.path.join(folder, "log.txt"), os.path.join(LOGS, os.path.basename(folder) + ".txt"))
        if job["mode"] == "edit":
            take_edit(out_dir, folder)
            try:
                trial_log.result(os.path.basename(folder), job, folder)
            except Exception as e:  # noqa: BLE001
                print("作り直しの結果をログに残せませんでした:", repr(e), flush=True)
        else:
            take_songs(out_dir, folder)
        range_fail, judged_any = 0, False   # 参考曲の高さに合わず音にしなかった回数 / 判定まで進んだ曲があったか
        judge_fails = []   # 判定に落ちた曲と、その理由（画面に出す）
        case_fails = []    # できなかった案と、その理由（「2案目: …」。新しく作る曲）
        if os.path.exists(os.path.join(out_dir, "generate_result.json")):
            _gr = json.load(open(os.path.join(out_dir, "generate_result.json")))
            range_fail, judge_fails, case_fails = _gr.get("range_failures", 0), _gr.get("judge_fails") or [], _gr.get("case_fails") or []
        if os.path.exists(os.path.join(out_dir, "results.json")):
            judged_any = bool(json.load(open(os.path.join(out_dir, "results.json"))))
        client_log, client_full = "", ""
        if os.path.exists(os.path.join(tmp, "client.log")):
            client_full = open(os.path.join(tmp, "client.log"), errors="replace").read()
            client_log = "".join(client_full.splitlines(True)[-15:])
        shutil.rmtree(tmp, ignore_errors=True)
        s = dict(state)
        timing = {"合計(秒)": round(time.time() - s["pushed_at"])}
        info = json.load(open(os.path.join(folder, "settings.json")))
        info["timing"] = timing
        if job.get("writer"):
            info["writer"] = job["writer"]   # 曲調の指示と歌詞を書いたのは Claude か Qwen か
        for k in ("writer_request", "writer_output", "orders"):   # AI に渡した文と、AI が書いたもの（画面で、指示の伝わり方を見せる）
            if job.get(k):
                info[k] = job[k]
        if case_fails:
            info["case_fails"] = case_fails   # できた案の画面に、できなかった案の理由も出す
        json.dump(info, open(os.path.join(folder, "settings.json"), "w"), ensure_ascii=False, indent=1)
        got = any(f.endswith((".mp3", ".flac")) and f != "original.mp3" for f in os.listdir(folder))
        try:
            if job.get("gpu") != "kaggle":
                modal_cost.record_run(folder, job, client_full, got)   # Modal の料金の見積もり: 見積もりと実際を記録に足す
        except Exception as e:  # noqa: BLE001
            print("Modal の料金の記録に失敗:", repr(e), flush=True)
        if st == "COMPLETE" and not got:
            # Modal は最後まで動いたが、渡せる曲がなかった（修正の指示を読み取れなかった・判定に合格しなかった など）
            # 何で落ちたかを、そのまま書く（2026-11-27: 「判定（キー・BPM・声）に合格した曲ができませんでした」では何で引っかかったか分からない）
            logp, er = os.path.join(folder, "log.txt"), os.path.join(folder, "edit_result.json")
            full_log = open(logp, errors="replace").read() if os.path.exists(logp) else client_full
            why = ""
            if case_fails:
                why = "\n".join(reject_text(x) for x in case_fails) if len(case_fails) > 1 else re.sub(r"^\d+案目: ", "", case_fails[0])
            elif judge_fails:
                why = "作った曲が判定に落ちました:\n" + "\n".join("・" + x for x in judge_fails)
            if os.path.exists(er):
                r = json.load(open(er))
                bad = [o for o in r.get("ops", []) if o.get("type") == "unsupported"]
                if bad:
                    why = "この修正はできませんでした: " + (bad[0].get("reason_ja") or "")
                else:
                    why = r.get("error") or r.get("reason") or why
            if not why:   # 結果を書く前に止まった。記録から理由を出す（2026-12-31 ユーザー「理由明示しろ」）
                why = crash_reason(full_log)
            if "\n" not in why and not why.endswith("。"):
                why = "理由: " + why + "。"
            if range_fail and not case_fails and not os.path.exists(er):
                why = (f"参考曲の歌の高さに合うメロディを作れませんでした（合わなかった回数: {range_fail}）。"
                       + ("ほかの回は、判定に落ちました:\n" + "\n".join("・" + x for x in judge_fails) if judge_fails else ""))
            set_state(running=False, phase="失敗", detail=why)
        elif st != "COMPLETE":
            msg = ("Kaggle" if job.get("gpu") == "kaggle" else "Modal") + " での処理が途中で止まりました。"
            log = os.path.join(folder, "log.txt")
            text = open(log, errors="replace").read() if os.path.exists(log) else client_log
            if ERR.search("\n".join(l.strip() for l in text.splitlines()[-40:])):
                msg += "\n理由: " + crash_reason(text) + "。\n\n記録の最後:"
            if os.path.exists(log):
                msg += "\n" + "".join(open(log, errors="replace").readlines()[-15:])
            elif client_log:
                msg += "\n" + client_log
            set_state(running=False, phase="失敗", detail=msg)
        else:
            set_state(running=False, phase="完了", detail="")
    except Cancelled:
        shutil.rmtree(folder, ignore_errors=True)  # 途中のファイルは残さない
        set_state(running=False, phase="キャンセルしました", detail="", cancelled=True)
    except Exception as e:  # noqa: BLE001
        set_state(running=False, phase="失敗", detail=str(e))


# ---------- できた曲の取り込み ----------
NO_REWRITE = "区切りごとにキーを変えた曲では、一部の区切りだけの書き直しはまだできません。メロディーを全部作り直すことはできます"


def key_label(key, scale, section_keys=None):
    if section_keys and key:
        f = lambda k: key_label(k.rstrip("m"), "minor" if k.endswith("m") else "major")
        return key_plan.text_of(section_keys, key + ("m" if scale == "minor" else ""), f)
    if not key:
        return "キー指定なし"
    k = key.replace("b", "♭").replace("#", "♯")
    return f"{k}{'マイナー' if scale == 'minor' else 'メジャー'}"


def judged_label(meta):
    k = (meta.get("key_judged") or "").split()
    return f"{k[0].replace('b', '♭').replace('#', '♯')}{'マイナー' if k[1] == 'minor' else 'メジャー'}" if len(k) == 2 else ""


def take_songs(out_dir, folder):
    """判定に合格した曲だけを取り込む。曲ごとに、修正に使う情報（楽譜・歌詞など）を同じ名前の .json に置く"""
    if not os.path.isdir(out_dir):
        return
    n = 0
    for f in sorted(os.listdir(out_dir)):
        if not f.endswith(".json") or not f.startswith("song"):
            continue
        meta = json.load(open(os.path.join(out_dir, f)))
        mp3 = os.path.join(out_dir, f[:-5] + ".mp3")
        if not meta.get("ok") or not os.path.exists(mp3):
            continue
        n += 1
        name = f"{n}曲目_BGM_{key_label(meta.get('key'), meta.get('scale'))}_BPM{meta.get('bpm')}" if meta.get("bgm") else f"{n}曲目_{judged_label(meta) or 'キー判定なし'}_BPM{meta.get('bpm_judged') or '?'}"
        shutil.move(mp3, os.path.join(folder, name + ".mp3"))
        json.dump(meta, open(os.path.join(folder, name + ".json"), "w"), ensure_ascii=False, indent=1)


REJECT_TE = {"足りなくなりました": "足りず", "なりませんでした": "ならず", "合いませんでした": "合わず", "終わりませんでした": "終わらず", "ありませんでした": "なく", "いませんでした": "おらず",
             "書けませんでした": "書けず", "できませんでした": "できず", "なりました": "なり", "止まりました": "止まり", "出ました": "出て"}   # 理由の文の終わり → 後ろに続く形


def reject_text(x):
    """「2案目: 理由」→ 画面に出す文（index.html の rejectText と同じ。2026-12-31 ユーザーの指定）"""
    k, why = re.match(r"(\d+)案目: ([\s\S]*)", x.replace("GPU の", "GPUの")).groups()
    if why == SKIP_LINE:   # 先の案の失敗で、始めなかった案
        return f"※{k}案目は、{why}"
    end = "曲を作れなかったため" if re.search(r"エラー|止まった|止まりました|メモリ|読めない|足りず", why) else "条件を満たせなかったため"
    if "\n" in why:
        return f"※{k}案目は、次の理由で{end}、棄却しました\n{why}"
    # 理由が 1 つなら、普通の 1 文にする（2027-01-01 ユーザー「「」の中に・があるのもおかしい」）
    m = re.match(r"・(\d+)〜(\d+)回目: (.*)", why)
    each, why = (f"{m[2]}/{m[2]}回とも", m[3]) if m and m[1] == "1" else ("", re.sub(r"^・?\d+回目: ", "", why))
    m = re.fullmatch(r"([^。]*?)(" + "|".join(REJECT_TE) + r")(（.*）)?", why)
    if m:
        return f"※{k}案目は、{each}{m[1]}{REJECT_TE[m[2]]}{m[3] or ''}、{end}、棄却しました"
    return f"※{k}案目は、{each}{end}、棄却しました（理由: {why}）"


KEEP_TRIES = 10   # 修正の各回の控え（_logs/…_tries）を残す数


def prune_tries():
    """修正の各回の控えは、新しい 10 回分だけ残す（2027-01-02 ユーザー。1 回 約24MB で増え続けていた）。完成した曲・文字の記録は消さない"""
    old = sorted(d for d in os.listdir(LOGS) if re.fullmatch(r"\d{8}-\d{6}_.*_tries", d))[:-KEEP_TRIES] if os.path.isdir(LOGS) else []
    for d in old:
        shutil.rmtree(os.path.join(LOGS, d), ignore_errors=True)


def take_edit(out_dir, folder):
    """修正の結果を取り込む。一部分だけの修正なら、元の曲（original.mp3）に差し替える"""
    res_path = os.path.join(out_dir, "edit_result.json")
    if not os.path.exists(res_path):
        return
    res = json.load(open(res_path))
    json.dump(res, open(os.path.join(folder, "edit_result.json"), "w"), ensure_ascii=False, indent=1)
    # 作り直しの各回の楽譜・情報・歌声を残す（合格しなかった回も。歌い始めが指定どおりにならない原因を調べるため。2026-11-21）
    keep = os.path.join(LOGS, os.path.basename(folder) + "_tries")
    for f in os.listdir(out_dir):
        if f.startswith("edit_try") and f.endswith((".json", ".mp3")):
            os.makedirs(keep, exist_ok=True)
            shutil.copy(os.path.join(out_dir, f), os.path.join(keep, f))
    prune_tries()
    cases = res.get("cases") or [res]   # 作る案が 2 つ以上なら、案ごとの結果（worker/modal_yue2.py の merge_edit）
    for c in cases:
        if c.get("ok"):
            try:
                take_edit_one(c, out_dir, folder, c.get("case"))
            except Exception as e:  # noqa: BLE001  1 案の取り込みに失敗しても、ほかの案の曲は渡す
                if not res.get("cases"):
                    raise
                c.update(ok=False, error="曲を取り込めませんでした: " + str(e)[:200])
    for f in ("original.mp3", "orig_timing.json"):
        if os.path.exists(os.path.join(folder, f)):
            os.remove(os.path.join(folder, f))
    if res.get("cases"):
        fails = [f"{c['case']}案目: {c.get('error') or c.get('reason') or '判定に落ちました'}" for c in cases if not c.get("ok")]
        res.update(ok=len(fails) < len(cases), case_fails=fails)
        if not res["ok"]:
            res["reason"] = "\n".join(reject_text(x) for x in fails)
    json.dump(res, open(os.path.join(folder, "edit_result.json"), "w"), ensure_ascii=False, indent=1)


def take_edit_one(res, out_dir, folder, case=None):
    """作り直した 1 案を取り込む。渡せなければ res を ok=False にし、理由を error に入れる"""
    pre = f"{case}案目_" if case else ""
    meta = json.load(open(os.path.join(out_dir, res["name"] + ".json")))
    new = os.path.join(out_dir, res["name"] + ".mp3")
    if meta.get("bgm"):
        name = f"{pre}修正版_BGM_{key_label(meta.get('key'), meta.get('scale'))}_BPM{meta.get('bpm')}"
        orig = os.path.join(folder, "original.mp3")
        if meta.get("keep_sec"):   # その秒より前は元の曲の音のまま、先だけを作り直した曲にする
            try:
                meta["join_match"] = round(splice.join_from(orig, new, meta["keep_sec"], os.path.join(folder, name + ".flac")), 3)
            except splice.SpliceError as e:
                res.update(ok=False, error="作り直した所を元の曲につなげられませんでした: " + str(e))
                return
        else:
            shutil.move(new, os.path.join(folder, name + ".mp3"))
        meta["case"] = case
        json.dump(meta, open(os.path.join(folder, name + ".json"), "w"), ensure_ascii=False, indent=1)
        return
    # 歌い出しの高さは合っていて拍だけが違う言葉は、Mac の上で、その言葉の声だけを指定の拍へ動かして直す（worker/beat_fix.py。Modal は使わない）
    # 指定どおりでない歌い出しが残っている曲は渡さない（Modal 側の古い作りで「拍は Mac で直す」として合格にした曲も含む）
    left0 = [r for r in (meta.get("entry_check") or []) if not r.get("合った")]
    if left0:
        res.update(ok=False, error="歌い出しが指定どおりにならなかったので、曲は渡しません:\n" + "\n".join(
            f"・{r_.get('区切り')}の「{r_.get('言葉')}」: 高さ {r_.get('高さ', '-')}" + (f"（指定 {r_.get('指定の高さ')}）" if r_.get("指定の高さ") else "")
            + (f"・{r_.get('拍') or '-'}（指定 {r_.get('指定の拍')}）" if r_.get("指定の拍") else "") for r_ in left0))
        return
    # 2026-11-27: 出来上がった音をアプリが書き換える直しはしない（ユーザーの判断）。下は使わない
    if False and any(not r.get("合った") and r.get("_pitch_ok") for r in (meta.get("entry_check") or [])):
        set_state(phase="歌い出しの拍を直しています")
        try:
            sys.path.insert(0, WORKER)
            import beat_fix
            reps = beat_fix.fix_song(new, meta, new)
            if reps:
                done_ = [f"{r_['区切り']}の「{r_['言葉']}」" for r_ in reps if r_.get("結果") == "直しました"]
                left_ = meta.get("entry_unfixed") or []
                note_ = ("歌い出しの拍を直しました: " + "、".join(done_)) if done_ else ""
                if left_:
                    note_ += ("（" if note_ else "") + "指定どおりにできなかった所があります: " + "、".join(
                        f"{r_.get('区切り')}の「{r_.get('言葉')}」（{r_.get('高さ', '-')}・{r_.get('拍', '-')}）" for r_ in left_) + ("）" if done_ else "")
                base_ = (res.get("summary") or "").split("（歌い始めのうち")[0]
                res["summary"] = base_ + ("（" + note_ + "）" if note_ else "")
                res["entry_note"] = note_
                if left_:
                    # 拍を直しきれなかった所があれば、曲は渡さない（2026-11-26: 指定どおりでない曲は渡さない）
                    res.update(ok=False, error="歌い出しの拍を直しきれなかったので、曲は渡しません:\n" + "\n".join(
                        f"・{r_.get('区切り')}の「{r_.get('言葉')}」: {r_.get('拍', '-')}（指定 {r_.get('指定の拍', '-')}）" for r_ in left_))
                    return
        except Exception as e:  # noqa: BLE001
            # 直せなかったら、指定どおりでない曲は渡さない
            res.update(ok=False, error="歌い出しの拍を直せなかったので、曲は渡しません: " + str(e)[:300])
            return
    name = f"{pre}修正版_{judged_label(meta) or 'キー判定なし'}_BPM{meta.get('bpm_judged') or '?'}"
    dst = os.path.join(folder, name + ".mp3")
    orig = os.path.join(folder, "original.mp3")
    secs = meta.get("splice_sections")
    if secs and os.path.exists(orig):
        # 差し替えた曲は FLAC で保存する（mp3 に保存し直すと、修正していない部分も少し変わるため）
        dst = os.path.join(folder, name + ".flac")
        tpath = os.path.join(folder, "orig_timing.json")
        orig_timing = json.load(open(tpath)) if os.path.exists(tpath) else None
        try:
            r = splice.splice(orig, new, secs, dst, orig_timing)
        except splice.SpliceError as e:
            # 黙って曲全体の作り直しを渡したりせず、失敗として知らせる
            res.update(ok=False, error="修正した部分だけを元の曲に差し替えられませんでした: " + str(e))
            if os.path.exists(dst):
                os.remove(dst)
            return
        meta["splice_offset"], meta["splice_used"] = r["offset"], r["sections"]
        meta["spliced"] = True
        # 差し替えた曲で、歌詞の時間を合わせ直す（元の曲と新しい曲が混ざっているため）
        set_state(phase="歌詞の時間を合わせています")
        timing, rate, method = align_audio(dst, meta["lyrics"], meta.get("abc"))
        if timing:
            meta["lyric_timing"], meta["lyric_match_rate"], meta["lyric_timing_method"] = timing, rate, method
    else:
        shutil.move(new, dst)
        meta["spliced"] = False
    meta["case"] = case
    json.dump(meta, open(os.path.join(folder, name + ".json"), "w"), ensure_ascii=False, indent=1)


def list_runs():
    """一時置き場にある、ブラウザがまだ受け取っていない回の一覧（生成中の回は除く）"""
    runs = []
    with lock:
        busy = state.get("folder") if state.get("running") else None
    for name in sorted(os.listdir(SONGS), reverse=True):
        d = os.path.join(SONGS, name)
        if not os.path.isdir(d) or name == busy:
            continue
        try:
            info = json.load(open(os.path.join(d, "settings.json")))
        except Exception:  # noqa: BLE001
            info = {}
        songs = []
        for f in sorted(os.listdir(d), key=lambda f: (int((re.match(r"\d+", f) or [0])[0]), f)):   # 10 案目が 2 案目より前に来ないように、番号の順
            if f.endswith((".mp3", ".flac")) and f != "original.mp3":
                meta = {}
                if os.path.exists(os.path.join(d, os.path.splitext(f)[0] + ".json")):
                    meta = json.load(open(os.path.join(d, os.path.splitext(f)[0] + ".json")))
                songs.append({"name": f, "meta": meta})
        edit = None
        if os.path.exists(os.path.join(d, "edit_result.json")):
            edit = json.load(open(os.path.join(d, "edit_result.json")))
        runs.append({"folder": name, "settings": info, "songs": songs, "edit": edit})
    return runs


# ---------- API ----------
api = FastAPI(title="曲生成アプリ", docs_url=None, redoc_url=None)
online.install(api)
store.install(api)


class GenerateForm(BaseModel):
    gpu: str = "modal"         # どこで作るか（設定）: modal か kaggle
    kind: str = "song"         # song（歌）か bgm（歌のない曲）
    prompt: str
    lyrics: str = ""
    auto_lyrics: bool = False
    n_songs: int
    cfg_scale: float = 1.0     # YuE2 への指示の強さ（cfg_scale。右上の設定で 0〜20 を 0.1 刻みで選ぶ。初期値 1.0）
    reference: str = ""        # アップロードした参考曲の番号（/reference の返事）
    reference_name: str = ""   # 参考曲のファイル名（表示用）
    reference_part: str = ""   # 参考曲が曲の一部のとき、ユーザーが答えたどの部分か（Aメロ／Bメロ／サビ／Cメロ）
    melody_shift: int = 0      # YuE2 が書いた歌のメロディを、音にする前にキーの音階に沿って何度分動かすか（-2 = 3 度下げる）


class ChatForm(BaseModel):
    meta: dict             # 曲の楽譜・曲調の指示・歌詞など
    history: list = []     # これまでの会話 [{"role": "user"|"assistant", "text": ...}]
    message: str
    chat_id: str = ""      # 画面の「キャンセル」で止めるための印
    allow_write: bool = False   # 「書き換えてもいいですか？」に「はい」を押したとき。この 1 回だけ、アプリのプログラムを書き換えてよい
    reference: str = ""    # 相談の欄で選んだ参考曲の番号（/reference の返事。なければ空）
    reference_part: str = ""   # 参考曲が曲の一部のとき、どの部分か
    reference_name: str = ""   # 参考曲の名前（表示用）
    proposals: list = []   # この曲の会話で出た提案（古い順。ops・details・instructions・kept）。決まった条件をアプリが残すため（conditions.py）
    since: list = []       # その提案のあとにユーザーが送った文。条件を外す根拠は、ここと今回の発言にあるものだけ
    has_proposal: bool = False   # この曲の会話に、作り直せる提案がもう出ているか（「作って」と言われたとき、それで始められるか）


class AlignForm(BaseModel):
    lyrics: str
    abc: str = ""
    audio_b64: str


class EditForm(BaseModel):
    gpu: str = "modal"         # どこで作り直すか（設定）: modal か kaggle
    request: str           # 修正の指示（「サビをもっと低く」など）
    ops: list = []         # チャットで Claude と決めた修正の操作（空なら GPU 側の Qwen が request を読み取る）
    summary: str = ""
    song_title: str        # 画面に出す元の曲の名前
    meta: dict             # 元の曲の楽譜・曲調の指示・歌詞・seed など
    audio_b64: str         # 元の曲の音声（一部分だけの修正のとき、ここに差し替える）
    edit_root: str = ""    # 最初の曲（「回の id/曲のファイル名」）。修正した曲は、画面ではこの曲と同じ所の下に並べる
    edit_parent: str = ""  # 直接の元になった曲（同じ書き方）
    new_title: str = ""    # 相談でタイトルも変えたときの、新しいタイトル
    n_songs: int = 1       # 作る案の数（1〜10）。案ごとに GPU を 1 台使い、同時に作る
    summarized: bool = False   # request が、これまでの指示を Claude が要約したものか
    cfg_scale: float | None = None   # 設定（右上の ⚙）の「YuE2 への指示の強さ」（0〜20）。なければ元の曲と同じ強さ
    reference: str = ""    # 相談の欄で選んだ参考曲の番号。あれば、その参考曲の音域で書き直しを確かめる
    reference_part: str = ""   # 参考曲が曲の一部のとき、どの部分か


def error(code, msg):
    return JSONResponse(status_code=code, content={"error": msg})


@api.exception_handler(RequestValidationError)
async def bad_input(request: Request, exc: RequestValidationError):
    return error(400, "入力を確認してください: " + "; ".join(f"{'.'.join(map(str, e['loc'][1:]))} {e['msg']}" for e in exc.errors()))


def inbox_path(*parts):
    """一時置き場の中のパスだけを許す（../ などで外に出ようとしたら None）"""
    p = os.path.realpath(os.path.join(SONGS, *parts))
    return p if p.startswith(os.path.realpath(SONGS) + os.sep) else None


@api.get("/", response_class=HTMLResponse)
def index():
    # ブラウザに画面を保存させない（直した画面が、再読み込みで必ず反映されるようにする）
    return HTMLResponse(open(os.path.join(APP, "index.html"), encoding="utf-8").read(),
                        headers={"Cache-Control": "no-store"})


@api.get("/modal_cost")
def modal_cost_estimate(mode: str = "generate", n_songs: int = 1, prompt: str = "", gpu: str = "modal"):
    """Modal の料金の見積もり（新しく作るときの画面用）。前の日までの回の実際の料金も、ついでに明細から取ってくる"""
    if gpu == "kaggle":
        return kaggle_cost()
    threading.Thread(target=modal_cost.fill_billing, daemon=True).start()
    if mode == "bgm":
        return modal_cost.estimate("bgm", n_songs=max(1, min(10, n_songs)))
    try:
        q = parse_prompt(prompt)   # 区切りごとにキーを変える・早口やゆったりにすると、楽譜を書く時間が長くなる
        sk = bool(q["section_keys"] or (q["tonic"] is not None and q["bpm"] and orders.read(q["caption"], prompt)["speed"]))
    except Exception:  # noqa: BLE001  書いている途中の文
        sk = False
    return modal_cost.estimate("generate" if mode != "edit" else "edit", n_songs=max(1, min(10, n_songs)), section_keys=sk)


class ModalCostEditForm(BaseModel):
    gpu: str = "modal"
    bgm: bool = False
    n_songs: int = 1
    ops: list = []
    abc: str = ""


@api.post("/modal_cost_edit")
def modal_cost_edit(body: ModalCostEditForm):
    """Modal の料金の見積もり（見積もりの付いていない、前からある修正の提案に、画面を開いたときに付ける）"""
    if body.gpu == "kaggle":
        return kaggle_cost()
    n = max(1, min(10, body.n_songs))
    return modal_cost.estimate("bgm", n_songs=n) if body.bgm else modal_cost.estimate("edit", body.ops, body.abc or None, n_songs=n)


@api.get("/capabilities")
def capabilities():
    """できること・できないことの一覧（画面の「できること」。修正の会話の Claude も同じファイルを読む）"""
    return JSONResponse(json.load(open(os.path.join(APP, "capabilities.json"), encoding="utf-8")), headers={"Cache-Control": "no-store"})


@api.get("/version")
def version():
    """画面の版。画面はこれを定期的に見て、変わっていたら自動で読み込み直す（2026-11-17: 開きっぱなしの古い画面が、
    新しい時間合わせのやり方を知らないまま古い時間で光らせ続け、「直った」のに画面が変わらなかった）"""
    return {"page": os.path.getmtime(os.path.join(APP, "index.html")), "timing": ALIGN_METHOD}


@api.get("/status")
def status():
    with lock:
        return dict(state, now=time.time())


@api.get("/runs")
def runs():
    return list_runs()


@api.get("/songs/{path:path}")
def song(path: str, download: int = 0):
    # FileResponse は Range（Safari が音声を部分ごとに取りに来る）にも対応している
    f = inbox_path(path)
    if not f or not os.path.isfile(f):
        return error(404, "not found")
    media = "audio/mpeg" if f.endswith(".mp3") else ("audio/flac" if f.endswith(".flac") else "audio/wav")
    if download:  # ブラウザの「ダウンロード」フォルダに保存させる
        return FileResponse(f, media_type=media, filename=os.path.basename(f))
    return FileResponse(f, media_type=media)


@api.post("/ack")
def ack(run: str):
    # ブラウザが曲を保存し終わったので、一時置き場から消す（生成中の回は消さない）
    d = inbox_path(run)
    with lock:
        busy = state.get("running") and state.get("folder") == run
    if run and d and not busy and os.path.isdir(d):
        shutil.rmtree(d)
    return {"ok": True}


@api.post("/cancel")
def cancel():
    with lock:
        if not state.get("running"):
            return error(409, "生成中ではありません")
        if state.get("finished_at"):
            return error(409, "もう曲ができあがっていて、受け取っている最中なのでキャンセルできません")
        state["cancel_requested"] = True
        save_state()
    return {"ok": True}


@api.post("/reference")
async def upload_reference(request: Request):
    """参考曲を受け取る（ファイルの中身をそのまま本文で送る。ファイル名は X-Filename に URL の形で）"""
    from urllib.parse import unquote
    name = unquote(request.headers.get("x-filename", ""))
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in REF_EXTENSIONS:
        return error(400, "参考曲は wav / mp3 / flac / m4a / ogg / mp4 のファイルにしてください")
    data = await request.body()
    if not data:
        return error(400, "ファイルが空です")
    tmp = os.path.join(REF_UPLOADS, f"_tmp_{os.getpid()}_{time.time_ns()}.{ext}")
    open(tmp, "wb").write(data)
    ref = f"{ref_pipeline.file_id(tmp)}.{ext}"
    os.replace(tmp, os.path.join(REF_UPLOADS, ref))
    return {"ok": True, "reference": ref, "name": name}


class RefInfoForm(BaseModel):
    reference: str


@api.post("/reference_info")
def reference_info(body: RefInfoForm):
    """参考曲を分析して、曲全体か一部かを返す（一部なら、画面がどの部分かをユーザーに聞く）。同じ曲は 2 回目から分析を使い回す"""
    import ref_analyze
    ref = body.reference
    if not re.fullmatch(r"[0-9a-f]{16}\.[a-z0-9]+", ref or "") or not os.path.exists(os.path.join(REF_UPLOADS, ref)):
        return error(400, "参考曲が見つかりません。もう一度選んでください")
    try:
        ana, _ = analyze_reference(os.path.join(REF_UPLOADS, ref), None, quiet=True)
    except Exception as e:  # noqa: BLE001
        return error(500, f"参考曲を分析できませんでした: {e}")
    return {"full": ref_analyze.is_full_song(ana), "length": ana.get("曲の長さ（秒）")}


@api.post("/generate")
def generate(body: GenerateForm):
    form = body.model_dump()
    with lock:
        if state.get("running"):
            return error(409, "前の生成がまだ終わっていません")
    try:
        job, parsed = make_job(form)
        if not form["prompt"].strip():
            raise ValueError("「どんなBGMを作るか」が空です" if job.get("bgm") else "「どんな曲を作るか」が空です")
        want = orders.read(job["description"], job.get("asked"))   # 長さが 1 つに決められない・早口とゆったりが同じ所にある、などのときは、始める前に知らせる
        if want["range_only"] and not job.get("bgm"):   # 歌の高さを参考曲に合わせる区切りが選ばれている
            if not job.get("reference"):
                raise ValueError("「" + pitch_range.only_ja(want["range_only"]) + "だけ音域を合わせる」には、参考曲が必要です。参考曲をアップロードしてください")
            no = [] if job["auto_lyrics"] else pitch_range.only_missing(want["range_only"], pitch_range.NAME_JA, job["lyrics"])
            if no:
                raise ValueError("。".join(no))
            job["range_only"] = want["range_only"]
        if want["speed"] and not job.get("bgm"):
            no = [] if job["auto_lyrics"] else pitch_range.parts_missing(want["speed"], job["lyrics"])
            if no:
                raise ValueError(f"早口・ゆったりにする{'・'.join(no)}が、歌詞にありません")
            job["speed_want"] = want["speed"]   # できた歌の速さの確かめに使う（キー・BPM の指定がなくても確かめる。2027-01-01）
        if want["speed"] and not job.get("bgm") and job["key"] and job["bpm"]:   # 早口・ゆったりの枠（楽譜の頭にキーと BPM を書けるときだけ。ないときは言葉だけで伝える）
            job["speed_plan"] = want["speed"]
            no = [] if job["auto_lyrics"] else speed_frame.impossible(job["lyrics"], job["speed_plan"], job["bpm"])
            if no:   # 自分で書いた歌詞の量では、頼まれた速さに絶対にならない
                raise ValueError("。".join(no) + "。歌詞の量か、速さの指定を変えてください")
    except Exception as e:  # noqa: BLE001
        return error(400, f"入力を確認してください: {e}")
    if not form["prompt"].strip():
        return error(400, "「どんな曲を作るか」が空です")
    if not job.get("bgm") and not job["auto_lyrics"] and not form["lyrics"].strip():
        return error(400, "歌詞が空です。歌詞を書くか、「おまかせ」を選んでください")
    job["gpu"] = "kaggle" if form["gpu"] == "kaggle" else "modal"
    try:
        job["modal_cost_estimate"] = modal_cost.estimate("bgm" if job.get("bgm") else "generate", n_songs=job.get("n_songs", 1), section_keys=bool(job.get("section_keys") or job.get("speed_plan")))   # Modal の料金の見積もり
    except Exception:  # noqa: BLE001
        pass
    key_part = (parsed["key_text"] or "キー指定なし").replace(" ", "")
    name = time.strftime("%Y%m%d-%H%M%S") + f"_{key_part}_" + (f"BPM{job['bpm']}" if job["bpm"] else "BPM指定なし")
    folder = os.path.join(SONGS, name)
    os.makedirs(folder)
    json.dump({"form": form, "parsed": parsed, "job": job}, open(os.path.join(folder, "settings.json"), "w"),
              ensure_ascii=False, indent=1)
    with lock:
        state.clear()
        state.update(running=True, folder=name, job=job, started_at=time.time(), phase="準備中")
        save_state()
    threading.Thread(target=run_job, args=(job, folder), daemon=True).start()
    return {"ok": True, "folder": name}


def fill_ref(meta, measure=False):
    """前の版で作った曲の「参考曲の高さの目標」を、今の測り方（歌った長さで数えた音の内訳。worker/ref_pitch.py）と歌の速さに直す。
    保存してある参考曲の分析の中から、目標がまったく同じものを探す。measure: 内訳をまだ測っていない参考曲なら、ここで測る（数分かかる）"""
    r = meta.get("range_target") or {}
    if not r.get("targets") or r.get("hist") and r.get("rates"):
        return meta
    import ref_analyze
    for f in glob.glob(os.path.join(REFS, "*", "analysis.json")):
        try:
            ana = json.load(open(f))
            old = ref_analyze.old_range_target(ana)
        except Exception as e:   # noqa: BLE001
            print("参考曲の分析を読めませんでした:", e, flush=True)
            continue
        if not old or old["targets"] != r["targets"] or old.get("floor") != r.get("floor"):
            continue
        song = next(iter(glob.glob(os.path.join(REF_UPLOADS, os.path.basename(os.path.dirname(f)) + ".*"))), None)
        if measure and song and ref_pipeline.pitch_old(ana):
            ana, _ = analyze_reference(song, meta.get("bpm"), quiet=True)
        return dict(meta, range_target=same_only(ref_analyze.range_target(ana), meta))
    return meta


@api.post("/chat")
def chat(body: ChatForm):
    form = body.model_dump()
    meta = fill_ref(form["meta"])
    if not form["message"].strip():
        return error(400, "メッセージが空です")
    if not meta.get("abc") or not meta.get("lyrics"):
        return error(400, "この曲には修正に必要な情報（楽譜など）がありません")
    if form.get("reference"):
        try:
            rt, summary, ana = reference_meta(form["reference"], meta.get("bpm"), form.get("reference_part"))
            meta = dict(meta, range_target=same_only(rt, meta) or meta.get("range_target"), reference_summary=summary, reference_ana=ana, reference_name=form.get("reference_name") or "")
        except Exception as e:  # noqa: BLE001
            return error(400, f"参考曲を分析できませんでした: {e}")
    claude_bridge.CANCEL.key = form.get("chat_id") or None
    dev = "read" if claude_bridge.dev_enabled() and not state.get("running") else ""   # 曲を作っている間は、ソースコードを直させない（途中で起動し直さないため）
    if form["allow_write"]:
        if not dev:
            claude_bridge.CANCEL.key = None
            return error(409, "曲を作っている間は、プログラムを書き換えられません。終わってからもう一度「はい」を押してください" if claude_bridge.dev_enabled()
                         else "プログラムを書き換えられるのは、設定の「AI による書き換え」が ON で、「相談する AI」が Claude のときだけです")
        dev = "write"
    write = dev == "write"
    if write:
        git("add", "-A"); git("commit", "-qm", "アプリの Claude が直す前の状態")
    try:
        secs = abc_edit.sections(meta["abc"])
        out = (claude_bridge.bgm_chat if meta.get("bgm") else claude_bridge.chat)(meta, secs, form["history"], form["message"].strip(), dev=dev, running=bool(state.get("running")),
                                                                                      has_proposal=bool(form.get("has_proposal")), proposals=form["proposals"], since=form["since"])
        if out.get("ready") and out.get("ops"):
            try:
                out["modal_cost"] = (modal_cost.estimate("bgm") if meta.get("bgm") else modal_cost.estimate("edit", out["ops"], meta.get("abc")))["text"]   # Modal の料金の見積もり
            except Exception:  # noqa: BLE001
                pass
        if not write:
            return out
    except claude_bridge.ClaudeError as e:
        if write:
            git("checkout", "--", "."); git("clean", "-fdq")   # 途中で止まったら、書きかけの変更は残さない
        return error(503, str(e))
    finally:
        claude_bridge.CANCEL.key = None
    return dict(out, **dev_commit("アプリの Claude の修正: " + form["message"].strip()[:60]))


class FitLyricsForm(BaseModel):
    meta: dict
    ops: list = []
    request: str = ""
    said: list = []   # ユーザーが相談で書いた文（自分で書いた歌詞は変えないため）
    chat_id: str = ""


@api.post("/fit_lyrics")
def fit_lyrics(body: FitLyricsForm):
    """作り始める前に、AI が書いた歌詞の音の数を、提案した早口・ゆったりの目安に合わせる"""
    claude_bridge.CANCEL.key = body.chat_id or None
    try:
        ops, changed = claude_bridge.fit_lyrics(body.meta, claude_bridge.add_pace(body.ops, body.request), [str(t) for t in body.said])
        return {"ops": ops, "changed": changed}
    except claude_bridge.ClaudeError as e:
        return error(503, str(e))
    finally:
        claude_bridge.CANCEL.key = None


class ChatCancelForm(BaseModel):
    chat_id: str


@api.post("/chat_cancel")
def chat_cancel(body: ChatCancelForm):
    """画面の「キャンセル」: 考え中の Claude を止める"""
    return {"stopped": claude_bridge.cancel(body.chat_id)}


# ---------- アプリを直す（アプリの Claude がソースコードを直す。app/dev_mode.json で止められる） ----------
REPO = os.path.dirname(APP)


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def restart_soon():
    """書き換えたソースコードを使うため、少し待ってからアプリを起動し直す（ブラウザは開かない）"""
    py = sys.executable
    cmd = f"sleep 1.5; kill {os.getpid()}; sleep 1.5; cd {json.dumps(REPO)} && MG_NO_BROWSER=1 nohup {json.dumps(py)} app/server.py >> app/_logs/server_restart.log 2>&1 &"
    subprocess.Popen(["/bin/sh", "-c", cmd], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def dev_commit(label):
    """アプリの Claude が変えたファイルを記録し、画面に出す情報を返す（.py を変えたらアプリを起動し直す）"""
    git("add", "-A")
    changed = [l for l in git("diff", "--cached", "--name-only").stdout.splitlines() if l]
    if not changed:
        return {"changed": []}
    diff = git("diff", "--cached").stdout[:30000]
    git("commit", "-qm", label)
    restart = any(f.endswith(".py") for f in changed)
    if restart:
        restart_soon()
    return {"changed": changed, "diff": diff, "commit": git("rev-parse", "HEAD").stdout.strip(),
            "restart": restart, "reload": any(f.endswith(".html") for f in changed)}


@api.get("/ai_write")
def ai_write_get():
    """設定の「AI による書き換え」と、試した結果の記録（まだ聞いていない結果も）"""
    on = claude_bridge.write_enabled()
    return dict(trial_log.view(on), enabled=on)


class AiWriteForm(BaseModel):
    enabled: bool


@api.post("/ai_write")
def ai_write_set(body: AiWriteForm):
    claude_bridge.set_write(body.enabled)
    return ai_write_get()


class TrialForm(BaseModel):
    ids: list[str] = []   # 作り直しの結果への答え
    yes: bool = True
    note: str = ""        # 「はい」を押した感想
    bgm: bool = False


@api.post("/trials")
def trials_add(body: TrialForm):
    """「記録に書き足してもいいですか？」への答え"""
    if not claude_bridge.write_enabled():
        return error(409, "設定の「AI による書き換え」が OFF なので、記録に書き足せません")
    if body.note.strip():
        trial_log.note(body.note, body.bgm)
    else:
        trial_log.answer(body.ids, body.yes)
    return ai_write_get()


@api.delete("/trials/{rid}")
def trials_delete(rid: str):
    trial_log.delete(rid)
    return ai_write_get()


@api.get("/dev_status")
def dev_status():
    return {"enabled": claude_bridge.dev_enabled()}


class DevRevertForm(BaseModel):
    commit: str


@api.post("/dev_revert")
def dev_revert(body: DevRevertForm):
    """アプリの Claude の 1 回分の修正を取り消す（取り消したことも記録に残す）"""
    if not re.fullmatch(r"[0-9a-f]{7,40}", body.commit or ""):
        return error(400, "取り消す修正が分かりません")
    files = [l for l in git("show", "--name-only", "--format=", body.commit).stdout.splitlines() if l]
    r = git("revert", "--no-edit", body.commit)
    if r.returncode != 0:
        git("revert", "--abort")
        return error(409, "取り消せませんでした（あとの修正と重なっています）: " + (r.stderr or r.stdout)[-300:])
    if any(f.endswith(".py") for f in files):
        restart_soon()
    return {"ok": True, "restart": any(f.endswith(".py") for f in files), "reload": any(f.endswith(".html") for f in files)}


class TitleForm(BaseModel):
    lyrics: str
    style: str = ""


@api.post("/title")
def song_title(body: TitleForm):
    """歌詞をもとに、曲のタイトルを AI に付けさせる（タイトルのない曲に、画面から自動で頼む）"""
    if not body.lyrics.strip():
        return error(400, "歌詞がありません")
    try:
        t, writer = claude_bridge.title(body.lyrics, body.style)
        print(time.strftime("%H:%M:%S"), f"タイトル: {t}（{writer}）", flush=True)
        return {"title": t, "writer": writer}
    except claude_bridge.ClaudeError as e:
        print(time.strftime("%H:%M:%S"), f"タイトル: 失敗 / {e}", flush=True)
        return error(503, str(e))


@api.get("/llm")
def llm_get():
    """歌詞を書く・修正を相談する AI の設定の状態"""
    import ai_choice
    return dict(ai_choice.status(), name=claude_bridge.writer_name())


class LLMForm(BaseModel):
    ai: str
    model: str | None = None   # None はモデルの選択を変えない。"" は「おまかせ」


@api.post("/llm")
def llm_set(body: LLMForm):
    """設定画面の「相談する AI」（Claude / ChatGPT / Gemini）と、そのモデルを切り替える"""
    import ai_choice
    try:
        ai_choice.choose(body.ai, body.model)
    except ai_choice.LLMError as e:
        return error(400, str(e))
    return llm_get()


@api.post("/align")
def align(body: AlignForm):
    """今ある曲の歌詞の時間を合わせる（1〜3分かかる。終わるまで返事を待たせる）"""
    import base64
    form = body.model_dump()
    tmp = tempfile.mkdtemp(prefix="music-generator-")
    try:
        p = os.path.join(tmp, "song.mp3")
        open(p, "wb").write(base64.b64decode(form["audio_b64"]))
        timing, rate, method = align_audio(p, form["lyrics"], form["abc"] or None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n = sum(len(l.get("units", [])) for l in timing or [])
    print(time.strftime("%H:%M:%S"), f"歌詞の時間合わせ: {'成功' if timing else '失敗'} / 方法 {method} / 一致 {rate} / 言葉 {n}", flush=True)
    if not timing:
        return error(500, "歌詞の時間を合わせられませんでした")
    return {"lyric_timing": timing, "lyric_match_rate": rate, "lyric_timing_method": method}


# できている曲のキー・転調・外れ音の測り直し（「!」のデータがない前の曲。worker/key_song.py。Mac の中だけで動き、Modal・Claude は使わない）
KEY_CACHE = os.path.join(APP, "_key_cache")
os.makedirs(KEY_CACHE, exist_ok=True)
KEY_JUDGE_DIR = os.environ.get("MG_SEPARATOR_APP") or os.path.expanduser("~/Downloads/music-separator/backend/app")   # worker/key_song.py が使う判定
KEY_LOCK = threading.Lock()      # 重いので 1 曲ずつ
KEY_JOBS = {}                    # 曲の番号 → {"state": "waiting" / "running" / "error", "error": 文}


def key_song_run(sid, src):
    tmp = src + ".json"
    with KEY_LOCK, heavy.turn():
        KEY_JOBS[sid] = {"state": "running"}
        try:
            p = subprocess.run(["nice", "-n", "10", ref_pipeline.SEPARATOR_PY, os.path.join(WORKER, "key_song.py"), src, tmp],
                               cwd=WORKER, capture_output=True, text=True, timeout=3600)
            if p.returncode or not os.path.exists(tmp):
                raise RuntimeError(((p.stderr or "").strip().splitlines() or ["原因不明"])[-1][:200])
            os.replace(tmp, os.path.join(KEY_CACHE, sid + ".json"))
            KEY_JOBS.pop(sid, None)
        except Exception as e:  # noqa: BLE001
            print("キーの測り直しに失敗:", e, flush=True)
            KEY_JOBS[sid] = {"state": "error", "error": f"測り直せませんでした: {e}"}
        finally:
            for f in (src, tmp):
                if os.path.exists(f):
                    os.remove(f)


@api.post("/key_song")
async def key_song(request: Request):
    """曲の音声（本文）のキーの測り直しを始める。返した番号で GET /key_song/番号 に聞くと、終わったら結果が返る。同じ曲は結果を使い回す"""
    import hashlib
    data = await request.body()
    if not data:
        return error(400, "音声データがありません")
    h = hashlib.sha256(data)
    for f in ("key_analysis.py", "sections.py", "kj/keyjudge.py"):   # 判定のプログラムが変わったら、前の結果を使い回さない（2027-01-01）
        p = os.path.join(KEY_JUDGE_DIR, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    sid = h.hexdigest()[:32]
    if not os.path.exists(os.path.join(KEY_CACHE, sid + ".json")) and KEY_JOBS.get(sid, {}).get("state") not in ("waiting", "running"):
        src = os.path.join(KEY_CACHE, f"_tmp_{sid}.mp3")
        open(src, "wb").write(data)
        KEY_JOBS[sid] = {"state": "waiting"}
        threading.Thread(target=key_song_run, args=(sid, src), daemon=True).start()
    return {"id": sid}


@api.get("/key_song/{sid}")
def key_song_state(sid: str):
    if not re.fullmatch(r"[0-9a-f]{32}", sid):
        return error(400, "番号が違います")
    p = os.path.join(KEY_CACHE, sid + ".json")
    if os.path.exists(p):
        return {"state": "done", **json.load(open(p))}
    return KEY_JOBS.get(sid) or {"state": "error", "error": "測り直しが途中で止まりました。もう一度押してください"}


class SingSpeedForm(BaseModel):
    timing: list


@api.post("/sing_speed")
def sing_speed_api(body: SingSpeedForm):
    """歌の早口度合い（区切りごとの 1 秒あたりの音の数と、ゆっくり・普通・早口）。歌詞の時間合わせの結果だけで計算する（app/sing_speed.py）"""
    import sing_speed
    return sing_speed.measure(body.timing) or {"parts": [], "total": None}


class AccPlacesForm(BaseModel):
    accidentals: list
    timing: list | None = None


@api.post("/acc_places")
def acc_places_api(body: AccPlacesForm):
    """「!」に出す外れ音の場所。続いている同じ音を 1 つにまとめ、歌詞の言葉どおりの文にする（app/acc_text.py）"""
    import acc_text
    return {"accidentals": acc_text.places(body.accidentals, body.timing)}


class TimingCheckForm(BaseModel):
    lyrics: str


@api.post("/timing_check")
def timing_check(body: TimingCheckForm):
    """前の方法（ctc25）で合わせた歌詞の時間を、合わせ直す必要があるか（2026-12-02: 読みの分け方を直した。変わる言葉がある曲だけ合わせ直す）"""
    sys.path.insert(0, WORKER)
    import align as align_lib
    return {"realign": align_lib.needs_realign(body.lyrics)}


NAME_JA = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "chorus": "サビ", "bridge": "Cメロ", "outro": "アウトロ", "interlude": "間奏"}


def section_labels(abc):
    """修正の「どこの」の選択肢: 歌のある区切りだけ、[{"index", "label"}]（1番のAメロ、ラスサビ など）"""
    secs = abc_edit.sections(abc)
    n_chorus = sum(1 for s in secs if s[1] == "chorus")
    out = []
    for i, name, occ, a, b, lo, hi in secs:
        if lo is None:   # 歌のない区切り（イントロなど）は選べない
            continue
        ja = NAME_JA.get(name, name)
        if name == "chorus" and n_chorus >= 3 and occ == n_chorus:
            label = "ラスサビ"
        elif name in ("verse", "pre-chorus", "chorus"):
            label = f"{occ}番の{ja}"
        else:
            label = ja if sum(1 for s in secs if s[1] == name) == 1 else f"{ja}（{occ}回目）"
        out.append({"index": i, "label": label, "start": round(a), "end": round(b)})
    return out


class SectionsForm(BaseModel):
    abc: str


# ---------- 歌詞が光る動画（mp4）。「動画でダウンロード」を押したときだけ作る ----------
VIDEOS = os.path.join(APP, "_videos")   # 作った動画（同じ曲・同じ歌詞の時間なら、作り直さずに使い回す）
video_jobs = {}   # {番号: {"progress": 0〜1, "done": bool, "error": str}}


class VideoForm(BaseModel):
    audio_b64: str
    lyric_timing: list
    title: str = ""


@api.post("/video")
def video_start(body: VideoForm):
    import base64, hashlib
    import video as video_lib
    audio = base64.b64decode(body.audio_b64)
    vid = hashlib.sha1(audio + json.dumps([body.lyric_timing, body.title, 8], ensure_ascii=False).encode()).hexdigest()[:20]
    os.makedirs(VIDEOS, exist_ok=True)
    out = os.path.join(VIDEOS, vid + ".mp4")
    if os.path.exists(out):
        return {"id": vid, "done": True}
    if vid in video_jobs and not video_jobs[vid].get("error"):
        return {"id": vid, "done": False}
    video_jobs[vid] = {"progress": 0.0, "done": False}

    def work():
        tmp = tempfile.mkdtemp(prefix="music-generator-video-")
        try:
            a = os.path.join(tmp, "audio")
            open(a, "wb").write(audio)
            part = os.path.join(tmp, "out.mp4")
            with heavy.turn():
                video_lib.render(a, body.lyric_timing, body.title, part, lambda p: video_jobs[vid].update(progress=p))
            os.replace(part, out)
            video_jobs[vid]["done"] = True
            print(time.strftime("%H:%M:%S"), "動画: できた", body.title, flush=True)
        except Exception as e:
            video_jobs[vid]["error"] = str(e)[:300]
            print(time.strftime("%H:%M:%S"), "動画: 失敗", e, flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    threading.Thread(target=work, daemon=True).start()
    return {"id": vid, "done": False}


@api.get("/video/{vid}/status")
def video_status(vid: str):
    if os.path.exists(os.path.join(VIDEOS, vid + ".mp4")):
        return {"done": True, "progress": 1.0}
    j = video_jobs.get(vid)
    if not j:
        return error(404, "この動画は作られていません")
    return {"done": j.get("done", False), "progress": round(j.get("progress", 0), 3), "error": j.get("error")}


@api.get("/video/{vid}.mp4")
def video_file(vid: str):
    if not re.fullmatch(r"[0-9a-f]{20}", vid):
        return error(400, "番号が正しくありません")
    p = os.path.join(VIDEOS, vid + ".mp4")
    if not os.path.exists(p):
        return error(404, "動画がありません")
    return FileResponse(p, media_type="video/mp4")


class SummarizeForm(BaseModel):
    history: list


SUMMARY_SYSTEM = """あなたは曲生成アプリの中で、ユーザーが曲の修正について出してきた指示を要約する係です。
渡された会話（ユーザーと修正の係の AI のやり取り）から、ユーザーがこの曲に指示してきた内容のうち、会話の最後の時点で有効なものだけを要約する。
- 「・区切りや曲全体: 指示の中身」の形の箇条書きで、短く。日本語の敬語は不要（指示の中身だけ）
- 取り消された指示や言い直す前の指示は入れない。ユーザーの感情的な言葉は入れず、何をどうしてほしいかだけを書く
- 会話にない指示を足さない"""
SUMMARY_SCHEMA = {"type": "object", "properties": {"instructions_ja": {"type": "string"}}, "required": ["instructions_ja"], "additionalProperties": False}


@api.post("/summarize")
def summarize(body: SummarizeForm):
    """過去の修正の「修正の指示」を、その時点までの会話の要約に直す（画面から、要約になっていない過去の修正だけ頼む）"""
    talk = "\n".join(("ユーザー: " if h.get("role") == "user" else "修正の係: ") + str(h.get("text", "")) for h in body.history)
    print(time.strftime("%H:%M:%S"), f"修正の指示の要約を頼まれました（会話 {len(body.history)} 件）", flush=True)
    if not talk.strip():
        return error(400, "会話がありません")
    try:
        out, writer = claude_bridge.ask_json(SUMMARY_SYSTEM, "会話:\n" + talk, SUMMARY_SCHEMA, timeout=300)
    except claude_bridge.ClaudeError as e:
        return error(503, str(e))
    print(time.strftime("%H:%M:%S"), "修正の指示の要約:", out.get("instructions_ja", "").strip().replace("\n", " ／ ")[:200], flush=True)
    return {"instructions_ja": out.get("instructions_ja", "").strip(), "writer": writer}


@api.post("/sections")
def sections_list(body: SectionsForm):
    try:
        return {"sections": section_labels(body.abc)}
    except Exception as e:
        return error(400, "この曲の楽譜から区切りを読み取れませんでした: " + str(e)[:200])


class ManualForm(BaseModel):
    meta: dict
    sections: list = []      # 選んだ区切りの番号
    custom_where: str = ""   # 「どこの」のその他（自由入力）
    what: list = []          # 今は ["vocal"] だけ
    direction: str = ""      # "up" / "down" / ""
    change: bool = False     # 「メロディーを変える」


MANUAL_SYSTEM = """あなたは曲の修正画面で、ユーザーが自由入力した「どこの」（曲のどの区切りか）を、区切りの番号に直す係です。
話し方: 日本語の敬語。手短に。
- 渡された区切りの一覧（番号: 名前）の中から、ユーザーの文に当てはまる番号を全部選ぶ
- 「1番の」「2番の」「最後の」などの指定があれば、それだけにする
- 当てはまる区切りが分からない、一覧にない区切りを言っている、などで決められないときは ok を false にし、
  reply_ja で、どの言葉が分からなかったか・どう書けばよいかを具体的に伝える
- 返事では、ユーザーの入力と区切りのこと以外には触れない"""
MANUAL_SCHEMA = {"type": "object", "properties": {
    "ok": {"type": "boolean"}, "sections": {"type": "array", "items": {"type": "integer"}}, "reply_ja": {"type": "string"}},
    "required": ["ok", "sections", "reply_ja"], "additionalProperties": False}


@api.post("/manual")
def manual(body: ManualForm):
    """マニュアルの修正（どこの・何を・どうする）を、修正の操作に直す。自由入力の「どこの」だけ Claude に読ませる"""
    f = body.model_dump()
    meta = f["meta"]
    if not meta.get("abc"):
        return error(400, "この曲には修正に必要な情報（楽譜）がありません")
    labels = section_labels(meta["abc"])
    valid = {x["index"]: x["label"] for x in labels}
    chosen = [int(i) for i in f["sections"] if int(i) in valid]
    problems = []
    if f["custom_where"].strip():
        lst = "\n".join(f"  {x['index']}: {x['label']}" for x in labels)
        try:
            out, _ = claude_bridge.ask_json(MANUAL_SYSTEM, f"区切りの一覧:\n{lst}\n\nユーザーの入力: {f['custom_where'].strip()}",
                                            MANUAL_SCHEMA, timeout=300)
        except claude_bridge.ClaudeError as e:
            return error(503, str(e))
        got = [int(i) for i in out.get("sections", []) if int(i) in valid]
        if not out.get("ok") or not got:
            problems.append("「どこの」のその他: " + (out.get("reply_ja") or "どの区切りか分かりませんでした。"))
        chosen += [i for i in got if i not in chosen]
    if not chosen and not problems:
        problems.append("「どこの」を 1 つ以上選んでください。")
    if "vocal" not in f["what"]:
        problems.append("「何を」を選んでください（今はボーカルだけです）。")
    if f["direction"] not in ("up", "down", "") or not (f["direction"] or f["change"]):
        problems.append("「どうする」を 1 つ以上選んでください。")
    if problems:
        return {"ok": False, "problems": problems}
    chosen.sort()
    how = {"up": "今より高めの位置で", "down": "今より低めの位置で"}.get(f["direction"], "")
    summary = ("・".join(valid[i] for i in chosen) + " のボーカルのメロディーを、YuE2 に" + (how or "新しく") + "書き直させます。"
               + ("" if how else "高さは参考曲に合わせます。" if (meta.get("range_target") or {}).get("targets") else "高さは今と同じくらいにします。")
               + "ほかの部分はそのまま残し、変えた部分だけを元の曲に差し替えます。")
    return {"ok": True, "ops": [{"type": "rewrite", "sections": chosen, "direction": f["direction"] or None}], "summary": summary,
            "request": "マニュアル: " + "・".join(valid[i] for i in chosen) + " / ボーカル / "
                       + "・".join(x for x in ({"up": "高くする", "down": "低くする"}.get(f["direction"]), "メロディーを変える" if f["change"] else None) if x)}


@api.get("/case_reason")
def case_reason(run: str, case: int):
    """前の版で「途中で止まりました」とだけ残っている案の理由を、残してある記録から出す"""
    p = os.path.join(LOGS, os.path.basename(run) + ".txt")
    if not os.path.exists(p):
        return {"reason": ""}
    parts = re.split(r"^===== (\d+)案目 =====$", open(p, errors="replace").read(), flags=re.M)
    got = dict(zip(parts[1::2], parts[2::2]))
    return {"reason": crash_reason(got[str(case)]) if str(case) in got else ""}


@api.post("/edit")
def edit(body: EditForm):
    import base64
    form = body.model_dump()
    if not form["request"].strip():
        return error(400, "修正の内容が空です")
    meta = form["meta"]
    if not meta.get("abc") or not meta.get("style") or not meta.get("lyrics"):
        return error(400, "この曲には修正に必要な情報（楽譜など）がありません")
    if meta.get("bgm"):
        bad = claude_bridge.bgm_problems(meta, [o for o in form["ops"] if isinstance(o, dict)])
        if bad:
            return error(400, "この内容では作り直せません: " + "／".join(bad))
    with lock:
        if state.get("running"):
            return error(409, "前の生成・修正がまだ終わっていません")
    name = time.strftime("%Y%m%d-%H%M%S") + "_修正"
    folder = os.path.join(SONGS, name)
    os.makedirs(folder)
    open(os.path.join(folder, "original.mp3"), "wb").write(base64.b64decode(form["audio_b64"]))
    if meta.get("lyric_timing"):   # 差し替える範囲の端を、元の曲の歌の切れ目に合わせるのに使う
        json.dump(meta["lyric_timing"], open(os.path.join(folder, "orig_timing.json"), "w"), ensure_ascii=False)
    if not form.get("reference"):
        try:
            meta = fill_ref(meta, measure=True)
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(folder, ignore_errors=True)
            return error(400, f"参考曲の歌の高さを測れませんでした: {e}")
    if form.get("reference"):   # 相談の欄で選んだ参考曲の音域で、書き直しを確かめる
        try:
            rt, *_ = reference_meta(form["reference"], meta.get("bpm"), form.get("reference_part"))
            if rt:
                meta = dict(meta, range_target=same_only(rt, meta))
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(folder, ignore_errors=True)
            return error(400, f"参考曲を分析できませんでした: {e}")
    keep = {k: meta.get(k) for k in ("abc", "style", "lyrics", "seed", "key", "scale", "bpm", "description", "cfg_scale", "range_target", "section_keys", "speed_plan")}
    if form["cfg_scale"] is not None:
        keep["cfg_scale"] = max(0.0, min(20.0, round(float(form["cfg_scale"]), 1)))   # 設定の「YuE2 への指示の強さ」を、修正にも使う
    ops = [o for o in form["ops"] if not (isinstance(o, dict) and o.get("type") == "title")]   # タイトルは曲の作り直しに関係ない
    if not meta.get("bgm"):   # 前の版の提案には、早口・ゆったりの指定（pace）が入っていないので、指示の文から足す
        ops = claude_bridge.add_pace(ops, form["request"])
    if meta.get("section_keys") and any(isinstance(o, dict) and (o.get("type") == "rewrite" or (o.get("type") == "new_melody" and o.get("sections"))) for o in ops):
        shutil.rmtree(folder, ignore_errors=True)
        return error(400, NO_REWRITE)
    no = claude_bridge.speed_impossible(meta, ops)   # 歌詞の量のせいで、何回作り直しても頼まれた速さにならないときは、料金がかかる前に止める
    if no:
        shutil.rmtree(folder, ignore_errors=True)
        return error(400, "このまま作り直しても必ず失敗するので、始めませんでした（料金はかかっていません）。" + "。".join(no) + "。相談の欄で「早口に足りるように歌詞を増やして」のように送ってください" if "早口" in "".join(no)
                     else "このまま作り直しても必ず失敗するので、始めませんでした（料金はかかっていません）。" + "。".join(no) + "。相談の欄で「歌詞を減らして」のように送ってください")
    job = {"mode": "edit", "request": form["request"].strip(), "song": keep, "max_tries": TRIES_PER_SONG if any(isinstance(o, dict) and o.get("type") == "new_melody" and not o.get("sections") for o in ops) else EDIT_TRIES, "n_songs": max(1, min(10, form["n_songs"])),
           "ops": ops, "summary": form["summary"], "gpu": "kaggle" if form["gpu"] == "kaggle" else "modal"}
    if meta.get("bgm"):   # 歌のない曲。worker/yue2_job.py の edit_bgm が直す
        job.update(bgm=True, max_tries=TRIES_PER_SONG)
        keep.update({k: meta.get(k) for k in ("synth",) + (("tokens",) if any(o.get("type") == "from" for o in ops) else ())})
    try:
        job["modal_cost_estimate"] = modal_cost.estimate("bgm", n_songs=job["n_songs"]) if meta.get("bgm") else modal_cost.estimate("edit", ops, keep.get("abc"), n_songs=job["n_songs"])   # Modal の料金の見積もり
    except Exception:  # noqa: BLE001
        pass
    settings = {"form": {"prompt": meta.get("description", ""), "edit_request": form["request"].strip(),
                         "edit_of": form["song_title"], "edit_root": form["edit_root"], "edit_parent": form["edit_parent"],
                         "new_title": form["new_title"].strip(), "edit_request_summarized": bool(form["summarized"])},
                "parsed": {"key_text": key_label(meta.get("key"), meta.get("scale"), meta.get("section_keys")), "bpm": meta.get("bpm")}, "job": {"mode": "edit"}}
    if meta.get("bgm"):
        settings["job"]["bgm"] = True
        by = {o["type"]: o for o in ops}
        settings["parsed"] = {"key_text": key_label(by.get("key", {}).get("key") or meta.get("key"), by.get("key", {}).get("scale") or meta.get("scale")), "bpm": by.get("tempo", {}).get("bpm") or meta.get("bpm")}
    json.dump(settings, open(os.path.join(folder, "settings.json"), "w"), ensure_ascii=False, indent=1)
    with lock:
        state.clear()
        state.update(running=True, folder=name, job=job, started_at=time.time(), phase="準備中", kind="edit")
        save_state()
    threading.Thread(target=run_job, args=(job, folder), daemon=True).start()
    return {"ok": True, "folder": name}


def port_in_use():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def main():
    url = f"http://127.0.0.1:{PORT}/"
    if port_in_use():
        # すでにアプリが動いているときは、2つ目は起動せずに、動いている方をブラウザで開く
        print(f"曲生成アプリはすでに動いています。ブラウザで開きます: {url}")
        webbrowser.open(url)
        return
    store.when_ready(resume)
    print(f"曲生成アプリを開きました: {url}")
    print("このウィンドウを閉じるとアプリも止まります（Modal で作曲中の分は、次に開いたときに取り込みます）")
    if not os.environ.get("MG_NO_BROWSER"):   # アプリを直したあとの起動し直しでは、ブラウザを開かない
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(api, host=online.HOST, port=PORT, log_level="warning")


def resume():
    """前に動いていたときの状態を読み、作っている途中の曲があれば続きから受け取る"""
    if os.path.exists(STATE_FILE):
        try:
            state.update(json.load(open(STATE_FILE)))
        except Exception:  # noqa: BLE001
            pass
        # アプリを閉じている間に Modal で動いていた分を、続きから待って取り込む
        if state.get("running") and state.get("pid"):
            threading.Thread(target=run_job, args=(state["job"], os.path.join(SONGS, state["folder"]), True),
                             daemon=True).start()
        elif state.get("running"):
            state.update(running=False, phase="失敗", detail="送信前にアプリが閉じられました")


if __name__ == "__main__":
    main()
