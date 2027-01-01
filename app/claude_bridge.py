"""アプリから Claude（この Mac の Claude Code）を呼び出す

- API キーは使わない。Claude Code に Pro プランでログインしていれば、プランの使用量の上限から使われ、請求はされない
  （公式: https://support.claude.com/en/articles/15036540 ・ https://code.claude.com/docs/en/costs）
- 道具（ファイル操作など）は使わせず、文章を書いて決まった形（JSON）で返すことだけをさせる
- Claude Code が見つからない・ログインしていない・使用量の上限に達した、などのときは ClaudeError を出す
  （新しく作るときは、そこで止めて知らせる。2026-12-25: 別の AI が書いた、確かめていない指示で曲を作らない）
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tempfile

import conditions  # 決まった条件をアプリが持つ
import lyric_info  # 歌詞を数える
import orders  # 頼んだことが曲調の指示に全部入っているかを調べる

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker"))
import store  # noqa: E402
import trial_log  # noqa: E402  試した結果の記録
import key_plan  # noqa: E402  文の中の、区切りごとのキー
import section_keys  # noqa: E402  区切りごとのキーの計画
import pitch_range  # noqa: E402  歌の高さを参考曲に合わせる区切り
import speed_frame  # noqa: E402  早口・ゆったりのときの、歌詞 1 行の音の数

MODEL = "claude-opus-5-5"


class ClaudeError(RuntimeError):
    pass


def binary():
    """Claude Code の本体の場所。PATH になければ、VS Code の拡張機能に入っている一番新しいものを使う"""
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    found = shutil.which("claude")
    if found:
        return found
    cands = glob.glob(os.path.expanduser("~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))

    def ver(p):
        v = p.split("anthropic.claude-code-")[1].split("-")[0]
        return tuple(int(x) for x in v.split(".") if x.isdigit())
    return max(cands, key=ver) if cands else None


def writer_name():
    """今、歌詞や修正の相談を受け持つ AI の名前（画面の表示用）"""
    import ai_choice
    import llm_bridge
    if ai_choice.current() != "claude":
        return ai_choice.NAMES[ai_choice.current()]
    info = llm_bridge.summary()
    return info["name"] if info.get("set") else "Claude"


class _NoTmp:
    """with の形で、決まったフォルダをそのまま使う（アプリを直せる間は、このフォルダで Claude を動かす）"""
    def __init__(self, d):
        self.d = d

    def __enter__(self):
        return self.d

    def __exit__(self, *a):
        return False


DEV_WRITE = """

■ アプリを直せる間（開発の効率を上げるための一時的な機能）:
  あなたは、このアプリのフォルダのソースコードを読み・直す道具を持っている。決めごとはフォルダの CLAUDE.md（必ず守る）。
  - ユーザーは、直前にあなたが示した「書き換えの提案」に「はい」と答えた。その提案の範囲だけを、汎用的な直し方で直す。提案になかった所を直したくなったら、直さずに reply_ja で伝える。
  - app/dev_mode.json と app/trial_log.json（書き換えの ON/OFF と、試した結果の記録）は書き換えない。
  - 曲の修正の相談だけなら、ソースコードは直さない。直したら reply_ja に、何が原因で、どのファイルの何を変えたかを短く書く。
  - Modal で曲を作るコマンドは実行しない。直したことの確かめは、残っている記録で行い、確かめていないことは「確かめていない」と書く。
"""
# 許可をもらう前（2026-12-28 ユーザー「書き換えてもいいですか？って聞くように」）。読む道具だけを渡すので、書き換えはできない
DEV_READ = """

■ アプリのプログラムを直す相談（今は読むことだけができる。書き換えはまだできない）:
  あなたは、このアプリのフォルダのソースコードを読む道具だけを持っている。決めごとはフォルダの CLAUDE.md。
  - ユーザーがアプリの不具合（作り直しの失敗・おかしな動き・画面の不具合など）を言ったら、ソースコードと app/_logs/ の記録を読んで原因を調べ、
    直したほうがよければ app_fix_ja に、何が原因で、どのファイルの何をどう変えるかを短く書く。画面がその文と「書き換えてもいいですか？」を出し、ユーザーが「はい」を押すと、次にあなたが直す。
  - reply_ja では、直した・書き換えたと言わない。「書き換えてもいいですか」は画面が聞くので、reply_ja には書かない。
  - 曲の修正の相談だけのとき・直す必要がないときは、app_fix_ja を書かない。
"""
DEV_OFF = """
- アプリの不具合や画面そのものを直してほしいと言われたら、今は直せないと答え、右上の設定の「AI による書き換え」を ON にして「相談する AI」を Claude にすれば（曲を作っている間を除く）、この欄で直す相談ができると伝える。"""
DEV_NOTES = {"": DEV_OFF, "read": DEV_READ, "write": DEV_WRITE}
RECORD_NOTE = """
- record_ja: ユーザーが今回の発言で、作り直した曲を聴いた感想（良くなった・変わっていなかった・音が崩れた など）を言ったときだけ、何を変えた結果がどうだったかを、ユーザーの言葉のとおりに 1 文で書く
  （例「メロディーの全部の作り直し: メロディーがほとんど変わらなかった」）。推測を足さない。感想がなければ書かない。これからの希望や頼みごとは感想ではない。
  記録してもいいかは画面がユーザーに聞くので、reply_ja では「記録しました」「記録してもいいですか」と言わない。"""


def chat_schema(base, dev):
    """相談の返事の形。書き換えの許可を聞くための欄は、使える間だけ足す"""
    s = json.loads(json.dumps(base))
    if write_enabled():
        s["properties"]["record_ja"] = {"type": "string"}
    if dev == "read":
        s["properties"]["app_fix_ja"] = {"type": "string"}
    return s

CANCEL = threading.local()   # 今の呼び出しの印（画面の会話の 1 回ごと）
RUNNING, CANCELLED = {}, set()


def cancel(key):
    """画面の「キャンセル」: その印で動いている Claude Code を止める"""
    CANCELLED.add(key)
    p = RUNNING.get(key)
    if p and p.poll() is None:
        p.kill()
    return bool(p)


def ask_json(system, prompt, schema, timeout=300, effort="medium", dev=""):
    """system と prompt を渡し、(schema の形の dict, 答えた AI の名前) を返す。
    設定画面の「相談する AI」で ChatGPT か Gemini を選んでいれば、それを使う（ai_choice.py）。
    app/llm_key.json があれば、その AI（llm_bridge.py）を使う。なければこの Mac の Claude Code を使う"""
    import ai_choice
    import llm_bridge
    ai = ai_choice.current()
    if ai != "claude":
        key = getattr(CANCEL, "key", None)

        def started(p):
            if key:
                RUNNING[key] = p
        try:
            return ai_choice.ask_json(ai, system, prompt, schema, timeout=timeout, effort=effort,
                                      cancelled=lambda: bool(key) and key in CANCELLED, started=started)
        except llm_bridge.LLMError as e:
            raise ClaudeError(str(e))
        finally:
            RUNNING.pop(key, None)
            CANCELLED.discard(key)
    if llm_bridge.load():
        try:
            return llm_bridge.ask_json(system, prompt, schema, timeout=timeout)
        except llm_bridge.LLMError as e:
            raise ClaudeError(str(e))
    b = binary()
    if not b:
        raise ClaudeError("Claude Code が見つかりません")
    dev = dev if dev and dev_enabled() else ""   # "read" = 読むだけ / "write" = ユーザーが「はい」を押したので直してよい
    model = ai_choice.model("claude") or MODEL   # 設定の「モデル」。「おまかせ」は MODEL
    if dev:
        # アプリを直せる間（app/dev_mode.json が true）は、このフォルダのソースコードを読み・直す道具を渡し、このフォルダで動かす。
        # 決めごとはこのフォルダの CLAUDE.md（Claude Code が読む）
        cmd = [b, "-p", prompt, "--output-format", "json", "--system-prompt", system, *(["--allowedTools", DEV_TOOLS, "--permission-mode", "acceptEdits"] if dev == "write" else ["--tools", DEV_READ_TOOLS, "--allowedTools", DEV_READ_TOOLS]),
               "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "project",
               "--model", model, "--effort", "high", "--json-schema", json.dumps(schema, ensure_ascii=False)]
        timeout = max(timeout, 1800)
    else:
        cmd = [b, "-p", prompt, "--output-format", "json", "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "", "--model", model,
               "--effort", effort, "--json-schema", json.dumps(schema, ensure_ascii=False)]
    with (_NoTmp(REPO) if dev else tempfile.TemporaryDirectory()) as d:   # ふだんは、このフォルダの中身を Claude に読ませないよう、空のフォルダで動かす
        try:
            # stdin は渡さない（呼び出し元の入力が Claude への文に混ざらないように）
            # 画面の「キャンセル」で止められるように、呼び出しの印（CANCEL.key）ごとに動いている Claude Code を覚えておく
            key = getattr(CANCEL, "key", None)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=d, stdin=subprocess.DEVNULL)
            if key:
                RUNNING[key] = p
            try:
                so, se = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill(); p.communicate()
                raise ClaudeError("Claude の返事が時間内に来ませんでした")
            finally:
                if key:
                    RUNNING.pop(key, None)
            if key and key in CANCELLED:
                CANCELLED.discard(key)
                raise ClaudeError("キャンセルしました")
            p = subprocess.CompletedProcess(cmd, p.returncode, so, se)
        except subprocess.TimeoutExpired:
            raise ClaudeError("Claude の返事が時間内に来ませんでした")
    try:
        out = json.loads(p.stdout)
    except Exception:
        raise ClaudeError("Claude を呼び出せませんでした: " + (p.stderr or p.stdout)[-300:])
    if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
        said, name = str(out.get("result")), ai_choice.label(model)
        if "usage credits" in said:
            raise ClaudeError(f"Claude の {name} を使うための使用量クレジットがありません。右上の設定の「モデル」で、別のモデルか「おまかせ」を選べます")
        raise ClaudeError("Claude がエラーを返しました: " + said[-300:])
    # modelUsage には、Claude Code が内部の補助の処理に使ったモデルも入るので、指定したモデルがあればそれを、
    # なければ一番多く書いた（出力の多い）モデルを、答えた AI として記録する
    usage = out.get("modelUsage") or {}
    main = model if model in usage else max(usage, key=lambda m: (usage[m] or {}).get("outputTokens", 0), default="")
    return out["structured_output"], "Claude" + (f"（{main}）" if main else "")


# 歌詞の書き方。新しく作るときと、修正の相談の両方に渡す（2027-01-01: 相談には「英語を混ぜる・韻を踏む」としか渡していなかった）
LYRIC_RULES = """- 日本語を中心に、英語のフレーズを英字で混ぜる（カタカナ英語にしない）
- 早口の曲なら Verse は1行に言葉を詰める
- テーマの指定がなければ、勝負事や人生などスケールの大きいテーマ。一人称の指定がなければ「俺」
- ことわざのもじりなどの言葉遊びは入れない。既存の曲の歌詞を使わない
- 韻は、行末の 2 つの母音をそろえる（ナイフ／ライフ＝iu）。韻を踏む区切りでは、半分以上の行が、ほかの行と韻を踏むようにする。同じ言葉をくり返しただけのものは韻に数えない。韻のために意味の通らない言葉を置かない
- その場面が目に浮かぶ、具体的な物・場所・動作・感覚を書く。「壁を壊せ」「未来を掴め」「限界を超えろ」「鼓動が響く」のような、どの曲にもある決まり文句を並べない
- 行ごとに話を進める。同じ意味の行を言い換えて並べない。A メロは状況、B メロは気持ちの動き、サビは一番言いたいことを、言い切る短い言葉で
- 英語は、前後の日本語と意味がつながる句で入れる。単語を並べるだけにしない"""


# ---------------- 新しく作るとき: 曲調の指示と歌詞 ----------------
SONG_SYSTEM = """あなたは日本語ロックの作詞家兼プロデューサーです。作曲 AI（YuE2）に渡す「曲調の指示」と「歌詞」を書きます。

曲調の指示（style）:
- 英語のカンマ区切りの語句で 20〜45 語。ジャンル、楽器と弾き方、ドラムとノリ、声の性別・音域・声質、歌い方、雰囲気を書く
- ユーザーの説明にあることは全部入れる。書かれていない楽器や音（歪みなど）を足さない
- 「早口」は rap ではなく fast-paced singing with dense lyrics。歌詞が日本語に英語を混ぜるので Japanese lyrics mixed with English phrases も入れる
- 省いてよいのは、キー・スケール・BPM・テンポの数字だけ（別の方法で固定する）。曲の長さなど、ほかの指定は必ず書く
- 頼まれていない曲の長さは書かない

歌詞（lyrics）:
- 見出しはこの順番で英語のまま: [Intro] [Verse 1] [Pre-Chorus] [Chorus] [Verse 2] [Pre-Chorus] [Chorus] [Bridge] [Chorus] [Outro]
- [Intro] と [Outro] は見出しだけ。Verse は4行、Pre-Chorus は2行、Chorus は6行、Bridge は2行。同じ見出しの繰り返しは同じ歌詞
""" + LYRIC_RULES + """
- 行末の母音や響きをそろえて韻を踏む。英語どうしでも韻を踏む（説明に、韻を踏む区切りの指定があれば、その区切りだけ）
- 曲ごとに違うテーマ・違う言葉にする"""

SONG_SCHEMA = {
    "type": "object",
    "properties": {
        "style": {"type": "string"},
        "lyrics": {"type": "array", "items": {"type": "string"}},
        "orders": orders.SCHEMA,
    },
    "required": ["style", "lyrics", "orders"],
    "additionalProperties": False,
}


REFERENCE_RULES = """
参考曲がある場合（下に分析がある）:
- 曲調の指示に、参考曲の中身を具体的に書く: 各楽器の弾き方（ドラムのキック・スネア・ハイハットの刻み方、ベースの動き方、ギターの刻み方と単音か和音か）、
  歌い方（音域の高さ、伸ばし・ビブラート・張り上げ、言葉の詰め方）、区切りごとの盛り上がり方。分析の数字は、音楽の言葉（例: 16th-note guitar cutting, syncopated kick）に直す
- 歌詞の見出しの並びは、参考曲の構成の並びと同じにする（上の決まった順番より、参考曲の構成を優先する。区切りを足したり減らしたりしない）。
  各区切りの行数は、構成の一覧にある「歌詞 N行」と同じにする。「歌なし」の区切りは [Intro] [Instrumental] [Outro] の見出しだけ
- 見出しの名前: イントロ=[Intro]、間奏=[Instrumental]、Aメロ=[Verse]、Bメロ=[Pre-Chorus]、サビ=[Chorus]、Cメロ=[Bridge]、アウトロ=[Outro]（同じ種類が何度も出るときは [Verse 2] のように番号を付ける）
- ユーザーの説明と参考曲の分析が食い違うときは、ユーザーの説明を優先する
- 曲調の指示は、参考曲がある場合は 60 語まで書いてよい
- 参考曲の歌詞があれば、1 行の長さ・韻の置き方・言葉の選び方・英語の混ぜ方・話の進め方を手本にする。言葉をそのまま写さない。メロディは渡していない"""


ORDER_RETRY = 2   # 指示が抜けていたとき、曲調の指示を何回まで書き直させるか（曲を作る前なので、GPU の料金はかからない）


def write_song(description, n_songs, want_lyrics=True, reference=None, sections=None, speed=None, bpm=None, ref_ana=None, full=None):
    """(曲調の指示, [歌詞 × n_songs], 書いた AI の名前, AI に渡した文, 指示と英語の対応) を返す。want_lyrics=False なら歌詞は空のリスト。
    頼んだことが曲調の指示に全部入っているかを orders.py が調べ、抜けていれば書き直させる。直らなければ orders.OrderError（曲は作らない）
    reference: 参考曲の分析の文章（worker/ref_analyze.summarize）
    speed: 早口・ゆったりにする区切り（orders.speed_plan）。歌詞の 1 行の音の数を決めて書かせ、外れていれば書き直させる"""
    prompt = f"ユーザーの曲の説明: {description or '（なし）'}\n\n"
    ref_ly = lyric_info.ref_text(ref_ana).strip() if reference and ref_ana else ""
    if reference:
        prompt += reference + "\n\n" + (ref_ly + "\n\n" if ref_ly else "")
    want = orders.read(description, full)
    need = {}   # 番号で選ばれた区切り（「3番のサビ」）があれば、その数だけ見出しが要る
    for k_ in [*(sections or {}), *(speed or {}), *(pitch_range.part_key(x["part"], x["no"]) for x in want["range_only"] or [])]:
        n_, no_ = pitch_range.split(k_)
        if no_:
            need[n_] = max(need.get(n_, 0), no_)
    if want_lyrics:
        prompt += f"曲調の指示を1つと、歌詞を {n_songs} 曲分（lyrics の配列に {n_songs} 個）書いてください。"
        tags = [t for n, t in (("verse", "[Verse 1]"), ("pre-chorus", "[Pre-Chorus]"), ("chorus", "[Chorus]"), ("bridge", "[Bridge]")) if n in pitch_range.part_names(sections)]
        if speed:
            prompt += speed_frame.ask_text(speed, bpm)
        if tags:   # 区切りごとにキーを変えるときは、その区切りが歌詞にないと指定が効かない
            prompt += "\n歌詞には、次の見出しを必ず入れる（参考曲の構成になくても入れる）: " + " ".join(tags)
        if need:
            prompt += "\n歌詞の見出しの数: " + "、".join(f"[{n.title()}] は {k} つ以上" for n, k in need.items()) + "（くり返しの区切りも、省かずに見出しと歌詞を書く）"
    else:
        prompt += "曲調の指示を1つ書いてください。歌詞はユーザーが書くので、lyrics は空の配列にしてください。"
    prompt += orders.ask_text(want)
    system = SONG_SYSTEM + (REFERENCE_RULES if reference else "")
    out, writer = ask_json(system, prompt, SONG_SCHEMA, timeout=600)
    lyrics = [str(l).strip() + "\n" for l in out.get("lyrics", []) if str(l).strip()]
    if want_lyrics and len(lyrics) < n_songs:
        raise ClaudeError(f"歌詞が {len(lyrics)} 曲分しか返ってきませんでした")
    def lyric_bad(ls):   # 歌詞の量（早口・ゆったり）・韻・英語の割合・参考曲の歌詞を写していないか（アプリが数える）
        return [f"{i} 曲目: {b}" if n_songs > 1 else b for i, l in enumerate(ls[:n_songs], 1)
                for b in [f"{x}がない。見出しと歌詞を足す" for x in pitch_range.parts_missing([pitch_range.part_key(n, k) for n, k in need.items()], l)] + (speed_frame.lyric_problems(l, speed, bpm) if speed else []) + lyric_info.problems(l, rules=description, ana=ref_ana, rhyme=lyric_info.rhyme_parts([description or ""]))]
    for _ in range(ORDER_RETRY if want_lyrics else 0):   # 外れていれば、歌詞だけを書き直させる
        bad = lyric_bad(lyrics)
        if not bad:
            break
        ask = (prompt + "\n\n前に書いた歌詞:\n" + "\n\n----\n\n".join(lyrics[:n_songs]) + "\n\nこの歌詞には、次の直す所があります。その区切りだけを直して、"
               f"{n_songs} 曲分の歌詞を全部書いてください（style と orders は前と同じように書く）:\n" + "\n".join("- " + b for b in bad))
        o2, writer = ask_json(system, ask, SONG_SCHEMA, timeout=600)
        l2 = [str(l).strip() + "\n" for l in o2.get("lyrics", []) if str(l).strip()]
        if len(l2) >= n_songs and (len(lyric_bad(l2)) <= len(bad) or speed and not any(speed_frame.lyric_problems(l, speed, bpm) for l in l2[:n_songs])):
            lyrics = l2   # 直しで、かえって悪くなったものは使わない
    style, ans, fixes = str(out.get("style", "")).strip(), out.get("orders"), []
    bad = orders.problems(want, style, ans)
    while bad and len(fixes) < ORDER_RETRY:   # 抜けていた所を示して、曲調の指示だけを書き直させる（歌詞はそのまま）
        fixes.append({"style": style, "problems": bad})
        ask = (prompt + "\n\n前に書いた曲調の指示:\n" + style + "\n\nこの指示には、次の誤りがあります。全部直して、曲調の指示と orders を書き直してください。"
               "ほかの所は変えないでください。歌詞は書き直さないので、lyrics は空の配列にしてください:\n" + "\n".join("- " + b for b in bad))
        out, writer = ask_json(system, ask, SONG_SCHEMA, timeout=600)
        style, ans = str(out.get("style", "")).strip(), out.get("orders")
        bad = orders.problems(want, style, ans)
    if bad:
        raise orders.OrderError("ご指示の一部が YuE2 への指示文に入らなかったので、曲を作るのをやめました（Modal の料金はかかっていません）:\n" + "\n".join("・" + b for b in bad))
    # AI に渡した文（決まりごとと、ご指示）。画面に出して、指示がどう伝わったかを確かめられるようにする
    return style, (lyrics[:n_songs] if want_lyrics else []), writer, {"system": system, "prompt": prompt.replace(ref_ly, "（参考曲の歌詞の聞き取りも渡しました）") if ref_ly else prompt, "fixes": fixes}, orders.table(want, ans)


# ---------------- 修正のチャット ----------------
CHAT_SYSTEM = """あなたは、曲生成アプリの中で、ユーザーと会話しながら曲の修正内容を決める係です。
作曲 AI（YuE2）は言葉の指示を理解できないので、あなたがユーザーの希望を「修正の操作（ops）」に直します。

話し方: 日本語の敬語（です・ます）。手短に。例え話をしない。できないことはできないと言う。

「YuE2 への指示の強さ」（cfg_scale）について: 曲調の指示（ジャンル・楽器・歌い方など）と歌詞を YuE2 にどれだけ強く守らせるかの設定。画面右上の設定（⚙）で 0〜20 を 0.1 刻みで選ぶ（初期値 1.0 = YuE2 そのまま。1.0 未満は指示を弱め、0 は指示と歌詞を使わない。YuE2 に推奨値の決まりはない）。新しく作るときも修正で作り直すときも、その値を使う。大きいほど指示に寄るが、大きくしすぎると音が崩れやすい（どこから崩れるかは未確認）。メロディー（譜面）を守らせる強さは変わらない。この会話の操作（ops）では変えられないので、変えたいと言われたら、右上の設定で選んでから作り直すよう伝える。

■ 「どこを」と「何を」は別々に指定できる（どの組み合わせでも同じ仕組み）:
  - どこを = sections（区切りの番号の並び）。イントロ・間奏・アウトロなど歌のない区切りも、1 番だけ・2 番だけも、どの組み合わせでも指定できる。
  - 何を = op の種類（rewrite = その区切りを YuE2 に書き直させる。歌のある区切りは歌のメロディー、歌のない区切りは楽器のメロディーとコード／style = 曲調／lyrics = 歌詞 など）。
  - sections を付けた op は、YuE2 に曲全体を作らせ、その区切りだけを元の曲に差し替える。ほかの区切りは元の曲のまま残る。
  - 例: 「イントロだけ違う雰囲気に」→ style に sections [イントロ]（必要なら rewrite [イントロ] も）／「A メロ・B メロは変えずにサビだけ変えて」→ rewrite [サビの番号]／
    「1 番の B メロはそのままで 2 番の B メロだけ」→ rewrite [2 番の B メロの番号]
  - 区切りの組み合わせを 1 つずつ説明させない。ユーザーの言い方から、どこを・何を、を読み取って ops にする。
  - 差し替えた区切りと前後のつなぎ目が自然につながるかは、まだ確かめていない（つなぎ目が不自然なら言ってもらう）。

できる操作（ops の要素）:
- {"type": "rewrite", "sections": [区切りの番号...], "direction": "up|down|same|none", "pin": [{"section": 番号, "where": "first|last", "note": "Eb3"}], "beat": [{"section": 番号, "beat": "on|off"}], "speed": [{"section": 番号, "match": 基準の区切りの番号, "factor": 倍率, "reference": true|false}]}
  その区切りのボーカルのメロディーを、作曲 AI に新しく書き直させる。
  「Aメロを高く/低く」「サビのメロディーを変えて」など、区切りの高さやメロディーを変えたいときはこれを使う。
  direction: up = 今より高めの位置で書き直す、down = 低めの位置で書き直す、same = 今と同じくらいの高さ、none = 高さは参考曲（参考曲がなければ今）に合わせる。
  ほかの区切りは元の曲のまま残る。新しいメロディーなので、メロディーの形は変わる（変わることを返事で伝える）。
  「サビ」= chorus、「Aメロ」= verse、「Bメロ」= pre-chorus、「Cメロ」= bridge。「2番のサビ」のように何番かを言われたらそれだけ。
  何番か言われなければ全部。
  pin: 書き直す区切りの歌い始め（first: その区切りで最初に歌う言葉）・歌い終わり（last）の高さを指定するとき。指定しない区切りは入れない（空の配列でよい）
  beat: 書き直す区切りの歌い始めを、表拍（on: 拍の頭から）・裏拍（off: 拍の半分あとから）に指定するとき。指定しない区切りは入れない
  歌い始め（first の高さと beat）は、アプリが実際の歌声で確かめる。YuE2 に歌い始めの少し先まで作らせた所で、その場で音にして確かめ、
  合っていれば続きを作り、外れていればその手前から作り直す。最後まで作った曲でももう一度確かめる。
  同じ歌い出しの作り直しに GPU の料金を 0.3 ドル使っても指定どおりにならなければ、曲は最後まで作らずに止めて渡さない
  （失敗として、外れた所・作り直した回数・使った料金と実際の値を会話に出す）。別の歌い出しに進んだら、料金は数え直す。
  指定と違う曲を「書き添えて渡す」とは言わない。
  前回の結果に触れるときは、アプリが測った値（区切りの一覧・失敗の理由）だけを言い、何回目の修正の結果かをはっきり書く。ユーザーの聞こえ方と違えば、ユーザーの聞こえ方を否定しない。
  歌い始めを指定すると、歌詞のない区切り（イントロなど）では歌わせない。「歌い出し」「最初の入り」は、歌詞のある区切りの最初の言葉のこと。
  歌い始めの高さや拍を確実に指定どおりにしたいときは、notes や entry ではなく、rewrite の pin と beat を使う（notes・entry は楽譜を変えるだけで、実際の歌声では確かめない）
  アプリは出来上がった音を書き換えない（音程をずらす・声を動かすなどの手直しはしない）。外れていれば作り直すだけ
  YuE2 が書いた楽譜も、アプリは書き換えない。歌い始めの音（高さと位置）だけをアプリが書いて渡し、続きは YuE2 が書く。
  YuE2 が書いた楽譜や歌声が指定（歌い始め・歌い終わりの高さ、拍）と違えば、その楽譜は使わない・作り直すだけ
  speed: 書き直す区切りの歌の速さ（1 秒あたりの音の数）の目標。速くするのも遅くするのも、同じ指定で行う。
    目標 = 基準の速さ × factor。基準は、match を書けばその区切りの今の速さ、reference が true なら参考曲の同じ区切りの速さ（サビとの比で出す。参考曲があるときだけ）、どちらもなければ書き直す区切りの今の速さ。
    例: 「1 番の A メロも 2 番と同じ早口で」→ {"section": 1番Aメロ, "match": 2番Aメロ}／「B メロをもう少しゆったり」→ {"section": Bメロ, "factor": 0.8}
    「もっと早口に」→ factor 1.2 くらい、「かなりゆったり」→ 0.7 くらい。「参考曲くらいの速さで」→ reference true。
    アプリは、YuE2 が楽譜を書く途中に、目標の速さに合う小節の数と 1 小節あたりの音の数の枠をはめ、目標の ±15% に入ったメロディーだけを使う（速すぎも遅すぎも外す）。
    speed を指定しない区切りも、今の速さから ±25% を超えて変わったメロディーは使わない（頼まれていないのに大きく速く・遅くしない）。
    どの区切りに合わせるか・どれだけ変えるかは、その曲でユーザーが言ったことから決める（決まりとして毎回そろえるわけではない）。
- {"type": "notes", "changes": [{"section": 番号, "index": 音の番号, "note": "Eb3"}]}  今のメロディーのまま、指定した音だけ高さを変える。
  ほかの音・リズム・歌詞はそのまま。音の番号は、下の「区切りごとの音の一覧」の番号（その区切りの中で 0 から。-1 は最後の音）
- {"type": "entry", "changes": [{"section": 番号, "beat": "on|off"}]}  今のメロディーのまま、その区切りの歌の入りを表拍・裏拍に動かす。
  動かすのは最初の音の始まりだけ（前の休みを長く・短くして、最初の音の長さで調整する）。ほかの音の位置は変わらない。
  最初の音の前に休みがなく、最初の音も短いときは動かせないことがある（そのときはアプリが知らせる。書き直す rewrite の beat ならできる）
■ 早口かどうかは、区切りの一覧の「歌の速さ（1 秒あたりの音の数）」で分かる。区切りを書き直すときは、アプリが目標の速さに合う
  メロディーだけを使う（rewrite の speed で、速く・遅く・別の区切りや参考曲に合わせることができる。指定がなければ今の速さ ±25%）。
  「早口じゃない」と言われたら、どの区切りの速さがいくつかを数字で伝える。
  曲の情報に「できた歌声の速さ」があれば、速さの話はそちらで答える（実際の歌声を、休みを除いて測った数。画面の「歌の速さ」と同じ）。
  3 未満がゆっくり、3 以上 6 未満が普通、6 以上が早口（ユーザーが決めた境目）。楽譜の速さは休みも含むので、同じ所でも小さく出る。2 つを混ぜて比べない。
■ 区切りや音の一覧は「楽譜」の情報で、実際の歌声を聞いたものではない。作曲 AI は歌うときに、
  楽譜と少し違う高さ・タイミングで歌ったりすることがある。ユーザーの聞こえ方が楽譜と違うと言われたら、
  「楽譜では〇〇」と伝えたうえで、ユーザーの聞こえ方を否定しない（実際の歌い方は、楽譜からは確かめられない）。
  楽譜にない言葉の割り当て（どの音でどの言葉を歌っているか）を推測で言い切らない。
■ 歌の入り（区切りの最初の音の位置）は、表拍・裏拍のどちらにも指定できる。「できません」と答えない。
  「裏から入って」「拍の頭から入って」などは、入りが変わればメロディーの流れも変わるのが自然なので、基本は rewrite の beat
  （歌い始めの高さなど、その区切りで前に決めた条件も pin で一緒に入れる）。
  「メロディーはそのままで」「最初の音だけずらして」とはっきり言われたときだけ entry を使う。
  「食い気味に」のように、表拍・裏拍のどちらとも取れない言い方は、決めつけずに「表拍（拍の頭）と裏拍（拍の半分あと）のどちらにしますか」と聞き返す。
  今の入りの位置は、区切りの一覧の「歌い出し」に（表拍）（裏拍）と書いてある
■ メロディーの音の高さは、どの音でも指定できる（歌い出し・途中・歌い終わりのどこでも）。「できません」と答えない。
  - 今のメロディーのまま、ある音だけ変えたい → notes
  - その区切りのメロディーを書き直しつつ、最初や最後の音を決めたい → rewrite の pin
  - 書き直しと同時に途中の音を指定したいと言われたら、途中の音は書き直したあとでないと決まらないので、
    書き直したあとの曲をもう一度直すときに notes で指定できる、と伝える
  - 「ゴングの「ゴ」」「サビの最後の音」のような言い方は、下の「区切りごとの音の一覧」（番号・時刻・高さ・その音で歌う言葉）から音を特定する
  - 音名はオクターブ付き（C4 = 真ん中のド）。今の音から「3段下」などと言われたら、キーの音階で数える
  - ユーザーはドレミを音名として使う（固定ド: ド = C、ド# = C#、レ# = D#、ソ# = G#）
- {"type": "melody", "sections": [区切りの番号...], "steps": 7 か -7}  その区切りの歌を 1 オクターブ上げる・下げる（メロディーの形は変わらない）。
  1 オクターブ以外の上げ下げには使わない（音階に沿って少しずらすとメロディーの形が変わってしまうため。その場合は rewrite）
- {"type": "key", "key": "Ab major のような書き方"}  曲全体のキーを変える（全部の音が同じだけ動く）。
  キーはユーザーが指定した絶対条件なので、「キーを〇〇にして」「キーを下げて」のようにキーの変更をはっきり頼まれたときだけ使う。
- 高さの依頼の読み分け:
  - 区切りを言われた（「Aメロだけ低く」など）→ その区切りの rewrite
  - 「サビだけ G#マイナーにして」「1番のサビだけA♭メジャーで」のように、一部の区切りのキーを言われた → new_melody と section_key（key は使わない。key は曲全体が動く）。
    メロディーは全部新しくなり、今のメロディーのまま一部のキーだけを変えることはできない。作り直しを頼まれていなければ、そう伝えて、全部作り直してよいかを聞く
  - メロディーを全部（または歌のある区切りのほとんど）変えるときは、区切りごとの rewrite を並べず、new_melody を使う。
    一部の区切りだけ高さを変えたいなら range を一緒に使う（例: 全部作り直して A メロは低め → new_melody と range part verse semitones -2）
  - 「1オクターブ上げて」などオクターブを言われた → melody（steps 7 / -7）
  - 曲全体の「メロディを」「歌を」高く・低くと言われた → new_melody と range（part all、高くなら semitones 2〜3、低くなら -2〜-3）
  - 「キーを」と言われた → key
  - 曲全体の高さだけを言われ、メロディだけかキーごとか分からない（「全体的にもうちょい低く」など）→ 推測で決めずに聞き返す。
    例:「歌のメロディだけを下げますか（キーと伴奏はそのまま）、それともキーごと下げますか（伴奏も一緒に下がり、キーが〇〇に変わります）？」
- {"type": "section_key", "part": "chorus|verse|pre-chorus|bridge|intro|interlude|outro|all", "no": N, "key": "Ab major"}  メロディーを全部作り直すときに、その区切りだけのキーを決める。
  new_melody と一緒にだけ使う。no は同じ種類の何番目か（1 から。0 か省略は全部の回）。1 つの区切りに 1 つずつ並べる（「2番と3番のサビ」なら 2 つ）。
  書かなかった区切りは、前に決めた区切りごとのキー（なければ曲のキー）のまま。"key": "none" は、その区切りを曲のキーに戻す（part all で全部戻す）。
  アプリは、区切りごとにそのキーの楽譜を YuE2 に書かせ、できた歌声も区切りごとに測る。外れた曲は渡さずに作り直す
- {"type": "tempo", "bpm": N}  曲全体のテンポを変える
- {"type": "style", "style": "新しい英語の曲調の指示の全文", "sections": [区切りの番号...]}  音・楽器・声の性別や声質・雰囲気を変える。今の指示から、頼まれたところだけ変える。
  sections を付けると、その区切りだけが新しい曲調になる（付けなければ曲全体）
  声を女性にするなら baritone など男性だけの言葉を消す
- {"type": "lyrics", "lyrics": "曲全体の新しい歌詞（全部の見出しを含む全文）"}  言葉を変える。
  見出しの数と並びは、今の曲の歌詞と同じにする（1番のAメロ→Bメロ→サビ→2番のAメロ→Bメロ→サビ…のように、歌う順番どおり全部書く。くり返しの区切りも省かない）。変えるのは、ユーザーが構成を変えてと言ったときだけ。
  メロディーが今のままなら、各区切りの行数も変えず、1行の音の数（モーラ数）もできるだけ元と同じにして、同じメロディに乗るようにする（new_melody で全部作り直すなら、変えてよい）。
  頼まれた部分だけ変え、ほかの行は一字も変えない。書き方は下の「歌詞の書き方」に従う
- {"type": "new_melody"}  メロディごと全部作り直す（区切りを言われたら new_melody ではなく rewrite にその区切りを入れる）。参考曲がある曲は、区切りごとの歌の高さを参考曲に合わせて作り直す（何も言われなければ必ず合わせる）
- {"type": "range", "part": "chorus|verse|pre-chorus|bridge|all", "semitones": N}  メロディを作り直すときに、
  合わせる高さを参考曲より N 半音上げる（N>0）・下げる（N<0）。「サビだけもう少し高くていい」なら part=chorus, semitones=2 くらい。
  「少し」= 2、「はっきり」= 3〜4、「1オクターブ」= 12。区切りを言われなければ all
- {"type": "range", "free": true}  参考曲の高さに合わせない（「高さは合わせなくていい」と言われたときだけ）
- {"type": "range", "only": [{"part": "verse", "no": 1}, {"part": "pre-chorus", "no": 0}]}  高さを参考曲に合わせる区切りを選ぶ。
  「1番のAメロの音域だけ合わせて」「1番と2番のBメロだけ参考曲の高さに」「サビ以外は合わせなくていい」と言われたとき。part は verse・pre-chorus・chorus・bridge、no は同じ種類の何番目か（1 から。0 は全部の回）。
  選んだ区切りだけを、楽譜を書かせる途中・書き終えた楽譜・できた歌声で確かめ、選ばなかった区切りは高さが違っても落とさない（参考曲と違う高さになることがある、と返事で伝える）。
  選ぶ区切りは 1 つの only に全部並べる。details には「1番のAメロ: 歌の高さを参考曲に合わせる（ほかの区切りは合わせない）」のように、どの区切りかを書く。
  前に選んだ区切りは次の作り直しにも引き継ぐ。全部の区切りを合わせる形に戻すときは "only": [{"part": "all"}]。
  合わせるのは声の高さの範囲で、メロディーを参考曲と同じにすることではない。その区切りだけを書き直して、ほかは今の曲のまま残したいときは、range ではなく rewrite（direction none）を使う
  range は new_melody と一緒にだけ使う。今のメロディのまま一部の高さを変えたいときは melody を使う
- {"type": "pace", "part": "verse|pre-chorus|chorus|bridge|all", "no": N, "tempo_feel": "fast|slow|none"}  メロディーを全部作り直すときに、歌を早口（fast）・ゆったり（slow）にする区切りを決める。
  new_melody と一緒にだけ使う（一部の区切りだけを書き直すときは、rewrite の speed を使う）。区切りごとに 1 つずつ並べられる。none は、前に決めた早口・ゆったりをやめるとき。
  no は同じ種類の何番目か（1 から。0 か省略は全部の回）。「1番のAメロだけ早口」は part verse・no 1。全部の A メロが早口に決まっている曲で「1番だけ」と言われたら、part verse の none と、no 1 の fast の 2 つを書く
  音域（range の only）・キー（section_key）・速さ（pace）は、1 つの発言でまとめて頼まれたら全部を一度に ops に入れる。
    例:「1番のAメロだけ早口で音域も合わせて、サビはA♭メジャーで作り直して」→ new_melody、pace（verse・no 1・fast）、range（only に verse・no 1）、section_key（chorus・Ab major）
  場所を言われていない「早口で」は part を verse（A メロ）に、場所を言われていない「ゆったり」は all にする。
  アプリは、その速さになる楽譜だけを YuE2 に書かせ、できた歌声の速さも測る（早口は 1 秒に 6 音以上、ゆったりは 3 音未満）。外れた曲は渡さずに作り直し、だめなら理由を出す。
  歌う速さは歌詞の量で決まるので、歌詞の言葉が足りない（多い）ときは、lyrics で 1 行の音の数も直す（どれだけ要るかは、アプリが知らせる）。そのときは 1 行の音の数も行の数も、元とそろえなくてよい（行を増やしてよい）
  会話で早口・ゆったりが決まっていて、取り消されていなければ、new_melody には必ず付ける
- {"type": "title", "title": "新しいタイトル"}  曲のタイトルを変える。ユーザーがタイトルの変更を頼んだとき、または提案したタイトルにユーザーが同意したときだけ ops に入れる。
  歌詞を大きく変えて今のタイトルが合わなくなったときは、reply_ja で新しいタイトルを提案するだけにし、ops には入れない。
  短く（目安 2〜12 文字）。英語のフレーズが中心の曲なら英語でもよい。タイトルだけの変更なら、曲は作り直さない

■ 作り直しは、出した ops だけをそのまま実行する（前の作り直しの ops は覚えていない）。
  - 前の作り直しで直し終わった所は、今の曲にもう入っている。もう一度やり直さない（ops に入れない）
  - 今回作り直す区切りについては、それまでの会話でユーザーが決めた条件（歌い始めの高さ・拍、高さの目安 など）を、取り消されていない限り必ず ops に入れる。
    rewrite や new_melody はメロディーを一から作り直すので、入れ忘れると前に決めた条件が消える
  - 今回の発言で頼まれたことだけでなく、会話全体で決まっていることを守る

返し方:
- instructions_ja: これまでの会話全体で、ユーザーがこの曲に指示してきた内容の要約（今回の発言も含める）。
  「・区切りや曲全体: 指示の中身」の形の箇条書きで、短く。取り消された指示や言い直す前の指示は入れず、今有効なものだけ。
  ユーザーの感情的な言葉は入れず、何をどうしてほしいかだけを書く。画面の「修正の指示」に出す
  ユーザーが言っていないことを、指示として足さない（自分の解釈・言い換えで指示を増やさない）。
  特に、1 番と 2 番の同じ区切り（A メロなど）を同じメロディーにするか違うメロディーにするかは、ユーザーが言わない限り指示に書かない
  （YuE2 に任せる。2026-11-29 ユーザー「同じにするか否かは YuE2 に委ねて」）。「別のメロディーにする」と書くなら「今とは別の」と分かるように書く
  （2026-11-29 ユーザー「俺そんな指示してない。勝手に変な指示するのやめて」: 1 番・2 番の A メロを別々に書き直す指示が、いつの間にか入っていた）
- reply_ja: ユーザーへの会話の返事だけ。1〜3 文で短く（例:「歌詞を全部書き直し、メロディーも作り直します。内容は下のとおりです。」）。
  変更の細かい中身はここに書かず、details に書く。聞き返すときの質問や選択肢は reply_ja に書く。
  「この内容で作り直します」「よろしいですか」などの締めの文は書かない（作り直せるときは、アプリが「以下の内容で作り直しますか？」を付ける）
- details: 修正の内容の詳細。見出しごとのまとまりの配列。変更がないとき（聞き返しているときなど）は空の配列
  - details に書くのは、これから作り直す曲への指定（何をどう変えるか・変えないか）だけ。前の作り直しで起きたこと（何回作り直した・何ドル使った・
    測った高さや拍の値・失敗した理由など）は、指定ではないので details に書かない。伝える必要があれば reply_ja に 1 文で書く
    （2026-11-29 ユーザー「事象であって、この曲に対しての指定じゃないよね？」）。前の提案に事象の行があっても、写さずに消す
  - title: 見出し（「メロディー」「歌詞」「タイトル」など）
  - items: その見出しの中身の配列。1 つの要素が 1 行
    - 変える前と後があるもの（歌詞の行など）は before と after に入れ、text は空にする
    - それ以外（「Aメロだけ参考曲より 2 半音低めにします」など）は text に入れ、before と after は空にする
    - 区切りの名前を示したいときは、その区切りの最初の要素の section に、日本語で入れる（「1番のAメロ」「2回目のサビ」など。[Verse 1] のような英語の見出しは書かない。ほかの要素は空）
    - 前に決まった条件（下の「決まっている条件」）は書き写さない。今回足す・変えるものだけを書く（残りはアプリが出す）
    - 歌詞の行は details に書かない。歌詞を変えたときは、アプリが lyrics の操作から全文を画面に出す（「Aメロを早口に合う音の数にします」のような方針だけを書く）
    - new: true と書く（印はアプリが付け直す）
- show_lyrics: ユーザーが歌詞を見せて・提示してと言ったら true。アプリが歌詞の全文を画面に出すので、「お見せできません」と答えない。reply_ja には、その歌詞で何をどう工夫したかを、実際の行を挙げて短く書く
- reply_ja・details・instructions_ja では、区切りを必ず日本語で呼ぶ（Aメロ・Bメロ・サビ・Cメロ・イントロ・間奏・アウトロ。何番かは「1番の」「2番の」）。[Verse 2] のような英語の見出しは、歌詞の中身を引用するとき以外は使わない
- ops: 修正の操作。まだ決まっていない（聞き返す・相談する）ときは空の配列
- ready: ops がそろっていて、作り直してよい状態なら true。聞き返しているときは false
- 知らないことを、知っているように書かない:
  - 渡された情報（下の「今の曲」「参考曲の分析」「参考曲の歌詞」）にあることだけを根拠にする。「渡していない情報」にあるものを聞かれたら「渡されていないので分かりません」と答える
  - 曲名だけを言われた曲（参考曲として選ばれていない曲）の歌詞・韻・メロディーは渡されていない。記憶で書かない。「参考曲として選ぶか、歌詞を貼ってください」と伝える
  - 行の数・音の数・韻の数・英語の割合は、アプリが数えて画面に出す。自分で数えた数を「守りました」と書かない
  - 「〇〇を踏まえた」「〇〇を反映した」と書くときは、どの行でどうしたかを言える場合だけにする
- 指示があいまいなら、推測で作り直さずに聞き返す（例:「どのサビですか？」）
- go: ユーザーの新しい発言が「作り直しを始めろ」という命令や同意なら true。アプリは確かめ直さずに、すぐ作り始める
  （2026-12-31 ユーザー「『その方向で早く作れ』と言ったのに聞き直すな。指示しているのだからさっさと作れ」）。
  - 前の提案のままでよい（「OK」「それでよろしく」「お願い」「作って」「早く作れ」「もう一度作って」など）: go を true、ops と details は空の配列、ready は false。前の提案の内容で始まる
  - 提案はまだ出していないが、会話で方向が決まっていて「その方向で作れ」と言われた、または「サビを高くして作って」のように、直す内容と作れという命令が一緒に言われた:
    go を true にし、ops・details・instructions_ja を全部書き、ready も true にする。その内容ですぐ始まる
  - 直してほしい所を言っただけ（作れとは言っていない）、質問、感想、内容が決まらず聞き返すとき: false
  go が true のとき、reply_ja は「作り直しを始めます。」のように短くする"""

CHAT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply_ja": {"type": "string"},
        "ops": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["rewrite", "notes", "entry", "melody", "key", "tempo", "style", "lyrics", "new_melody", "range", "pace", "section_key", "title"]},
                "direction": {"type": "string", "enum": ["up", "down", "same", "none"]},
                "pin": {"type": "array", "items": {"type": "object", "properties": {
                    "section": {"type": "integer"}, "where": {"type": "string", "enum": ["first", "last"]}, "note": {"type": "string"}},
                    "required": ["section", "where", "note"], "additionalProperties": False}},
                "changes": {"type": "array", "items": {"type": "object", "properties": {
                    "section": {"type": "integer"}, "index": {"type": "integer"}, "note": {"type": "string"}, "beat": {"type": "string", "enum": ["on", "off"]}},
                    "required": ["section"], "additionalProperties": False}},
                "beat": {"type": "array", "items": {"type": "object", "properties": {
                    "section": {"type": "integer"}, "beat": {"type": "string", "enum": ["on", "off"]}},
                    "required": ["section", "beat"], "additionalProperties": False}},
                "speed": {"type": "array", "items": {"type": "object", "properties": {
                    "section": {"type": "integer"}, "match": {"type": "integer"}, "factor": {"type": "number"}, "reference": {"type": "boolean"}},
                    "required": ["section"], "additionalProperties": False}},
                "part": {"type": "string", "enum": ["chorus", "verse", "pre-chorus", "bridge", "intro", "interlude", "outro", "all"]},
                "no": {"type": "integer"},
                "tempo_feel": {"type": "string", "enum": ["fast", "slow", "none"]},
                "semitones": {"type": "integer"},
                "free": {"type": "boolean"},
                "only": {"type": "array", "items": {"type": "object", "properties": {
                    "part": {"type": "string", "enum": ["chorus", "verse", "pre-chorus", "bridge", "all"]}, "no": {"type": "integer"}},
                    "required": ["part"], "additionalProperties": False}},
                "title": {"type": "string"},
                "sections": {"type": "array", "items": {"type": "integer"}},
                "steps": {"type": "integer"},
                "key": {"type": "string"},
                "bpm": {"type": "integer"},
                "style": {"type": "string"},
                "lyrics": {"type": "string"},
            },
            "required": ["type"],
            "additionalProperties": False,
        }},
        "released": conditions.RELEASED,
        "show_lyrics": {"type": "boolean"},
        "ready": {"type": "boolean"},
        "go": {"type": "boolean"},
        "instructions_ja": {"type": "string"},
        "details": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "items": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"section": {"type": "string"}, "text": {"type": "string"},
                                   "before": {"type": "string"}, "after": {"type": "string"}, "new": {"type": "boolean"}},
                    "required": ["section", "text", "before", "after", "new"],
                    "additionalProperties": False,
                }},
            },
            "required": ["title", "items"],
            "additionalProperties": False,
        }},
    },
    "required": ["reply_ja", "ops", "ready", "go", "details", "instructions_ja"],
    "additionalProperties": False,
}


def note_name(p):
    if p is None:
        return "-"
    return ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][p % 12] + str(p // 12 - 1)


def ref_range(meta):
    r = meta.get("range_target") or {}
    if not r.get("targets"):
        return "（参考曲なし。高さ合わせは行われない）"
    hist = {k: "・".join(f"{note_name(int(p))} {v * 100:.0f}%" for p, v in h["hist"].items() if v >= .03) for k, h in (r.get("hist") or {}).items()}
    out = "、".join(f"{k} {note_name(v)}" + (f"（歌った長さの内訳: {hist[k]}）" if hist.get(k) else "") for k, v in r["targets"].items()) + (f"、最低音 {note_name(r['floor'])}" if r.get("floor") is not None else "")
    if r.get("only"):
        out += f"／作り直すときに高さを参考曲に合わせるのは {pitch_range.only_ja(r['only'])} だけ（前に選ばれた区切り）"
    if r.get("rates"):
        out += "／参考曲の歌の速さ（歌声から数えた 1 秒あたりの音の数。楽譜の数とは数え方が違うので、比べるときは区切りどうしの比で見る）: " + \
               "、".join(f"{k} {v}" for k, v in r["rates"].items())
    else:
        out += "／参考曲の区切りごとの速さは分からない（speed の reference は使えない）"
    return out


def song_first(meta):
    """曲の歌い始め: 歌詞のある最初の区切りの、最初の音（歌詞のないイントロなどは数えない）"""
    try:
        import abc_edit, align
        abc, lyrics = meta["abc"], meta.get("lyrics") or ""
        blocks = []
        for l in lyrics.splitlines():
            m = re.match(r"^\s*\[(.+?)\]\s*$", l)
            if m:
                blocks.append([m.group(1), 0])
            elif l.strip() and blocks:
                blocks[-1][1] += 1
        have, cnt = set(), {}
        for t, n in blocks:
            k = align.section_key(t)
            cnt[k] = cnt.get(k, 0) + 1
            if n:
                have.add((k, cnt[k]))
        sn = abc_edit.section_notes(abc)
        fb = abc_edit.first_beats(abc)
        for i, name, occ, *_ in abc_edit.sections(abc):
            if (align.section_key(name), occ) in have and sn.get(i):
                return f"区切り{i}（{name}）の 0 番、{note_name(sn[i][0][1])}、{ {'on': '表拍', 'off': '裏拍'}.get(fb.get(i), '拍の途中') }"
    except Exception:
        pass
    return "（読み取れませんでした）"


def note_list(meta):
    """区切りごとに、歌の音を番号順に（高さと、その音の時刻に歌い始める言葉）。曲の歌詞の時間（lyric_timing）があれば言葉を付ける"""
    try:
        import abc_edit
        sn = abc_edit.section_notes(meta["abc"])
        bpm = int(meta.get("bpm") or 120)
        q_sec = 60 / (int(re.search(r"^Q:1/4=(\d+)", meta["abc"], re.M).group(1)) or bpm)
    except Exception:
        return "  （読み取れませんでした）"
    units = [(float(u["t"]), u["text"]) for ln in (meta.get("lyric_timing") or []) for u in ln.get("units", []) if u.get("text", "").strip()]
    out = []
    for i, ns in sn.items():
        if not ns:
            continue
        parts = []
        for k, (t, p) in enumerate(ns):
            sec = t * q_sec
            w = min(units, key=lambda u: abs(u[0] - sec)) if units else None
            word = f"「{w[1].strip()}」" if w and abs(w[0] - sec) < 0.3 else ""
            parts.append(f"{k}:{note_name(p)}{word}")
        out.append(f"  区切り{i}: " + " ".join(parts))
    return "\n".join(out)


def capabilities_text():
    """できること・できないことの一覧（app/capabilities.json。画面の「できること」と同じもの）を、修正の会話の Claude への説明に足す"""
    try:
        caps = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capabilities.json"), encoding="utf-8"))
    except Exception:
        return ""
    mark = {"ok": "確かめ済み", "untested": "まだ試していない", "no": "できない"}
    rows = []
    for g in caps.get("groups", []):
        rows.append(f"[{g['title']}]")
        for it in g.get("items", []):
            extra = it.get("note") or ""
            rows.append(f"- {it['name']}: {mark.get(it.get('status'), it.get('status'))}" + (f"（{extra}）" if extra else ""))
    return ("\n\nアプリの機能の確かめ状況（ユーザーにも画面の「できること」で同じ一覧を見せている）:\n" + "\n".join(rows) +
            "\n- 修正の操作（ops）で実際にできることだけを「します」と書く。操作の説明に書いていないこと（例: 書き直しで途中の音の並び方を決める）は、「できます」「するようにします」と言わない。"
            "できるかどうか迷ったら、できないと伝えて、代わりにできることを言う（2026-11-23: 遅くする仕組みがないのに「遅くできるようにします」と答えた）"
            "\n- 「まだ試していない」機能を使う提案では、返事に、何をまだ試していないのかを書いて「（どの機能）はまだ試していないので、失敗することがあります」と一言添える。"
            "\n- 「できない」ものを頼まれたら、できないとはっきり言い、一覧の理由を伝える。できるふりをして別の操作に置き換えない。\n" + trial_log.text())


def section_keys_note(meta):
    """区切りごとにキーを変えた曲のとき、修正の会話の Claude に渡す説明"""
    sk = meta.get("section_keys")
    if not sk:
        return ""
    import key_plan
    return ("（この曲は区切りごとにキーが違う: " + "、".join(f"{pitch_range.part_ja(n, key_plan.NAME_JA)} {k}" for n, k in sk.items())
            + "。この曲では rewrite（一部の区切りの書き直し）は使えない。頼まれたらできないと答え、new_melody（全部作り直す。キーの分け方は保つ。変えるなら section_key）を案内する。"
              "key は曲全体を同じだけ動かし、区切りごとのキーの差は保たれる）")


def now_text(running):
    """今、曲を作っているか。会話だけだと、始まらなかった「作り直しを始めます。」を読んで「作っています」と答えてしまう（2026-12-28）"""
    return "\n\nアプリの今の状態（会話の内容より、こちらが正しい）: " + (
        "曲を作っている最中" if running else
        "曲は作っていない。「作っています」「お待ちください」とは書かない。直前の提案のあとで「早くして」のように急かされたら、その提案への同意として go を true にする。"
        "作っているかを聞かれただけなら go は false にし、作っていないと答える")


def chat(meta, sections, history, message, dev="", running=False, has_proposal=False, proposals=(), since=()):
    """meta: 曲の情報 / sections: 楽譜の区切り / history: [{"role": "user"|"assistant", "text": ...}]"""
    import sing_speed
    try:
        import abc_edit
        firsts = abc_edit.first_notes(meta["abc"])
        fbeats = abc_edit.first_beats(meta["abc"])
    except Exception:
        firsts, fbeats = {}, {}
    bj = {"on": "表拍", "off": "裏拍", "other": "拍の途中"}
    # 音域・歌い出しは、楽譜は歌を 1 オクターブ上に書くので、実際に歌う高さに直して見せる
    try:
        counts = {i: len(ns) for i, ns in abc_edit.section_notes(meta["abc"]).items()}
    except Exception:
        counts = {}
    # 歌の速さ（1 秒あたりに歌う音の数）も見せる（早口かどうかは、楽譜ではこの数で分かる）
    sec = "\n".join(f"  {i}: {name} {occ}回目（{a:.0f}〜{b:.0f}秒、歌の音域 {note_name(lo - 12 if lo is not None else None)}〜{note_name(hi - 12 if hi is not None else None)}"
                     f"、歌い出し {note_name(firsts.get(i))}（{bj.get(fbeats.get(i), '-')}）、歌の速さ 1秒あたり {counts.get(i, 0) / max(0.1, b - a):.1f} 音）"
                    for i, name, occ, a, b, lo, hi in sections)
    talk = "\n".join(("ユーザー: " if h["role"] == "user" else "あなた: ") + h["text"] for h in history)   # 会話の全部を渡す
    # 曲の情報は、同じ曲で相談している間は毎回同じなので、説明（system）の後ろに置く。前と同じ部分はキャッシュが効き、読み直さずに済む
    # （2026-11-22: 曲の情報を会話と一緒に 1 つの文で渡していたので、毎回約 6,700 を読み直していた）
    song_info = f"""

今の曲:
- タイトル: {meta.get('title') or '（なし）'}
- キー: {meta.get('key')} {meta.get('scale', 'major')} / BPM: {meta.get('bpm')}{section_keys_note(meta)}
- 曲調の指示: {meta.get('style')}
- 区切り（番号: 名前・何回目・時間・音域）:
{sec}
- できた歌声の速さ（1 秒あたりに歌う音の数。休みは除く）: {sing_speed.text(meta.get("lyric_timing")) or "（測れていない）"}
- 参考曲の歌の高さ（区切りごとの中心）: {ref_range(meta)}{chr(10) + "- 選ばれている参考曲: " + ref_name(meta) + "（ユーザーがこの曲名を言ったら、この参考曲のこと。下の分析" + ("と歌詞" if lyric_info.ref_lines(meta.get("reference_ana")) else "") + "は、この曲のもの）" if meta.get("reference_summary") else ""}{chr(10) + "- 参考曲の分析（相談の欄で選んだ参考曲。ユーザーが「参考曲のように」と言ったら、これを見て直し方を決める）:" + chr(10) + meta["reference_summary"] if meta.get("reference_summary") else ""}
- 曲の歌い始め（歌詞のある最初の区切りの最初の音）: {song_first(meta)}（「歌い出し」「最初の入り」と言われたら、この区切りの rewrite の pin と beat で指定する）
- 区切りごとの音の一覧（番号:高さ「その音で歌い始める言葉」。言葉がないのは、前の言葉を伸ばしている音）:
{note_list(meta)}
- 歌詞:
{meta.get('lyrics')}"""
    prompt = f"""これまでの会話:
{talk or '（なし）'}

ユーザーの新しい発言: {message}""" + now_text(running)
    dev = dev if dev and dev_enabled() else ""
    cond, back = conditions.fold(proposals)   # 決まっている条件（アプリが持つ）
    said = [*since, message]
    ana = meta.get("reference_ana")
    song_info += not_given(meta, ana) + "\n\n歌詞の書き方（lyrics の操作を書くとき。ユーザーの指示と食い違えば、指示を優先する）:\n" + LYRIC_RULES
    rhyme = lyric_info.rhyme_parts([h["text"] for h in history if h["role"] == "user"] + [message])
    song_info += "\n- 韻を踏む区切り: " + ("・".join(ja for k, ja in lyric_info.PARTS.items() if k in rhyme) + "（ユーザーが頼んだ区切り）。ほかの区切りは韻を頼まれていないので、言葉の意味と雰囲気を優先し、韻のために言葉を変えない" if rhyme else "なし（頼まれていない）。韻のために言葉を変えない")
    prompt = conditions.text(cond).strip() + "\n\n" + prompt
    best = None   # 書き直させても歌詞の量が合いきらないときは、一番近かった返事を使う
    system, note = CHAT_SYSTEM + conditions.RULES + DEV_NOTES.get(dev, "") + capabilities_text() + (RECORD_NOTE if write_enabled() else "") + song_info, ""
    for k in range(ORDER_RETRY + 1):
        out, writer = ask_json(system, prompt + note, chat_schema(CHAT_SCHEMA, dev), timeout=300, dev=dev)
        for key, v in (("reply_ja", ""), ("ops", []), ("ready", False), ("details", []), ("go", False), ("instructions_ja", "")):
            out.setdefault(key, v)
        raw = out
        touched = bool(out["ops"] or out["details"] or out.get("released"))
        bad = unbacked(out, ana, meta.get("reference_name"), said)
        if touched:
            out, b2 = conditions.apply(cond, out, said, lyrics_free=k > 0 and asked_lyrics)
            bad += b2
        out["ops"] = add_pace(out["ops"], out["instructions_ja"])
        b3, soft = song_problems(meta, out, has_proposal)
        bad += b3
        if touched and not b3:
            bad += [a for a, _ in missed(meta, out, message)]
        order, moved = lyric_order(meta, out, history, message) if touched else ([], False)
        style = order + (lyric_style(meta, out, cond, history, message, ana) if touched else [])
        if not (bad or soft or style) or dev == "write":
            best = None
            break
        copies = copied_lines(out, cond, ana) if touched else []
        if copies:   # 写した AI には、参考曲の言葉を見せずに書き直させる（数と韻の形だけ渡す）
            system = system.replace(lyric_info.ref_text(ana), lyric_info.ref_text(ana, words=False))
        rank = (len(b3), len(order), len(copies), len(bad), lyric_gap(meta, out["ops"]), len(style))
        if best is None or rank < best[0]:
            best = rank, out, writer, soft, style, bad, b3, order, moved
        asked_lyrics = bool(soft or style)
        note = "\n\n前のあなたの返事:\n" + json.dumps({k_: raw.get(k_) for k_ in ("reply_ja", "ops", "details", "released", "instructions_ja", "ready", "go")}, ensure_ascii=False) \
            + "\n\nこの返事には、次の誤りがありました。ほかの所は変えずに、そこだけを直して、返事を全部書き直してください（reply_ja に、誤りや書き直しのことは書かない）:\n" + "\n".join("- " + b for b in bad)
        if style:
            note += "\n- 歌詞（lyrics の操作）の次の所を直す。ほかの行は変えない:\n" + "\n".join("  - " + b for b in style)
        if soft:
            note += ("\n- 頼まれた速さに、歌詞の量が合っていません。前の返事の歌詞（lyrics の操作。なければ今の歌詞）をもとに、言葉を足す（減らす）lyrics の操作を入れ、details にも書く"
                     "（ユーザーが歌詞を変えるなと言っているときだけ変えない）:\n" + "\n".join("  - " + b for b in soft))
    if best:   # 直しきれなかった。条件は守られている（根拠のない変更は外してある）ので、一番よかった返事を使い、残った所を正直に出す
        _, out, writer, soft, style, bad, b3, order, moved = best
        if b3:
            raise ClaudeError("修正の内容を決められませんでした: " + "／".join(b3))
        no = speed_impossible(meta, out["ops"]) if conditions.whole_melody(out["ops"]) else []
        if no:   # このままでは何回作り直しても条件に合わないので、始めさせない
            out["ready"] = out["go"] = False
            out["reply_ja"] = "まだ作り直しを始めていません。" + "。".join(no) + "。\n歌詞を増やす（減らす）書き直しを試しましたが、必要な量に届きませんでした。「歌詞をもっと増やして」のように送っていただくと、続きから書き直します。"
        elif soft:
            out["reply_ja"] = (out["reply_ja"] + "\n歌詞の言葉の量が、頼まれた速さの目安に少し合っていません（" + "／".join(soft) + "）。作れますが、条件に合う曲ができずに失敗しやすくなります。").strip()
        if unbacked(out, ana, meta.get("reference_name"), said):
            out["reply_ja"] = "参考曲の歌詞は AI に渡されていないため、歌詞や韻が似ているかどうかは、AI には分かりません。" + ("作った歌詞案を下に出します。" if touched else "")
        if copied_lines(out, cond, ana):   # 参考曲の歌詞を写したままの歌詞は、出さない・曲にもしない（2027-01-01: 軽いモデルが丸写しした）
            old = lyric_of((cond or {}).get("ops"))
            out["ops"] = [dict(o, lyrics=old) if o.get("type") == "lyrics" else o for o in out["ops"] if o.get("type") != "lyrics" or old]
            out["ready"] = out["go"] = False
            out["reply_ja"] = f"{writer} が参考曲の歌詞をそのまま写したので、その歌詞は使いませんでした。" + ("前の歌詞案のままです。" if old else "") + "もう一度送るか、右上の設定で別の AI を選んでください。"
            style, soft, order = [], [], lyric_order(meta, out, history, message)[0]
        if order:   # 書き直させても区切りが足りない。サビ・Bメロは、同じ歌詞のくり返しで埋める。A メロなどが足りなければ、始めさせない
            left, _ = lyric_order(meta, out, history, message, fill=True)
            style = [b for b in style if b not in order]
            if left:
                out["ready"] = out["go"] = False
                out["reply_ja"] = "歌詞の区切りがそろわなかったので、まだ作り直せません。「歌詞を全部の区切りで書き直して」のように送ってください。"
                style = left + style
            else:
                moved = True
        left_ = [b for _, b in missed(meta, out, message)]
        if left_:   # 何度直させても入らなかったご指示は、黙って進めずに出す
            out["ready"] = out["go"] = False
            out["app_notes"] = ["次のご指示が、まだ提案に入っていません: " + "、".join(left_) + "。もう一度送ってください"]
        if style:
            out["app_notes"] = out.get("app_notes", []) + ["歌詞で、まだ合っていない所: " + b for b in style]
        if any("根拠" in b or "quote" in b or "両方あります" in b for b in bad):
            out["app_notes"] = out.get("app_notes", []) + ["根拠になるご発言を確かめられなかった変更は、反映していません（決まっている条件のままです）"]
    gone = absent(meta, out, message) if conditions.whole_melody(out["ops"]) else []
    if gone:
        out["app_notes"] = out.get("app_notes", []) + [f"この曲の歌詞に{'・'.join(gone)}はないので、その指定は入れていません"]
    if moved:
        out["app_notes"] = out.get("app_notes", []) + ["歌詞の区切りを、今の曲と同じ順番にそろえました（足りないサビ・Bメロは、同じ歌詞のくり返しにしています）"]
    return finish(meta, out, cond, back, message, writer)


def ref_name(meta):
    return re.sub(r"\.\w{2,4}$", "", meta.get("reference_name") or "").strip() or "（名前は分からない）"


def not_given(meta, ana):
    """AI に渡していない情報の一覧。ないものを、あるように答えさせない（2027-01-01）"""
    no = ["曲の音そのもの（あなたは曲を聞いていない）"]
    if meta.get("reference_summary"):
        no.append("参考曲の音とメロディーの並び")
        if not lyric_info.ref_lines(ana):
            no.append("参考曲の歌詞・韻の踏み方")
    else:
        no.append("参考曲（選ばれていない）。ほかの曲の歌詞・韻・メロディー・構成")
    return "\n\n渡していない情報（聞かれたら「渡されていないので分かりません」と答える）: " + "、".join(no)


CLAIM = re.compile(r"踏まえ|意識し|反映|寄せ|似せ|近づけ|参考に|ならっ|理解し|把握し|手本")
DENY = re.compile(r"ません|ない(ので|ため|です|と)|分から|わから")


def unbacked(out, ana, name, said):
    """渡していない参考曲の歌詞・韻を、知っているように書いた文（直させる誤り）"""
    if lyric_info.ref_lines(ana):
        return []
    songs = ["参考曲", "元ネタ"] + [n for n in [re.sub(r"\.\w{2,4}$", "", name or "").strip()] if len(n) > 1]
    for t in said:
        songs += [m.strip("「」『』 ") for m in re.findall(r"(「[^」]{2,}」|『[^』]{2,}』|[ァ-ヶー・]{5,})(?=の歌詞|みたい|のよう|っぽ|に似|と同じ|くらい|を意識)", t)]
    text = out.get("reply_ja", "") + "\n" + "\n".join(conditions.body(r[2]) for r in conditions.rows(out.get("details")))
    for l in re.split(r"[。\n]", text):
        who = next((n for n in songs if n and n in l), None)
        if who and re.search(r"歌詞|韻|言葉", l) and CLAIM.search(l) and not DENY.search(l):
            return [f"「{l.strip()}」と書いていますが、{who}の歌詞・韻は渡していません。知っているように書かず、渡されていないので分からないと書く"]
    return []


def lyric_of(ops):
    return next((o["lyrics"] for o in ops or [] if o.get("type") == "lyrics" and o.get("lyrics")), "")


def copied_lines(out, cond, ana):
    """新しく書いた歌詞のうち、参考曲の歌詞を写した行"""
    now = lyric_of(out["ops"])
    return lyric_info.copied(now, ana) if now and now != lyric_of((cond or {}).get("ops")) and lyric_info.ref_lines(ana) else []


def lyric_order(meta, out, history, message, fill=False):
    """歌詞の操作の区切りを、今の曲と同じ順番にそろえる（out の操作を書き換える）。(足りない所の文, 並べ直したか)"""
    op = next((o for o in out["ops"] if isinstance(o, dict) and o.get("type") == "lyrics" and o.get("lyrics")), None)
    if not op or not meta.get("lyrics") or lyric_info.reshape([h["text"] for h in history if h["role"] == "user"] + [message]):
        return [], False
    new, bad = lyric_info.arrange(op["lyrics"], meta["lyrics"], fill)
    if bad or new == op["lyrics"]:
        return bad, False
    out["ops"] = [dict(o, lyrics=new) if o is op else o for o in out["ops"]]
    return [], True


def lyric_style(meta, out, cond, history, message, ana):
    """AI が書いた歌詞の、韻・英語の割合・日本語だけの決まり・参考曲を写した所（アプリが数えた結果）。歌詞が前の案から変わっていなければ見ない"""
    now = lyric_of(out["ops"])
    if not now or now == lyric_of((cond or {}).get("ops")):
        return []
    said = "\n".join([h["text"] for h in history if h["role"] == "user"] + [message])
    try:
        return lyric_info.problems(now, base=meta.get("lyrics") or "", rules=out["instructions_ja"] + "\n" + "\n".join(f"{r[1]}: {conditions.body(r[2])}" for r in conditions.rows(out["details"])), ana=ana, said=said, rhyme=lyric_info.rhyme_parts(said.split("\n")))
    except Exception as e:  # noqa: BLE001  数えられなくても、返事は出す
        print("歌詞を数えられませんでした:", repr(e), flush=True)
        return []


SHOW = re.compile(r"歌詞.{0,20}(見せ|みせ|提示|出せ|出して|表示|全文|教えて|確認)|(見せ|みせ|提示|全文).{0,12}歌詞|全文.{0,6}(見せ|みせ|出せ|出して)")


def finish(meta, out, cond, back, message, writer):
    """画面に出す形に整える: 歌詞の全文、外した条件とその根拠、戻した条件の知らせ、答えた AI の名前"""
    before, now = lyric_of((cond or {}).get("ops")), lyric_of(out["ops"])
    show = bool(out.pop("show_lyrics", False)) or bool(SHOW.search(message))
    proposal = bool(out["ops"] or out["details"])
    if show and cond and not proposal:   # 歌詞を見せるだけの返事でも、提案はそのまま残す
        out.update(ops=cond["ops"], details=conditions.build([(t, s, dict(it, new=False)) for _, t, s, it in conditions.numbered(cond)]), ready=True, instructions_ja=cond["instructions"] or out["instructions_ja"])
        proposal, now = True, before
    if now and (show or now != before):
        out["lyrics_view"] = lyric_info.view(now, before or meta.get("lyrics"))
    elif show and meta.get("lyrics"):
        out["lyrics_view"] = lyric_info.view(meta["lyrics"], label="今の曲の歌詞")
    if out["ops"]:
        out["kept"] = True   # 条件がそろっている提案
        if back:
            out["app_notes"] = [f"前の提案で、ご指示がないのに抜けていた条件を {back} 件戻しました"] + out.get("app_notes", [])
    out["writer"] = writer
    return out


def add_pace(ops, text):
    """メロディーを全部作り直すのに、早口・ゆったりの指定（pace）を AI が入れ忘れていたら、指示の文から読み取って足す（2026-12-31）"""
    ops = list(ops or [])
    if not any(o.get("type") == "new_melody" and not o.get("sections") for o in ops) or any(o.get("type") == "pace" for o in ops):
        return ops
    try:
        want = orders.read(text or "")["speed"]
    except Exception:  # noqa: BLE001  長さなど、ほかの読み取りの誤りでは止めない
        return ops
    return ops + [{"type": "pace", "part": p, "no": no, "tempo_feel": s} for k, s in want.items() for p, no in [pitch_range.split(k)]]


def pace_plan(meta, ops):
    """作り直す曲の、早口・ゆったりにする区切り（worker/yue2_job.py の apply_ops と同じ決め方）"""
    return speed_frame.set_pace(meta.get("speed_plan"), ops)


def key_problems(meta, ops, full):
    """区切りごとのキー（section_key）の、直さないと使えない誤り"""
    mine = [o for o in ops if o.get("type") == "section_key"]
    if not mine:
        return []
    if not full:
        return ["section_key は new_melody と一緒にだけ使えます。メロディーを全部作り直してよいか、reply_ja で聞いてください（ops は空にする）"]
    if not meta.get("key") or not meta.get("bpm"):
        return ["この曲にはキーか BPM の記録がないので、section_key は使えません。ops に入れず、できないことを reply_ja で伝えてください"]
    bad = [f"section_key の key「{o.get('key')}」が読めません。\"Ab major\"「F minor」のように書く（元のキーに戻すなら \"none\"）" for o in mine if o.get("key") != "none" and not section_keys.op_key(o.get("key"))]
    if any(o.get("part") not in (*section_keys.NAME_JA, "all") for o in mine):
        bad.append("section_key には part を必ず書いてください")
    return bad


def song_problems(meta, out, has_proposal):
    """(直さないと使えない誤り, できれば直させたい所)。日本語の文の一覧"""
    ops, bad = [o for o in out["ops"] if isinstance(o, dict)], []
    full = any(o.get("type") == "new_melody" and not o.get("sections") for o in ops)
    if out["go"] and not ops and not has_proposal:
        bad.append("go が true なのに、始める内容がありません（まだ提案を出していません）。会話で決まっている内容から ops・details・instructions_ja を全部書き、ready と go を true にする。内容が決まっていなければ go を false にして聞き返す")
    if any(o.get("type") == "pace" and o.get("tempo_feel") not in ("fast", "slow", "none") for o in ops):
        bad.append("pace には tempo_feel（fast・slow・none のどれか）を必ず書いてください")
    if any(o.get("type") == "pace" for o in ops) and not full:
        bad.append("pace は new_melody と一緒にだけ使えます。一部の区切りだけを書き直すなら rewrite の speed を使ってください")
    only = [x for o in ops if o.get("type") == "range" for x in o.get("only") or []]
    if only and not full:
        bad.append("range の only は new_melody と一緒にだけ使えます。一部の区切りだけを参考曲の高さで書き直すなら rewrite（direction none）を使ってください")
    elif only and not (meta.get("range_target") or {}).get("targets"):
        bad.append("参考曲が選ばれていないので、range の only は使えません。ops に入れず、「参考曲を選ぶ」から曲を選んでもらうよう reply_ja で伝えてください")
    elif only:
        now = next((o.get("lyrics") for o in ops if o.get("type") == "lyrics" and o.get("lyrics")), None) or meta.get("lyrics") or ""
        bad += [x + "。range の only から外し、できないことを reply_ja で伝えてください" for x in pitch_range.only_missing(pitch_range.clean_only(only), meta["range_target"]["targets"], now)]
    bad += key_problems(meta, ops, full)
    if any(o.get("type") in ("pace", "range") and o.get("part") in ("intro", "interlude", "outro") for o in ops):
        bad.append("pace と range の part は、歌のある区切り（verse・pre-chorus・chorus・bridge）か all にしてください")
    words = next((o.get("lyrics") for o in ops if o.get("type") == "lyrics" and o.get("lyrics")), None) or meta.get("lyrics") or ""
    asked = [pitch_range.part_key(o.get("part"), o.get("no")) for o in ops if o.get("type") in ("pace", "section_key") and o.get("part") in pitch_range.NAME_JA]
    bad += [f"この曲の歌詞に{x}がありません。pace・section_key から外し、できないことを reply_ja で伝えてください" for x in dict.fromkeys(pitch_range.parts_missing(asked, words))]
    if bad or not full:
        return bad, []
    lyrics, plan, bpm = speed_parts(meta, ops)
    try:
        soft = speed_frame.lyric_problems(lyrics, plan, bpm) if plan and bpm else []
    except Exception:  # noqa: BLE001
        soft = []
    return [], soft


def lyric_gap(meta, ops):
    """頼まれた速さに要る歌詞の量との差（要る量に対する割合の合計）。小さいほど近い"""
    lyrics, plan, bpm = speed_parts(meta, ops)
    gap = 0
    for n, _nth, kind, ns, _ja in speed_frame.asked(lyrics, plan):
        if kind == "fast":
            gap += max(0, 1 - sum(ns) / speed_frame.total_target(n, bpm)) + max(0, sum(ns) / len(ns) / speed_frame.line_target(n, "fast", bpm) - speed_frame.LINE_OVER) \
                + max(0, max(ns) / speed_frame.line_target(n, "fast", bpm) - speed_frame.LINE_MAX) / 10
        else:
            gap += abs(sum(ns) / len(ns) / speed_frame.line_target(n, kind, bpm) - 1)
    return gap


def absent(meta, out, message):
    """番号で頼まれたのに、この曲の歌詞にない区切り（「9番のサビ」）。日本語の名前"""
    words = lyric_of([o for o in out["ops"] if isinstance(o, dict)]) or meta.get("lyrics") or ""
    got = []
    for f in (lambda: [pitch_range.part_key(*k) for k in orders.speeds(message) if isinstance(k, tuple)], lambda: list(key_plan.asked(message)),
              lambda: [pitch_range.part_key(x["part"], x["no"]) for x in orders.range_only(message) or []]):
        try:
            got += f()
        except orders.OrderError:
            pass
    return list(dict.fromkeys(pitch_range.parts_missing(got, words, key_plan.NAME_JA)))


def missed(meta, out, message):
    """ユーザーが区切りを選んで頼んだのに、作り直しの操作に入っていない音域・速さ・キー [(AI に直させる文, 画面に出す文)]"""
    ops = [o for o in out["ops"] if isinstance(o, dict)]
    if not conditions.whole_melody(ops):
        return []
    none = absent(meta, out, message)   # この曲にない区切りは、入れさせない
    bad = [] if none else [(b, "音域を合わせる区切り") for b in missed_only(out, message)]
    try:
        want = {k: v for k, v in orders.speeds(message).items() if isinstance(k, tuple)}
    except orders.OrderError:
        want = {}
    plan, just = pace_plan(meta, ops), re.search(orders.ONLY_WORD, message)
    for (n, no), en in want.items():
        kind, ja = "fast" if en == orders.FAST else "slow", pitch_range.part_ja(pitch_range.part_key(n, no))
        if ja in none:
            continue
        if pitch_range.pick(plan, n, no) != kind:
            bad.append((f"ユーザーは{ja}を{speed_frame.JA[kind]}にと頼んでいます。pace（part {n}・no {no}・tempo_feel {kind}）を書く", f"{ja}を{speed_frame.JA[kind]}に"))
        elif no and just and plan.get(n) == kind and (n, 0) not in want:
            bad.append((f"ユーザーが{speed_frame.JA[kind]}にと頼んだのは{ja}だけです。ほかの回まで{speed_frame.JA[kind]}にしない（part {n}・no 0 の none と、no {no} の {kind} を書く）", f"{speed_frame.JA[kind]}にするのは{ja}だけ"))
    if meta.get("key") and meta.get("bpm"):
        main = meta["key"] + ("m" if meta.get("scale") == "minor" else "")
        now = section_keys.set_keys(meta.get("section_keys"), ops, main) or {n: section_keys.op_key(main) for n in section_keys.NAME_JA}
        for k, key in key_plan.asked(message).items():
            n, no = pitch_range.split(k)
            ja = pitch_range.part_ja(k, key_plan.NAME_JA)
            name = key.rstrip("m") + (" minor" if key.endswith("m") else " major")
            if ja not in none and pitch_range.pick(now, n, no) != key:
                bad.append((f"ユーザーは{ja}のキーを {name} にと頼んでいます。section_key（part {n}・no {no}・key {name}）を書く。曲全体を動かす key は使わない", f"{ja}のキーを{section_keys.key_ja(key)}に"))
    return bad


def missed_only(out, message):
    """ユーザーが「1番のAメロだけ音域を合わせて」のように区切りを選んだのに、作り直しの操作に入っていないとき（直させる誤り）"""
    try:
        want = orders.range_only(message)
    except orders.OrderError:
        return []
    ops = [o for o in out["ops"] if isinstance(o, dict)]
    got = pitch_range.clean_only([x for o in ops if o.get("type") == "range" for x in o.get("only") or []])
    if not want or not conditions.whole_melody(ops) or sorted(map(str, got or [])) == sorted(map(str, want)):
        return []
    return [f"ユーザーは、高さを参考曲に合わせる区切りを {pitch_range.only_ja(want)} だけに選んでいます。range の only に {json.dumps(want, ensure_ascii=False)} と書く"]


def speed_parts(meta, ops):
    """作り直したあとの (歌詞, 早口・ゆったりにする区切り, BPM)"""
    ops = [o for o in ops if isinstance(o, dict)]
    return (next((o.get("lyrics") for o in ops if o.get("type") == "lyrics"), None) or meta.get("lyrics") or "", pace_plan(meta, ops),
            next((o.get("bpm") for o in ops if o.get("type") == "tempo"), None) or meta.get("bpm"))


FIT_SYSTEM = """あなたは日本語の作詞家です。歌詞の行ごとに、長さの違う言い換えの案を出します。

- 意味・雰囲気・言葉づかい・使っている言語は変えない。元の言い回しをできるだけ残し、削れる言葉を削る（足りないときは足す）
- 元の歌詞と同じように、漢字とかなを混ぜたふつうの日本語で書く（全部ひらがなにしない）
- 日本語として意味の通る、正しい言葉だけを使う。前後の行とつながるようにし、助詞の抜け・脱字がないか読み返す
- 音の数はひらがなで数える（「きょ」は 1 音、「ん」「っ」「ー」も 1 音。英語は音節の数）
- 案は 1 行につき 6 つ。目安の音の数の前後で、少しずつ長さを変える。よい順に並べる"""
FIT_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {
    "type": "object", "properties": {"no": {"type": "integer"}, "options": {"type": "array", "items": {"type": "string"}}},
    "required": ["no", "options"], "additionalProperties": False}}}, "required": ["lines"], "additionalProperties": False}


PICK_SYSTEM = """あなたは日本語の歌詞の校正者です。歌詞の各行について、案の中から一番よいものを番号で 1 つずつ選びます。

- 助詞の抜け・脱字・意味の通らない言葉・不自然な縮め方のある案は選ばない（例: 「限界突破速度踊れ」は助詞が抜けている）
- 行どうしがつながって読め、元の歌詞の意味と言い回しに一番近いものを選ぶ"""
PICK_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {
    "type": "object", "properties": {"no": {"type": "integer"}, "choice": {"type": "integer"}}, "required": ["no", "choice"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False}


def _fit_section(lyrics, head, lines, name, kind, bpm):
    """区切りの歌詞を、1 行の音の数の目安に合わせる。AI は言い換えの案を出すだけで、音の数はコードが数えて選ぶ。合わなければ None"""
    t, count = speed_frame.line_target(name, kind, bpm), speed_frame.line_count
    lo, hi = (.93 * t, speed_frame.LINE_OVER * t) if kind == "fast" else (.6 * t, 1.1 * t)
    need = max(len(lines), speed_frame.lines_needed(name) if kind == "fast" else 0)
    lines = lines + [""] * (need - len(lines))   # 早口に行の数が足りなければ、新しい行も書かせる
    best = {i: [l] for i, l in enumerate(lines) if l and lo <= count(l) <= hi}   # 合っている行は変えない
    tried = {}
    for _ in range(ORDER_RETRY + 2):
        rest = [i for i in range(need) if i not in best]
        if not rest:
            break
        ask = []
        for i in rest:
            n = count(lines[i]) if lines[i] else 0
            ask.append(f"{i + 1} 行目: " + (f"「{lines[i]}」は {n} 音。{t} 音くらい（{round(lo + .49)}〜{int(hi)} 音）にするので、{abs(n - t)} 音{'減らす' if n > t else '増やす'}" if lines[i]
                                          else f"前の行に続く新しい行を書く。{t} 音くらい（{round(lo + .49)}〜{int(hi)} 音）")
                       + ("。前に出した案は合わなかった: " + "、".join(f"「{o}」{count(o)} 音" for o in tried[i][-4:]) if tried.get(i) else ""))
        out, _w = ask_json(FIT_SYSTEM, f"歌詞の全体（参考）:\n{lyrics}\n\n{head} の次の行の案を出してください。no は行の番号です:\n" + "\n".join(ask), FIT_SCHEMA, timeout=300)
        for l in out.get("lines", []):
            i = int(l.get("no", 0)) - 1
            if i not in rest:
                continue
            for o in l.get("options", []):
                o = re.sub(r"\s+", " ", str(o)).strip()
                if not o or re.search(r"[\[\]（(]", o) or _broken_lines([lines[i] or " ".join(lines)], [o]):
                    continue
                (best if lo <= count(o) <= hi else tried).setdefault(i, []).append(o)
    if len(best) < need:
        return None
    many = [i for i in range(need) if len(best[i]) > 1]
    pick = {i: 0 for i in range(need)}
    if many:   # 長さの合う案の中から、日本語として一番自然な行を選ばせる（選ぶだけで、書き換えはさせない）
        try:
            out, _w = ask_json(PICK_SYSTEM, f"元の歌詞の {head}:\n" + "\n".join(l for l in lines if l) + "\n\n案:\n"
                               + "\n".join(f"{i + 1} 行目\n" + "\n".join(f"  {k}: {o}" for k, o in enumerate(best[i])) for i in range(need)), PICK_SCHEMA, timeout=120)
            for l in out.get("lines", []):
                i, k = int(l.get("no", 0)) - 1, int(l.get("choice", 0))
                if i in best and 0 <= k < len(best[i]):
                    pick[i] = k
        except ClaudeError:   # 選べなくても、長さの合う案はそろっている
            if getattr(CANCEL, "key", None) in CANCELLED:
                raise
    return [best[i][pick[i]] for i in range(need)]


def _broken_lines(old, new):
    """書き直した歌詞の書き方がおかしい行（日本語の文）。漢字の割合が元より大きく減っていれば、ひらがなに開いたまま書いたもの"""
    rate = lambda ls: len(re.findall(r"[一-龥々]", "".join(ls))) / max(1, len(re.sub(r"\s", "", "".join(ls))))
    if rate(new) < .6 * rate(old):
        return ["漢字で書く言葉がひらがなになっている"]
    return []


def fit_lyrics(meta, ops, said=()):
    """作り始める直前に、AI が書いた歌詞の音の数を、提案した早口・ゆったりの目安に合わせ直す（2027-01-01 ユーザー「言わなくても直せ」）。
    (ops, [{"section", "before", "after"}])。直すのは目安から外れた区切りだけで、ほかの区切りは 1 文字も変えない。
    said: ユーザーが書いた文。歌詞をユーザーが自分で書いた区切りは変えない。合わせきれなければ ClaudeError"""
    op = next((o for o in ops if isinstance(o, dict) and o.get("type") == "lyrics" and o.get("lyrics")), None)
    if not op or meta.get("bgm") or not any(isinstance(o, dict) and o.get("type") == "new_melody" and not o.get("sections") for o in ops):
        return ops, []
    _, plan, bpm = speed_parts(meta, ops)
    if not plan or not bpm:
        return ops, []
    said = re.sub(r"\s", "", "\n".join(said))
    parts = re.split(r"(?m)^(\s*\[[^\]\n]+\]\s*)$", op["lyrics"])   # [前, 見出し, 中身, 見出し, 中身, …]
    changed, done, heads = [], {}, ""
    for i in range(1, len(parts), 2):
        head, body = parts[i].strip(), parts[i + 1]
        before, heads = heads, heads + head + "\n"   # 前の見出しを付けて数える（「2番のAメロだけ早口」の 2 番目が分かるように）
        lines = [l.strip() for l in body.split("\n") if l.strip()]
        text = lambda ls: before + head + "\n" + "\n".join(ls)
        bad = speed_frame.lyric_problems(text(lines), plan, bpm)
        if not bad or all(re.sub(r"\s", "", l) in said for l in lines):
            continue
        name, _nth, kind, _ns, _ja = speed_frame.asked(text(lines), plan)[-1]
        key = (kind, *lines)
        if key not in done:
            got = _fit_section(op["lyrics"], head, lines, name, kind, bpm)
            if got and speed_frame.lyric_problems(text(got), plan, bpm):
                got = None
            if not got:
                raise ClaudeError(f"{head} の歌詞を、提案した音の数に合わせきれませんでした（{bad[0]}）")
            done[key] = got
        parts[i], parts[i + 1] = head + "\n", "\n".join(done[key]) + "\n\n"
        changed.append({"section": head, "before": lines, "after": done[key]})
    if not changed:
        return ops, []
    return [dict(o, lyrics="".join(parts)) if o is op else o for o in ops], changed


def speed_impossible(meta, ops):
    """メロディーを全部作り直すとき、歌詞の量のせいで、頼まれた速さに絶対にならない区切り（日本語の文）"""
    if meta.get("bgm") or not any(isinstance(o, dict) and o.get("type") == "new_melody" and not o.get("sections") for o in ops):
        return []
    return speed_frame.impossible(*speed_parts(meta, ops))


# ---------------- BGM（歌のない曲）の曲調の指示 ----------------
BGM_SYSTEM = """あなたは BGM の作曲家です。作曲 AI（YuE2）に渡す「曲調の指示」を書きます。歌のない曲です。

曲調の指示（style）:
- 英語のカンマ区切りの語句で 20〜60 語。Instrumental で始め、何のための曲か、楽器と弾き方、主旋律を弾く楽器、雰囲気、盛り上がり方を書く
- ユーザーの説明にあることは全部入れる。「〜なし」「〜は控えめ」は、no drums や harp only very sparse in the background のように書く
- 楽器が 1 つでも書かれていれば、それ以外の楽器は足さない。楽器が何も書かれていないときだけ、雰囲気に合う楽器を選ぶ。声・歌・コーラスは書かない
- 省いてよいのは、キー・スケール・BPM・テンポの数字だけ（楽譜で固定する）。頼まれていない曲の長さは書かない

key・scale・bpm: 曲に合うものを選ぶ（指定があるときは、それをそのまま書く）"""

NO_VOICE = ("no vocals", "no singing", "no choir", "no spoken words")   # BGM の指示文に必ず入れる（YuE2 公式の歌なし曲の手順と同じ。2026-12-27）
BGM_KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
BGM_SCHEMA = {"type": "object", "properties": {
    "style": {"type": "string"}, "key": {"type": "string", "enum": BGM_KEYS}, "scale": {"type": "string", "enum": ["major", "minor"]},
    "bpm": {"type": "integer"}, "orders": orders.SCHEMA}, "required": ["style", "key", "scale", "bpm", "orders"], "additionalProperties": False}


def write_bgm(description, fixed_text=""):
    """({"style", "key", "scale", "bpm"}, 書いた AI の名前, AI に渡した文, 指示と英語の対応)。
    頼んだことが曲調の指示に入っているかを確かめ、抜けていれば書き直させるのは、歌と同じ（orders.py）"""
    want = orders.read(description)
    want["fixed"] = [(ja, en) for ja, en in want["fixed"] if not re.search(r"singing|vocals", en)]   # 歌い方・声の決まった英語は、BGM には入れない
    prompt = f"ユーザーの BGM の説明: {description or '（なし）'}\n{fixed_text}\n曲調の指示を1つ書いてください。" + orders.ask_text(want)

    def check(o):
        s = str(o.get("style", "")).strip()
        bad = orders.problems(want, s, o.get("orders"))
        if not orders.has(s, "instrumental"):
            bad.append("instrumental が入っていません")
        return s, bad
    out, writer = ask_json(BGM_SYSTEM, prompt, BGM_SCHEMA, timeout=600)
    style, bad = check(out)
    fixes = []
    while bad and len(fixes) < ORDER_RETRY:
        fixes.append({"style": style, "problems": bad})
        out, writer = ask_json(BGM_SYSTEM, prompt + "\n\n前に書いた曲調の指示:\n" + style + "\n\nこの指示には、次の誤りがあります。全部直して書き直してください。ほかの所は変えないでください:\n"
                               + "\n".join("- " + b for b in bad), BGM_SCHEMA, timeout=600)
        style, bad = check(out)
    if bad:
        raise orders.OrderError("ご指示の一部が YuE2 への指示文に入らなかったので、曲を作るのをやめました（Modal の料金はかかっていません）:\n" + "\n".join("・" + b for b in bad))
    style = ", ".join([style.strip().rstrip(".,")] + [w for w in NO_VOICE if not orders.has(style, w)])
    return ({"style": style, "key": out["key"], "scale": out["scale"], "bpm": max(60, min(200, int(out["bpm"])))}, writer,
            {"system": BGM_SYSTEM, "prompt": prompt, "fixes": fixes}, orders.table(want, out.get("orders")))


# ---------------- 曲のタイトル ----------------
# ---------------- できた BGM を相談して直す ----------------
BGM_CHAT_SYSTEM = """あなたは、曲生成アプリの中で、ユーザーと会話しながら BGM（歌のない曲）の修正内容を決める係です。
作曲 AI（YuE2）は日本語の頼みごとを理解できないので、あなたがユーザーの希望を「修正の操作（ops）」に直します。

話し方: 日本語の敬語（です・ます）。手短に。例え話をしない。できないことはできないと言う。

できる操作（ops の要素）:
- {"type": "from", "sec": 秒}  曲の途中から最後までだけを作り直す。sec より前は元の曲の音のまま残る。主旋律とコードの楽譜は同じものを渡し、演奏（楽器・弾き方・盛り上がり）が変わる。
  「1:03以降のハープを控えめに」のように、時間より後ろだけを直したいときに使う。何をどう変えるかは、一緒に style を入れて伝える。style がなければ同じ指示で別の演奏になる。
  key・tempo・new_melody・replay とは一緒に使えない。sec は 5 以上、曲の終わりの 10 秒前まで。
- {"type": "style", "style": "新しい英語の曲調の指示の全文"}  楽器・弾き方・雰囲気・盛り上がり方を変える。今の指示から、頼まれたところだけを変え、ほかの語句は残す。
  from がなければ、同じ楽譜（主旋律とコード）で曲全体を演奏し直す。
  Instrumental で始める英語のカンマ区切り。「〜なし」は no drums、「〜は控えめ」は harp only very sparse in the background のように書く。頼まれていない楽器を足さない。歌・声は書かない。キー・BPM の数字は書かない
- {"type": "tempo", "bpm": 60〜200}  速さを変える（主旋律とコードはそのまま、曲全体を演奏し直す）
- {"type": "key", "key": "D", "scale": "major|minor"}  キーを変える。楽譜から書き直すので、メロディも変わる
- {"type": "new_melody"}  メロディとコードを新しく作り直す（曲全体）
- {"type": "replay"}  指示も楽譜も同じまま、別の演奏にする（曲全体）。ほかの操作がないときだけ使う
- {"type": "title", "title": "新しいタイトル"}  タイトルを変える。頼まれたとき、提案に同意されたときだけ

できないこと（頼まれたらはっきり言い、代わりにできることを伝える）:
- 途中の一部だけ（0:30〜0:50 だけなど）の作り直し。できるのは「ある所から最後まで」か「曲全体」
- ほかの楽器の演奏をまったく変えずに、1 つの楽器だけを変える・消す・音量を変えること。演奏し直すので、ほかの楽器の弾き方も変わる
- 曲の長さの指定、ループ用の加工、歌を入れること
- 楽器の指示は YuE2 が守らないこともある。守られる保証はないと、必要なときに一言伝える
- 「YuE2 への指示の強さ」は、右上の設定（⚙）で変える。この会話では変えられない

作り直しは、出した ops だけをそのまま実行する。今の曲調の指示には、前の修正で変えた内容がもう入っている。

返し方:
- instructions_ja: これまでの会話全体で、ユーザーがこの曲に指示してきた内容の要約（今回の発言も含める）。「・どこを: 指示の中身」の箇条書きで短く。
  取り消された指示は入れない。感情的な言葉と、ユーザーが言っていないことは入れない
- reply_ja: ユーザーへの会話の返事だけ。1〜3 文で短く。細かい中身は details に書く。聞き返すときの質問はここに書く。
  「この内容で作り直します」「よろしいですか」などの締めの文は書かない（アプリが付ける）
- details: 修正の内容。見出しごとのまとまりの配列。変更がないときは空の配列
  - title は見出し（「作り直す範囲」「楽器」「雰囲気」「速さ」など）、items は 1 つが 1 行
  - 変える前と後があるものは before と after に入れ、text は空。それ以外は text に入れ、before と after は空。section は空の文字列
  - 「作り直す範囲」は必ず書く（「1:03から最後まで。それより前は元の音のまま」「曲全体」など）
  - 前に決まった条件（「決まっている条件」）は書き写さない。今回足す・変えるものだけを書く（残りはアプリが出す）。new は true と書く
- ops: まだ決まっていない（聞き返す・相談する）ときは空の配列
- ready: ops がそろっていて、作り直してよい状態なら true
- 指示があいまいなら、推測で作り直さずに聞き返す（どこから直すかが分からないときなど）
- go: ユーザーの新しい発言が「作り直しを始めろ」という命令や同意なら true。アプリは確かめ直さずに、すぐ作り始める
  （2026-12-31 ユーザー「『その方向で早く作れ』と言ったのに聞き直すな。指示しているのだからさっさと作れ」）。
  - 前の提案のままでよい（「OK」「それでよろしく」「お願い」「作って」「早く作れ」「もう一度作って」など）: go を true、ops と details は空の配列、ready は false。前の提案の内容で始まる
  - 提案はまだ出していないが、会話で方向が決まっていて「その方向で作れ」と言われた、または「サビを高くして作って」のように、直す内容と作れという命令が一緒に言われた:
    go を true にし、ops・details・instructions_ja を全部書き、ready も true にする。その内容ですぐ始まる
  - 直してほしい所を言っただけ（作れとは言っていない）、質問、感想、内容が決まらず聞き返すとき: false
  go が true のとき、reply_ja は「作り直しを始めます。」のように短くする"""

BGM_CHAT_SCHEMA = json.loads(json.dumps(CHAT_SCHEMA))
BGM_CHAT_SCHEMA["properties"]["ops"]["items"] = {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["from", "style", "tempo", "key", "new_melody", "replay", "title"]},
    "sec": {"type": "number"}, "style": {"type": "string"}, "bpm": {"type": "integer"}, "key": {"type": "string", "enum": BGM_KEYS},
    "scale": {"type": "string", "enum": ["major", "minor"]}, "title": {"type": "string"}}, "required": ["type"], "additionalProperties": False}


def bgm_problems(meta, ops):
    """BGM の修正の操作の誤り（日本語の文の一覧）。なければ空"""
    by, bad = {o.get("type"): o for o in ops}, []
    kinds = set(by) - {"title"}
    if len(by) != len(ops):
        bad.append("同じ種類の操作が 2 つあります")
    if kinds - {"from", "style", "tempo", "key", "new_melody", "replay"}:
        bad.append("BGM では使えない操作です")
    if "from" in by:
        sec, end = by["from"].get("sec"), len(meta.get("tokens") or []) / 25
        if not end:
            bad.append("この曲は、途中から作り直すためのデータ（演奏データ）を残す前に作ったので、途中からの作り直しはできません。曲全体の作り直しはできます")
        elif not isinstance(sec, (int, float)) or not 5 <= sec <= end - 10:
            bad.append(f"作り直しを始める所は、0:05 から {int(end - 10) // 60}:{int(end - 10) % 60:02d} の間にしてください")
        if kinds & {"tempo", "key", "new_melody", "replay"}:
            bad.append("途中からの作り直しでは、キー・速さ・メロディは変えられません")
    if "replay" in by and kinds != {"replay"}:
        bad.append("「別の演奏にする」は、ほかの操作と一緒に使えません")
    if "style" in by and not orders.has(by["style"].get("style") or "", "instrumental"):
        bad.append("曲調の指示に instrumental が入っていません")
    if "tempo" in by and not 60 <= (by["tempo"].get("bpm") or 0) <= 200:
        bad.append("BPM は 60〜200 にしてください")
    if "key" in by and by["key"].get("key") not in BGM_KEYS:
        bad.append("キーが分かりません")
    return bad


def bgm_chat(meta, sections, history, message, dev="", running=False, has_proposal=False, proposals=(), since=()):
    """できた BGM の修正の相談。引数と返り値は chat と同じ"""
    t = lambda x: f"{int(x) // 60}:{int(x) % 60:02d}"
    info = f"""

今の曲:
- タイトル: {meta.get('title') or '（なし）'}
- キー: {meta.get('key')} {meta.get('scale', 'major')} / BPM: {meta.get('bpm')} / 長さ: {t(meta.get('length') or 0)}
- 曲調の指示: {meta.get('style')}
- 最初の依頼: {meta.get('description') or '（なし）'}
- 楽譜の区切り（時間は目安。実際の音は数秒ずれることがある）: {"、".join(f"{name} {t(a)}〜{t(b)}" for _i, name, _o, a, b, *_ in sections)}
- 途中からの作り直し（from）: {"使える" if meta.get("tokens") else "使えない（途中から作り直すためのデータを残す前に作った曲のため）。途中だけ直したいと言われたら、そう伝えて、曲全体の作り直しを案内する"}"""
    talk = "\n".join(("ユーザー: " if h["role"] == "user" else "あなた: ") + h["text"] for h in history)
    prompt = f"これまでの会話:\n{talk or '（なし）'}\n\nユーザーの新しい発言: {message}" + now_text(running)
    dev = dev if dev and dev_enabled() else ""
    cond, back = conditions.fold(proposals)
    said = [*since, message]
    prompt = conditions.text(cond).strip() + "\n\n" + prompt
    system, note = BGM_CHAT_SYSTEM + conditions.RULES + DEV_NOTES.get(dev, "") + capabilities_text() + (RECORD_NOTE if write_enabled() else "") + info, ""
    for k in range(ORDER_RETRY + 1):
        out, writer = ask_json(system, prompt + note, chat_schema(BGM_CHAT_SCHEMA, dev), timeout=300, dev=dev)
        for key, v in (("reply_ja", ""), ("ops", []), ("ready", False), ("details", []), ("go", False), ("instructions_ja", "")):
            out.setdefault(key, v)
        for o in out["ops"]:
            if o.get("type") == "style" and o.get("style"):   # 新しく作るときと同じく、歌なしの言葉を必ず入れる
                o["style"] = ", ".join([o["style"].strip().rstrip(".,")] + [w for w in NO_VOICE if not orders.has(o["style"], w)])
        b2 = []
        if out["ops"] or out["details"] or out.get("released"):
            out, b2 = conditions.apply(cond, out, said)
        bad = bgm_problems(meta, out["ops"])
        if out["go"] and not out["ops"] and not has_proposal:
            bad.append("go が true なのに、始める内容がありません（まだ提案を出していません）。会話で決まっている内容から ops・details・instructions_ja を全部書き、ready と go を true にする。内容が決まっていなければ go を false にして聞き返す")
        if not bad and (not b2 or k == ORDER_RETRY):
            if b2:
                out["app_notes"] = ["根拠になるご発言を確かめられなかった変更は、反映していません（決まっている条件のままです）"]
            return finish(meta, out, cond, back, "", writer)
        bad += b2
        note = "\n\n前のあなたの返事の ops には、次の誤りがありました。直して返事を書き直してください:\n" + "\n".join("- " + b for b in bad)
    raise ClaudeError("修正の内容を決められませんでした: " + "／".join(bad))


TITLE_SYSTEM = """あなたは日本語ロックの作詞家です。渡された歌詞の曲に、タイトルを 1 つ付けます。
- 歌詞のテーマやサビの言葉をもとに、短く（目安 2〜12 文字）。英語のフレーズが中心の曲なら英語でもよい
- 既存の有名な曲と同じタイトルは避ける。かぎかっこや記号で囲まない"""
TITLE_SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"], "additionalProperties": False}


def title(lyrics, style=""):
    """(タイトル, 付けた AI の名前)"""
    out, writer = ask_json(TITLE_SYSTEM, f"曲調: {style or '（なし）'}\n\n歌詞:\n{lyrics[:4000]}", TITLE_SCHEMA, timeout=180, effort="low")
    t = str(out.get("title", "")).strip().strip("「」『』\"'【】[]")
    if not t:
        raise ClaudeError("タイトルが返ってきませんでした")
    return t[:40], writer


# ---------------- 見出しのない歌詞に、見出しを付ける ----------------
HEADINGS_SYSTEM = """あなたは日本語ロックの作詞家です。見出しのない歌詞を読んで、曲の構成の見出しを付けます。
- 使える見出し: [Intro] [Verse 1] [Verse 2] [Verse 3] [Pre-Chorus] [Chorus] [Bridge] [Outro]
- 歌詞の言葉は一字も変えない・足さない・消さない・並べ替えない。見出しの行を足すだけ
- 曲の最初に [Intro]、最後に [Outro] を、歌詞のない見出しだけの行として置く
- 同じ言葉の繰り返しで、曲の中心になる部分を [Chorus] にする。サビの直前で盛り上げにつなぐ短い部分は [Pre-Chorus]、
  1番・2番の歌い出しの部分は [Verse 1] [Verse 2]、終盤に1回だけ出る雰囲気の違う部分は [Bridge]
- 空行で区切られたまとまりは、ふつう 1 つの部分。見出しの前には空行を入れる
- lyrics には、見出しを足した歌詞の全文を入れる"""
HEADINGS_SCHEMA = {"type": "object", "properties": {"lyrics": {"type": "string"}}, "required": ["lyrics"], "additionalProperties": False}
_TAG_LINE = r"^\s*\[[^\]]*\]\s*$"


READINGS_SYSTEM = """あなたは日本語の歌詞の読み方を答えます。渡された言葉（歌詞の中で、辞書で読めなかったもの）それぞれの読みを、ひらがなで答えてください。
歌詞の文脈も渡すので、その歌詞で歌うときの自然な読みにしてください。説明は不要です。
英語の言葉は、日本の歌手がその歌詞を歌うときの発音を、ひらがなで答えてください（例: All → おーる、Spotlight → すぽっとらいと、Fight → ふぁいと）。"""
READINGS_SCHEMA = {"type": "object", "properties": {"readings": {"type": "array", "items": {
    "type": "object", "properties": {"word": {"type": "string"}, "kana": {"type": "string"}}, "required": ["word", "kana"]}}},
    "required": ["readings"]}


def readings(words, lyrics):
    """辞書で読めない言葉の読み {言葉: ひらがな}。2026-11-15: 読みがないと、歌詞の時間合わせで、その言葉の場所が決まらないため"""
    prompt = "読めなかった言葉: " + "、".join(words) + "\n\n歌詞:\n" + lyrics[:4000]
    out, _ = ask_json(READINGS_SYSTEM, prompt, READINGS_SCHEMA, timeout=120, effort="low")
    got = {}
    for r in out.get("readings", []):
        w, k = str(r.get("word", "")), re.sub(r"[^ぁ-ゖー]", "", str(r.get("kana", "")))
        if w in words and k:
            got[w] = k
    return got


def words_only(lyrics):
    """見出しの行と空白を除いた、歌詞の言葉だけ（言葉が変わっていないかの確認用）"""
    import re
    return "".join(l.strip() for l in lyrics.splitlines() if l.strip() and not re.match(_TAG_LINE, l))


def has_headings(lyrics):
    import re
    return any(re.match(_TAG_LINE, l) for l in lyrics.splitlines())


def add_headings(lyrics):
    """(見出しを足した歌詞, 付けた AI の名前)。言葉が 1 文字でも変わっていたら ClaudeError"""
    out, writer = ask_json(HEADINGS_SYSTEM, "歌詞:\n" + lyrics, HEADINGS_SCHEMA, timeout=300)
    new = str(out.get("lyrics", "")).strip() + "\n"
    if words_only(new) != words_only(lyrics):
        raise ClaudeError("見出しを付けた歌詞で、言葉が変わっていました")
    if not has_headings(new):
        raise ClaudeError("見出しが付いていませんでした")
    return new, writer



# ---------------- アプリを直す（アプリの Claude が、このフォルダのソースコードを読んで直す） ----------------
# 使うかどうかは、設定の「AI による書き換え」（app/dev_mode.json の enabled）で決まる。OFF なら、ソースコードを読む道具も渡さない。
# ON でも、書き換える道具を渡すのは、画面で「はい」を押したあとの 1 回だけ
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV_FILE = store.place("settings", "dev_mode.json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_mode.json"))
DEV_TOOLS = "Read Edit Write Glob Grep Bash"
DEV_READ_TOOLS = "Read,Glob,Grep"


def write_enabled():
    """設定の「AI による書き換え」。アプリのプログラムと、試した結果の記録（trial_log.py）の両方に効く。初めは OFF（2026-12-28 ユーザー）"""
    try:
        return json.load(open(DEV_FILE)).get("enabled") is True
    except Exception:  # noqa: BLE001
        return False


def set_write(on):
    with open(DEV_FILE + ".tmp", "w") as f:
        json.dump({"enabled": bool(on), "説明": "設定の「AI による書き換え」。true のときだけ、画面で「はい」を押した書き換え（アプリのプログラム・試した結果の記録）をする"}, f, ensure_ascii=False)
    os.replace(DEV_FILE + ".tmp", DEV_FILE)


def dev_enabled():
    """アプリを直せるか。ソースコードを直すのは Claude だけ（ChatGPT・Gemini を選んでいる間は使わない）"""
    import ai_choice
    if ai_choice.current() != "claude" or store.ROOT:   # サーバーに置いたときは、プログラムを直せない（直しても、起動し直すと消える）
        return False
    return write_enabled()
