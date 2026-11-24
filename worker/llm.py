"""YuE2 の仲介役（無料の言語モデル Qwen を Kaggle の GPU で動かす。お金はかからない）

- write_lyrics : 曲の説明に合わせて歌詞を書く（日本語に英語を混ぜ、韻を踏む）
- write_style  : 曲の説明を、YuE2 に渡す英語の曲調の指示に直す
- parse_edit   : 「サビをもっと低く」などの修正の指示を読んで、何をどう変えるかを JSON で返す
                 （楽譜そのものは書き換えさせない。書き換えは abc_edit.py が決まった手順で行う）
"""
import gc
import json
import re

# 2026-11-13 の比較（Kaggle T4）: 4B は歌詞が4回中2回しか条件を満たさず、文の意味も崩れがちだった。
# 14B（4bit で読み込む）は2回とも1回目で合格し、日本語も自然だった。読み込みに約4分かかるが 14B を使う
MODEL = "Qwen/Qwen3-14B"
FOUR_BIT = True
TAG = re.compile(r"^\s*\[[^\]]*\]\s*$")
SECTION_ORDER = "[Intro] [Verse 1] [Pre-Chorus] [Chorus] [Verse 2] [Pre-Chorus] [Chorus] [Bridge] [Chorus] [Outro]"
_tok = _model = None
_name = None


def load(model=MODEL, four_bit=FOUR_BIT):
    global _tok, _model, _name
    if _model is not None and _name == model:
        return
    unload()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snapshot_download(model)
    _tok = AutoTokenizer.from_pretrained(path)
    kw = dict(torch_dtype=torch.float16, device_map="cuda")
    p = torch.cuda.get_device_properties(0)
    if p.major >= 8 and p.total_memory >= 40 * 1024 ** 3:
        # メモリが大きい GPU（L40S・A100 など）では、縮めずにそのまま（bf16）読み込む
        four_bit, kw["torch_dtype"] = False, torch.bfloat16
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_quant_type="nf4")
    _model = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
    _name = model


def unload():
    """曲を作る前に GPU のメモリを空ける"""
    global _tok, _model, _name
    _tok = _model = _name = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def ask(system, user, max_new_tokens=900, temperature=0.7):
    import torch
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        ids = _tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    except TypeError:
        ids = _tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    ids = ids.to("cuda")
    with torch.no_grad():
        g = _model.generate(ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                            temperature=max(temperature, 0.01), top_p=0.9)
    text = _tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# ---------------- 歌詞 ----------------
LYRICS_PROMPT = """次の説明に合う曲の歌詞を書いてください。

曲の説明: {text}

条件:
- 見出しは次の順番で、英語のまま使う: {order}
- [Intro] と [Outro] には歌詞を書かない（見出しだけにする）
- 日本語を中心に、英語のフレーズ（アルファベットで書く）を混ぜる。カタカナ英語にはしない
- 行の終わりの母音や響きをそろえて、韻を踏む。英語のフレーズ同士でも韻を踏む
- 早口の曲なら、Verse は1行に言葉を多めに詰める
- 説明でテーマの指定がなければ、勝負事や人生など、スケールの大きいテーマにする
- 説明で一人称の指定がなければ、一人称は「俺」
- ことわざのもじりなどの言葉遊びは入れない
- 既存の曲の歌詞を使わない
- 歌詞だけを出力する。タイトルや説明は書かない"""


def _clean_lyrics(text):
    lines, skip = [], False
    for l in text.splitlines():
        if TAG.match(l):
            skip = bool(re.match(r"^\s*\[(intro|outro)", l, re.I))
            lines.append(l.strip())
        elif not skip:
            lines.append(l.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def check_lyrics(lyrics):
    """(合格か, 理由)。確かめられるのは文字と形まで。意味や韻の出来までは確かめられない"""
    text = (lyrics or "").strip()
    lines = text.splitlines()
    tags = [l for l in lines if TAG.match(l)]
    body = "".join(l for l in lines if not TAG.match(l))
    jp = sum(1 for ch in body if 0x3040 <= ord(ch) <= 0x30FF or 0x4E00 <= ord(ch) <= 0x9FFF or ch in "々")
    latin = sum(1 for ch in body if ch.isascii() and ch.isalpha())
    other = sum(1 for ch in body if ord(ch) > 0x7F and ch.isalpha() and not (0x3040 <= ord(ch) <= 0x30FF or 0x4E00 <= ord(ch) <= 0x9FFF or ch in "々"))
    if jp < 120:
        return False, f"日本語の文字が少ない（{jp}文字）"
    if latin < 20:
        return False, "英語のフレーズがほとんどない"
    if latin > (jp + latin) * 0.6:
        return False, "英語が多すぎる"
    if other > 2:
        return False, "外国の文字が混ざっている"
    if not any(re.search(r"chorus", t, re.I) for t in tags) or not any(re.search(r"verse", t, re.I) for t in tags):
        return False, "[Verse] や [Chorus] の見出しがない"
    return True, "OK"


def write_lyrics(text, tries=4):
    reasons = []
    for n in range(1, tries + 1):
        lyr = _clean_lyrics(ask("あなたはプロの作詞家です。", LYRICS_PROMPT.format(text=text, order=SECTION_ORDER), 1000, 0.8))
        ok, why = check_lyrics(lyr)
        if ok:
            return lyr, n, reasons
        reasons.append(why)
    return None, tries, reasons


# ---------------- 曲調の指示 ----------------
STYLE_PROMPT = """Rewrite the user's description of a song as a style prompt for the AI music generator YuE2.

User's description (may be Japanese): {text}

Rules:
- One line of comma-separated English phrases, 20 to 45 words.
- Cover: genre, instruments and how they are played, drums and groove, vocal gender, range and timbre, singing style, mood.
- Keep everything the user asked for. Do not add things the user did not ask for (e.g. no heavy distortion unless asked).
- Fast singing (e.g. 早口) means fast-paced singing with dense lyrics, not rap, unless rap is asked.
- Always mention: Japanese lyrics mixed with English phrases.
- Do not include BPM, tempo numbers, key or scale.
- Output only the style line."""


def write_style(text):
    out = ask("You are an expert music producer.", STYLE_PROMPT.format(text=text), 160, 0.3)
    out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
    return out or text


# ---------------- 修正の指示 ----------------
EDIT_PROMPT = """You turn a user's request to change a generated song into edit operations. Do not write music yourself.

The song:
- Key: {key}   Tempo: {bpm} BPM
- Style prompt: {style}
- Sections (index: name, which occurrence, start-end seconds, vocal range):
{sections}
- Lyrics:
{lyrics}

The user's request (may be Japanese): {request}

Output JSON only: {{"ops": [...], "summary_ja": "<what will change, one short natural Japanese sentence ending with します or します。, e.g. 「2番のサビのメロディを少し低くします。」>"}}
Available operations:
- {{"type": "rewrite", "sections": [indexes], "direction": "up|down|none"}}  have the composer write a NEW vocal melody for those sections
  only (other sections stay). Use this for making a section higher/lower or changing its melody. up = higher, down = lower,
  none = keep the reference/current height. "サビ" = chorus, "Aメロ" = verse, "Bメロ" = pre-chorus, "Cメロ"/"大サビ前" = bridge.
  If the user names an occurrence, include ONLY that one: "1番のサビ" = chorus #1, "2番のサビ" = chorus #2,
  "最後のサビ"/"ラスサビ" = the last chorus. Only when no occurrence is named, include every occurrence.
- {{"type": "melody", "sections": [indexes], "steps": 7 or -7}}  move those sections exactly one octave (only for octave requests).
- {{"type": "notes", "changes": [{{"section": index, "index": note number in that section (0 = first, -1 = last), "note": "Eb3"}}]}}
  change only the pitch of the given notes of the current melody. Any note can be set (first, middle or last).
  For rewrite, "pin": [{{"section": index, "where": "first|last", "note": "Eb3"}}] fixes the first/last note of the new melody.
- {{"type": "entry", "changes": [{{"section": index, "beat": "on|off"}}]}}  move where the singing of that section starts: on = on the beat, off = half a beat later
  (keeps the current melody). For rewrite, "beat": [{{"section": index, "beat": "on|off"}}] sets the entry of the new melody.
  For rewrite, "speed": [{{"section": index, "match": other index (optional), "factor": number (optional), "reference": true/false}}] sets the target singing speed
  (notes per second) = base x factor; base = that other section now, or the reference song's section (reference true), or this section now. factor > 1 faster, < 1 slower.
- {{"type": "key", "key": "<e.g. Ab major, E minor>"}}  change the key of the whole song (all notes move together).
  ONLY when the user explicitly mentions the key (キー). For "lower/higher overall" without saying melody or key, use new_melody with range part all (semitones -2 or 2)
  (this path cannot ask back, and the key is the user's absolute condition).
- {{"type": "tempo", "bpm": N}}  change the tempo of the whole song.
- {{"type": "style", "style": "<full new English style prompt>", "sections": [indexes]}}  change the sound, instruments, voice character or mood.
  With "sections", only those sections get the new style (the song is rendered again and only those sections are spliced into the original). Without it, the whole song.
  "Where" (sections) and "what" (op type) are independent: any op with sections changes only those sections, including sections without vocals (intro, interlude, outro).
  rewrite of a section without vocals rewrites its instrument melody and chords.
  Start from the current style prompt and change only what the user asked. Keep the words consistent:
  e.g. for a female voice, remove male-only words such as "baritone" and describe a female range instead.
- {{"type": "lyrics", "lyrics": "<the FULL new lyrics of the whole song, every section, not only the changed part>"}}  change words. Keep every section tag, the number of lines in each section
  and roughly the same number of syllables per line, so the words still fit the same melody. Change only what the user asked.
- {{"type": "new_melody"}}  the user wants a different melody for the whole song. If the song has a reference song, the new melody is
  automatically fitted to the reference song's vocal height per section.
- {{"type": "range", "part": "chorus|verse|pre-chorus|bridge|all", "semitones": N}}  only together with new_melody: fit to the
  reference height raised (N>0) or lowered (N<0) by N semitones, e.g. "サビはもう少し高くていい" -> part chorus, semitones 2.
- {{"type": "range", "free": true}}  only when the user says the height does not need to match the reference song.
- {{"type": "unsupported", "reason_ja": "<why, polite Japanese>"}}  if no operation can do it.
Use as few operations as possible."""


def _sections_text(secs):
    def nm(p):
        if p is None:
            return "-"
        return "CDEFGAB"[[0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6][p % 12]] + ("#" if p % 12 in (1, 3, 6, 8, 10) else "") + str(p // 12 - 1)
    return "\n".join(f"  {i}: {name} #{occ}, {a:.0f}-{b:.0f}s, vocal {nm(lo)}-{nm(hi)}" for i, name, occ, a, b, lo, hi in secs)


def parse_edit(request, key, bpm, style, lyrics, secs, tries=3):
    """(ops, 説明) を返す。JSON として読めなければ作り直す"""
    prompt = EDIT_PROMPT.format(key=key, bpm=bpm, style=style, sections=_sections_text(secs), lyrics=lyrics, request=request)
    last = ""
    for _ in range(tries):
        out = ask("You are a precise assistant that outputs JSON only.", prompt, 1400, 0.2)
        last = out
        m = re.search(r"\{.*\}", out, re.S)
        if not m:
            continue
        try:
            data = json.loads(m.group(0))
        except Exception:
            continue
        ops = data.get("ops")
        if isinstance(ops, list) and ops and all(isinstance(o, dict) and "type" in o for o in ops):
            return ops, data.get("summary_ja", "")
    return [{"type": "unsupported", "reason_ja": "修正の指示を読み取れませんでした"}], last[:200]
