"""曲の音声と歌詞の時間（lyric_timing）から、歌詞が光る動画（mp4）を作る。
画面の歌詞の欄と同じ考え方: 今の行を大きく、歌われた言葉を白く光らせ、まだの言葉は暗く。見出し（[サビ] など）は金色。
歌詞の列は中央配置・左揃え（最大の幅を超える行は折り返す）で、行が変わるときは上へスライドする。イントロの間は曲のタイトルを真ん中に大きく出し、歌詞が流れ始めたら上の真ん中に太字で出し続ける。
背景は画面と同じ色（#16213e）に、ピンクと青の光がゆっくり回る。
動画を作るのは「動画でダウンロード」を押したときだけ（曲を作るときには作らない）。

使い方: render(audio_path, lyric_timing, title, out_path, progress=callback(0〜1))
"""
import math
import os
import re
import subprocess
import unicodedata

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
BG = (22, 33, 62)
DIM = (255, 255, 255, 77)       # まだ歌われていない言葉（画面と同じ 30%）
NOW_DIM = (255, 255, 255, 128)  # 今の行の、まだ歌われていない言葉（画面と同じ 50%）
SUNG = (255, 255, 255, 255)
GOLD = (255, 201, 77, 255)
TAG_DIM = (255, 255, 255, 102)


def _font_path(weight):
    noto = f"/usr/share/fonts/opentype/noto/NotoSansCJK-{'Bold' if weight == 'W6' else 'Regular'}.ttc"   # サーバー（Linux）には ヒラギノ がない
    if os.path.exists(noto):
        return noto   # 1 番目の書体が日本語用
    d = "/System/Library/Fonts"
    for f in os.listdir(d):
        if unicodedata.normalize("NFC", f) == f"ヒラギノ角ゴシック {weight}.ttc":
            return os.path.join(d, f)
    raise RuntimeError("日本語のフォント（ヒラギノ角ゴシック）が見つかりません")


def tag_ja(tag):
    """[Verse 2] → [2番のAメロ]、[Chorus 3] → [3回目のサビ]、番号がなければ [サビ]（画面の見出しと同じ）"""
    name = re.sub(r"^\s*\[|\]\s*$", "", str(tag)).strip()
    m = re.match(r"^([A-Za-z][A-Za-z\s_-]*?)[\s_-]*(\d+)?$", name)
    if not m:
        return str(tag).strip()
    ja = {"intro": "イントロ", "verse": "Aメロ", "pre-chorus": "Bメロ", "prechorus": "Bメロ", "chorus": "サビ",
          "bridge": "Cメロ", "interlude": "間奏", "instrumental": "間奏", "outro": "アウトロ"}.get(re.sub(r"[\s_]+", "-", m.group(1).lower()))
    if not ja:
        return str(tag).strip()
    if m.group(2):
        ja = f"{m.group(2)}番のAメロ" if ja == "Aメロ" else f"{m.group(2)}回目の{ja}"
    return f"[{ja}]"


def _lines(timing):
    """[(見出し or None, 始まり, [(時間, 文字), ...])]。見出しは、その見出しの最初の行に付ける"""
    out, tag = [], None
    for ln in timing or []:
        units = [(float(u["t"]), u["text"]) for u in ln.get("units", []) if u.get("text")]
        if not units:
            if ln.get("tag"):
                tag = tag_ja(ln["tag"])
            continue
        out.append({"tag": tag, "start": units[0][0], "units": units})
        tag = None
    return out


def _light(color, size):
    """ぼかした丸い光（画面の blur-3xl・opacity .5 に近いもの）"""
    pad = size
    im = Image.new("RGBA", (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([pad, pad, pad + size, pad + size], fill=color + (110,))
    return im.filter(ImageFilter.GaussianBlur(size * 0.35))


def _duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


SLIDE = 0.4          # 次の行へ上にスライドする時間（秒）
BIG, SMALL = 64, 44  # 今の行 / ほかの行の文字の大きさ
ROW = 92             # 行の間隔
WRAP_ROW = 80        # 折り返した行の、段と段の間隔
TAG_ROW = 84         # 見出し（[サビ] など）の行の高さ
TAG_GAP = 30         # 見出しと、その下の歌詞の間の余白
COLW = 1200          # 歌詞の列の最大の幅（これを超える行は折り返す）。列は画面の真ん中に置き、左端でそろえる
TITLE_FADE = 1.0     # イントロのタイトルが上へ動いて歌詞が出てくるまでの時間（秒）
TITLE_BIG, TITLE_TOP, TITLE_Y = 88, 84, 180  # タイトルの大きさ（イントロ / 歌詞が流れている間）と、歌詞が流れている間の位置（上からの高さ）
TITLE_AREA = 230     # 歌詞が流れている間のタイトルの領域（画面の上からここまでは、歌詞を何も描かない）


def _edge(y):
    """画面の上と下の端に近い歌詞は薄くする（上のタイトルに重ならないように）"""
    return max(0.0, min(1.0, (y - TITLE_AREA - 50) / 140, (H - 40 - y) / 160))


def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def render(audio_path, timing, title, out_path, progress=None):
    """歌詞は、画面の真ん中に置いた幅 COLW の列に、左端でそろえて並べる（中央配置・左揃え）。
    今の行が真ん中に来るように列全体が上へスライドし、今の行は大きく、歌われた言葉は白く光る。
    最初の行を歌い出すまで（イントロ）は、真ん中に曲のタイトルを出す"""
    lines = _lines(timing)
    if not lines:
        raise ValueError("歌詞の時間がないので、動画にできません")
    p6, p3 = _font_path("W6"), _font_path("W3")
    fonts = {}

    def font(path, size):
        k = (path, int(size))
        if k not in fonts:
            fonts[k] = ImageFont.truetype(path, int(size))
        return fonts[k]

    f_tag = font(p6, 34)
    dur = _duration(audio_path)
    n = int(dur * FPS) + 1
    base = Image.new("RGBA", (W, H), BG + (255,))
    pink, blue = _light((236, 72, 153), 520), _light((59, 130, 246), 520)
    meas = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    # 歌詞の列: 幅 COLW の列を画面の真ん中に置き、左端でそろえる（中央配置・左揃え）。
    # 列の幅に入らない行は、言葉の切れ目で折り返す（大きい文字のときの幅で折り返しを決め、行が小さくなっても同じ所で折る）
    left = (W - COLW) / 2
    texts = ["".join(t for _, t in ln["units"]) for ln in lines]
    rows_of = []   # 行ごとの [(最初の言葉の番号, 終わりの番号), ...]
    fb = font(p6, BIG)
    for ln in lines:
        rows, st, wsum = [], 0, 0.0
        for j, (_, t) in enumerate(ln["units"]):
            w = meas.textlength(t, font=fb)
            if j > st and wsum + w > COLW:
                rows.append((st, j)); st, wsum = j, 0.0
            wsum += w
        rows.append((st, len(ln["units"])))
        rows_of.append(rows)
    # 見出しの区切り: 行ごとに、どの見出し（Aメロ・サビなど）の中か。見出しは、その区切りを歌い終わるまで金色に光らせる
    sec_of, sec = [], -1
    for k, ln in enumerate(lines):
        if ln["tag"]:
            sec = k
        sec_of.append(sec)
    # 列の中での各行の位置（見出しの行も入れて上から積む。折り返した行は、その分だけ高くなる）
    ys, y = [], 0.0
    for k, ln in enumerate(lines):
        if ln["tag"]:
            y += TAG_ROW
        ys.append(y)
        y += ROW + (len(rows_of[k]) - 1) * WRAP_ROW

    def state(now):
        """(今の行, スライドの進み 0〜1)。歌い出す前は (-1, 0)"""
        cur = -1
        for k, ln in enumerate(lines):
            if ln["start"] <= now:
                cur = k
            else:
                break
        if cur < 0:
            return -1, 0.0
        return cur, _ease((now - lines[cur]["start"]) / SLIDE)

    def draw_lyrics(frame, now, alpha):
        cur, e = state(now)
        c = max(cur, 0)
        prev = c - 1
        # 列のずれ: 前の行の位置から今の行の位置へ、なめらかに動かす（今の行の 1 段目が真ん中に来る）
        off = ys[c] if cur < 0 or prev < 0 else ys[prev] + (ys[c] - ys[prev]) * e
        cy = H / 2 + 20 - off
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer)
        glow = None
        for k, ln in enumerate(lines):
            yy = cy + ys[k]
            if yy < -250 or yy > H + 150:
                continue
            big = (e if k == c and cur >= 0 else (1 - e) if k == prev and cur >= 0 else 0.0)
            size = SMALL + (BIG - SMALL) * big
            f = font(p6 if big > 0.5 else p3, size)
            sung = sum(1 for t, _ in ln["units"] if t <= now) if cur >= 0 and k <= c else 0
            dim_a = int((77 + (128 - 77) * big) * alpha)
            for r, (j0, j1) in enumerate(rows_of[k]):
                x, ry = left, yy + r * WRAP_ROW * size / BIG   # 折り返した段の間隔は、文字の大きさに合わせる
                edge = _edge(ry)
                for j in range(j0, j1):
                    t = ln["units"][j][1]
                    on = j < sung and k == c
                    a_ = int((255 if on else (110 if j < sung else dim_a)) * (alpha if not on else 1) * edge)
                    # 空白だけの言葉や、見えない（透明・画面の外の）文字は描かない。
                    # 2026-11-21: 画面の上の外で空白 1 文字を描くと、Pillow が "bad image size" で止まった
                    if not t.strip() or a_ <= 0 or ry < -10 or ry > H + 120:
                        x += meas.textlength(t, font=f)
                        continue
                    dr.text((x, ry), t, font=f, fill=(255, 255, 255, a_), anchor="ls")
                    if on:
                        if glow is None:
                            glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                        ImageDraw.Draw(glow).text((x, ry), t, font=f, fill=(255, 255, 255, 190), anchor="ls")
                    x += meas.textlength(t, font=f)
            if ln["tag"]:
                ty = yy - size - TAG_GAP   # 見出しは、その行の上に少し間を空けて
                # 今歌っている行がこの見出しの区切りの中なら、区切りを歌い終わるまで金色に光らせる
                gold = cur >= 0 and sec_of[c] == k
                col = (255, 201, 77, int(255 * alpha * _edge(ty))) if gold else (255, 255, 255, int(102 * alpha * _edge(ty)))
                if col[3] > 0 and -10 < ty < H + 80:
                    dr.text((left, ty), ln["tag"], font=f_tag, fill=col, anchor="ls")
                if gold and _edge(ty) > 0 and -10 < ty < H + 80:
                    if glow is None:
                        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    ImageDraw.Draw(glow).text((left, ty), ln["tag"], font=f_tag, fill=(255, 201, 77, int(170 * _edge(ty))), anchor="ls")
        # タイトルの領域（画面の上から TITLE_AREA まで）には、歌詞も見出しも光も、何も描かない
        clear = [0, 0, W, TITLE_AREA]
        if glow is not None:
            glow = glow.filter(ImageFilter.BoxBlur(8))
            ImageDraw.Draw(glow).rectangle(clear, fill=(0, 0, 0, 0))
            frame.alpha_composite(glow)
        ImageDraw.Draw(layer).rectangle(clear, fill=(0, 0, 0, 0))
        frame.alpha_composite(layer)

    first = lines[0]["start"]

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio_path, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", out_path]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            now = i / FPS
            frame = base.copy()
            # 画面と同じく、ピンクと青の光が真ん中のまわりを 5 秒で 1 回りする
            a = 2 * math.pi * (now / 5.0)
            r = W * 0.2
            for img, cx0, ph in ((pink, W / 2 - r, 0.0), (blue, W / 2 + r, math.pi)):
                x = cx0 + r * math.cos(a + ph) - img.width / 2
                y = H / 2 + r * math.sin(a + ph) - img.height / 2
                frame.paste(img, (int(x), int(y)), img)   # 画面の外にはみ出す位置でも置ける
            # イントロ: 真ん中に曲のタイトルを大きく出す。歌い出しの TITLE_FADE 秒前から、タイトルは小さくなりながら
            # 画面の上の真ん中へ動き、歌詞が流れている間はそこに太字で出し続ける。入れ替わりに歌詞が出てくる
            fade = _ease((now - (first - TITLE_FADE)) / TITLE_FADE) if first > 0 else 1.0
            if title:
                size = TITLE_BIG + (TITLE_TOP - TITLE_BIG) * fade
                ft = font(p6, size)
                ty = (H / 2 + 30) + (TITLE_Y - (H / 2 + 30)) * fade
                tw = meas.textlength(title, font=ft)
                ImageDraw.Draw(frame).text(((W - tw) / 2, ty), title, font=ft, fill=(255, 255, 255, int(255 - 40 * fade)), anchor="ls")
            if fade > 0:
                draw_lyrics(frame, now, fade)
            ff.stdin.write(frame.convert("RGB").tobytes())
            if progress and i % FPS == 0:
                progress(i / n)
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("動画の書き出し（ffmpeg）に失敗しました")
    except BaseException:
        ff.kill()
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    if progress:
        progress(1.0)
