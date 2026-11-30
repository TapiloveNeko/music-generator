"""Google Flow Music（flowmusic.app）を、アプリ専用の Chrome で操作する部品

Flow Music には公式の API がないため、アプリが専用の Chrome（app/_flow_profile）を開き、画面を操作して曲を作らせ、
できた曲を MP3 で落とす。ログインは最初の 1 回だけユーザーがその Chrome で行う（ログインは残る）。
2026-11-30: 画面の作り（Compose の Lyrics・Sound description・Generate、曲ごとの More options → Download → MP3、
会話の Ask Producer...）を確かめて作った。Flow Music が画面を変えると、ここを直す必要がある。
"""
import asyncio
import glob
import os
import re
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE = os.path.join(ROOT, "app", "_flow_profile")
PORT = 9333
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SITE = "https://www.flowmusic.app"


class FlowError(Exception):
    pass


def chrome_alive():
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}/json/version", timeout=3).read()
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_chrome():
    """専用の Chrome が開いていなければ開く（普通の Chrome として開き、外から操作口につなぐ。
    自動操作用の起動のしかただと Google のログインが止められることがあるため）"""
    if chrome_alive():
        return
    os.makedirs(PROFILE, exist_ok=True)
    subprocess.Popen([CHROME, f"--user-data-dir={PROFILE}", f"--remote-debugging-port={PORT}",
                      "--no-first-run", "--no-default-browser-check", SITE],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(30):
        time.sleep(1)
        if chrome_alive():
            return
    raise FlowError("Flow Music 用の Chrome を開けませんでした")


async def _connect(p):
    ensure_chrome()
    b = await p.chromium.connect_over_cdp(f"http://localhost:{PORT}")
    return b, b.contexts[0]


async def _check_login(pg):
    if "accounts.google.com" in pg.url or await pg.get_by_role("button", name="Toggle compose panel").count() == 0 \
            and await pg.get_by_role("button", name="Compose").count() == 0:
        raise FlowError("Flow Music にログインしていません。アプリが開いた Chrome の窓で Google にログインしてから、もう一度作ってください")


async def _hide_cookie_bar(pg):
    """Cookie の同意の帯がボタンの上に重なって押せないので、帯を見えなくする（同意する・しないは押さない。選ぶのはユーザー）"""
    await pg.evaluate("() => document.querySelectorAll('.glue-cookie-notification-bar').forEach(e => e.style.display = 'none')")


async def _cards(pg):
    """会話の中の曲の一覧（上から順）。[{name, done}]。作り終わった曲には「15 秒の動画を作る」ボタンが出るので、その数で数える"""
    return await pg.evaluate("""() => {
        const root = document.querySelector('main') || document;   // 画面下の再生欄にも同じボタンがあるので、会話の欄の中だけを数える
        const names = [...root.querySelectorAll('button[aria-label^="More options for "]')].map(b => b.getAttribute('aria-label').slice(17));
        const done = root.querySelectorAll('button[aria-label^="Make a 15s Shorts video for"]').length;
        return names.map((name, i) => ({name, done: i < done}));
    }""")


async def _wait_new(pg, before, want, timeout=900, log=print):
    """曲が before 個から want 個以上に増えて、全部作り終わるまで待つ"""
    t0 = time.time()
    last = None
    _wait_new._last_note = None
    while time.time() - t0 < timeout:
        await pg.wait_for_timeout(3000)
        c = await _cards(pg)
        s = (len(c), sum(x["done"] for x in c))
        if s != last:
            log(f"Flow Music の曲: {s[0]} 個（作り終わり {s[1]} 個）")
            last = s
        if len(c) == before and not getattr(_wait_new, "_last_note", None) and time.time() - t0 > 90:
            # Generate を押しても 90 秒たって曲も知らせも出ない（11/30: 2 回あった。無料の回数が残っていないのかは、画面に出ないので分からない）
            raise FlowError("Flow Music が作り始めませんでした（Generate を押しても 90 秒たって何も出ませんでした）。"
                            "無料の回数が残っていない可能性があります（Flow Music の画面に残りの数が出ないため、確かめられません）")
        if len(c) >= want and all(x["done"] for x in c[before:]):
            await pg.wait_for_timeout(3000)
            return len(c)
        # Flow Music が出した知らせ（右下などに出る短い文）を、そのまま拾う
        note = await pg.evaluate("""() => [...document.querySelectorAll('[role=alert],[role=status],[data-sonner-toast],[aria-live]')]
            .map(e => e.innerText.trim()).filter(t => t && t.length < 400).join(' / ')""")
        if note and note != getattr(_wait_new, "_last_note", None):
            log("Flow Music の知らせ:", note)
            _wait_new._last_note = note
        if note and re.search(r"credit|limit|quota|wrong|try again|error|上限|クレジット|エラー", note, re.I):
            raise FlowError("Flow Music が曲を作れませんでした。Flow Music の知らせ: " + note)
    raise FlowError(f"Flow Music で {timeout // 60} 分待っても曲ができませんでした")


async def _download(pg, cdp, index, out_dir, name):
    """上から index 番目（0 始まり）の曲を MP3 で落として、out_dir/name.mp3 に置く"""
    out_dir = os.path.abspath(out_dir)   # Chrome に渡す保存先は絶対パスでないと保存されない
    tmp = os.path.join(out_dir, "_dl")
    os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(tmp + "/*"):
        os.remove(f)
    await cdp.send("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": tmp, "eventsEnabled": True})
    await _hide_cookie_bar(pg)
    btn = pg.locator('main button[aria-label^="More options for "]').nth(index)
    await btn.scroll_into_view_if_needed()
    await btn.click()
    await pg.wait_for_timeout(800)
    await pg.get_by_role("menuitem", name="Download", exact=True).click()
    await pg.wait_for_timeout(1000)
    ok = await pg.evaluate("() => { const m = [...document.querySelectorAll('[role=menuitem]')].find(e => e.innerText.trim() === 'MP3'); if (!m) return false; m.click(); return true }")
    if not ok:
        await pg.keyboard.press("Escape")
        raise FlowError("Flow Music のダウンロードの項目（MP3）が見つかりませんでした")
    for _ in range(120):
        await pg.wait_for_timeout(1000)
        got = [f for f in glob.glob(tmp + "/*") if not f.endswith(".crdownload")]
        if got:
            dst = os.path.join(out_dir, name + ".mp3")
            os.replace(got[0], dst)
            await pg.keyboard.press("Escape")
            return dst
    await pg.keyboard.press("Escape")
    raise FlowError("Flow Music から曲を落とせませんでした（2 分待っても届かない）")


async def _generate(sound, lyrics, out_dir, prefix, session=None, log=print):
    """Compose に曲調（sound）と歌詞を入れて Generate を 1 回押し、できた曲（ふつう 2 曲）を落とす。
    session を渡すとその会話の中で作る。返り値: (会話の URL, [mp3 のパス])"""
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b, ctx = await _connect(p)
        cdp = await b.new_browser_cdp_session()
        pg = await ctx.new_page()
        try:
            await pg.goto(session or f"{SITE}/session")
            await pg.wait_for_timeout(5000)
            await _check_login(pg)
            await _hide_cookie_bar(pg)
            # Compose の欄は閉じていても画面の中に残っているので、見えているかで開いているかを判断する
            if not await pg.get_by_role("textbox", name="Sound description").is_visible():
                await pg.get_by_role("button", name="Toggle compose panel").click()
                await pg.wait_for_timeout(1500)
            before = len(await _cards(pg))
            await pg.get_by_role("textbox", name="Lyrics").fill(lyrics or "")
            await pg.get_by_role("textbox", name="Sound description").fill(sound)
            await pg.get_by_role("button", name="Generate", exact=True).click()
            log("Flow Music で作っています")
            await pg.wait_for_timeout(5000)
            n = await _wait_new(pg, before, before + 1, log=log)
            paths = []
            for i in range(before, n):
                paths.append(await _download(pg, cdp, i, out_dir, f"{prefix}_{i - before + 1}"))
            return pg.url, paths
        finally:
            await pg.close()


async def _ask(session, message, out_dir, prefix, log=print):
    """会話（Ask Producer...）に直しの頼みを送り、作り直された曲を落とす。返り値: (返事の文, [mp3 のパス])"""
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b, ctx = await _connect(p)
        cdp = await b.new_browser_cdp_session()
        pg = await ctx.new_page()
        try:
            await pg.goto(session)
            await pg.wait_for_timeout(5000)
            await _check_login(pg)
            await _hide_cookie_bar(pg)
            before = len(await _cards(pg))
            box = pg.get_by_role("textbox", name="Ask Producer...")
            await box.fill(message)
            await pg.get_by_role("button", name="Send message").click()
            log("Flow Music に直しを頼みました")
            n = await _wait_new(pg, before, before + 1, log=log)
            paths = []
            for i in range(before, n):
                paths.append(await _download(pg, cdp, i, out_dir, f"{prefix}_{i - before + 1}"))
            reply = await pg.evaluate("() => { const t = document.querySelector('main')?.innerText || ''; return t.slice(-1500) }")
            return reply, paths
        finally:
            await pg.close()


def generate(sound, lyrics, out_dir, prefix, session=None, log=print):
    return asyncio.run(_generate(sound, lyrics, out_dir, prefix, session, log))


def ask(session, message, out_dir, prefix, log=print):
    return asyncio.run(_ask(session, message, out_dir, prefix, log))
