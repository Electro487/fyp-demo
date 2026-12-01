// Browser test for the scroll intro (frontend/index.html): real scrolling and clicks
// in headless Chrome over the DevTools protocol. No npm packages needed (Node 22+).
//
// 1. cd frontend && npm run build && npx vite preview --port 4173 --strictPort
// 2. "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new
//      --remote-debugging-port=9333 --use-angle=swiftshader --enable-unsafe-swiftshader
//      --user-data-dir=%TEMP%\intro-test about:blank
// 3. node tools\test_intro_page.mjs <folder for screenshots>
//
// Click positions assume a 1280x800 window and the camera room G-R2.

const port = 9333;
const BASE = 'http://localhost:4173/';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const targets = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(targets.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', (m) => { const d = JSON.parse(m.data); if (pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } });
// Every call gives up after 3 s: an input event sent while the page navigates away
// (auto-open) never gets an answer.
const send = (method, params = {}) => Promise.race([
  new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); }),
  sleep(3000).then(() => ({ result: { result: {} }, timedOut: true })),
]);
const ev = async (expr) => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result.result.value;
const click = async (x, y) => { for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 }); };
const wheel = async (n, dy = 150) => {
  for (let i = 0; i < n; i++) {
    const r = await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 640, y: 400, deltaX: 0, deltaY: dy });
    if (r.timedOut) return;          // page is navigating away
    await sleep(40);
  }
};
const shot = async (name) => { const r = await send('Page.captureScreenshot'); (await import('node:fs')).writeFileSync(`${process.argv[2] || '.'}/${name}.png`, Buffer.from(r.result.data, 'base64')); };
const url = () => ev('location.href');
const stage = () => ev('document.body.dataset.stage');
const open = async (u) => { await send('Page.navigate', { url: u }); await sleep(2500); };
let fails = 0; const check = (name, ok, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${name} ${extra}`); if (!ok) fails++; };

await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });

// 1. Start.
await open(BASE + '?backend=https://example.test');
check('start stage = assembling', (await stage()) === 'assembling');
check('skip link keeps ?backend=', (await ev('document.getElementById("skip").getAttribute("href")')) === 'live.html?backend=https%3A%2F%2Fexample.test');
check('room button keeps ?backend=', (await ev('document.getElementById("open-room").getAttribute("href")')) === 'live.html?backend=https%3A%2F%2Fexample.test');

// 2. Clicking the building early jumps to the lit room, but does not open it.
await click(640, 400); await sleep(3500);
check('early click -> stage ready', (await stage()) === 'ready', `stage=${await stage()} scrollY=${await ev('scrollY')}`);
check('...and stays on the intro', (await url()).includes('/?backend='));
await shot('t_ready');

// 3. Clicking the lit room opens the next page.
await click(650, 290); await sleep(2500);
check('click lit room -> live.html', (await url()).includes('/live.html?backend='), await url());
check('live page has the seat map', (await ev('!!document.getElementById("columns")')) === true);
check('live page has back link', (await ev('document.querySelector(".back-link")?.getAttribute("href")')) === './');

// 4. Scrolling (mouse wheel) all the way down opens the room by itself.
await open(BASE);
await wheel(50); await sleep(400);
const s1 = await stage();
await sleep(2500);
check('wheel to the end -> auto-open', (await url()).endsWith('/live.html'), `stage before=${s1} url=${await url()}`);

// 5. Browser Back returns to the intro at the end, and does NOT bounce forward again.
await ev('history.back()'); await sleep(3500);
check('back -> intro stays', (await url()) === BASE, await url());
// ...but scrolling up a little and down again opens it.
await wheel(8, -150); await sleep(600);
await wheel(12, 150); await sleep(2500);
check('scroll up + down again -> auto-open', (await url()).endsWith('/live.html'), await url());

// 6. Stopping short of the end (p = 0.9) does not open; the button does.
await open(BASE);
await ev('scrollTo(0, (document.documentElement.scrollHeight - innerHeight) * 0.9)'); await sleep(2500);
check('stopped at 0.9 -> no auto-open', (await url()) === BASE && (await stage()) === 'ready');
await ev('document.getElementById("open-room").click()'); await sleep(2000);
check('"Open the room" button -> live.html', (await url()).endsWith('/live.html'));

console.log(fails ? `${fails} FAILED` : 'ALL PASSED');
ws.close(); process.exit(fails ? 1 : 0);
