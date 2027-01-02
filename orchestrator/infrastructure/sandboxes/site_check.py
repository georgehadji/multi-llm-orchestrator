"""The script that opens every page of a plain website in a browser. It runs in Docker."""

from __future__ import annotations

from ...domain.project_commands import SITE_CHECK_LINE

_PLAYWRIGHT = "1.66.1"
# The image holds the browsers; the package that drives them must have the same version.
BROWSER_DOCKERFILE = f"""FROM mcr.microsoft.com/playwright:v{_PLAYWRIGHT}-noble
WORKDIR /browser
RUN npm install --ignore-scripts --no-audit --no-fund playwright@{_PLAYWRIGHT}
"""

# Prints the .html files below the current folder as JSON, path -> content.
PAGES_LIST_NAME = "_pages_list.cjs"
PAGES_LIST = """
const fs = require('node:fs');
const pages = {};
for (const entry of fs.readdirSync('.', { recursive: true, withFileTypes: true })) {
  if (!entry.isFile() || !entry.name.endsWith('.html')) continue;
  const name = `${entry.parentPath}/${entry.name}`.replace(/^\\.\\//, '');
  pages[name] = fs.readFileSync(name, 'utf8');
}
process.stdout.write(JSON.stringify(pages));
"""

SITE_CHECK_NAME = "_site_check.cjs"
SITE_CHECK = ("""
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { chromium } = require('playwright');

const ROOT = process.cwd();
const TYPES = {
  '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.webp': 'image/webp', '.woff2': 'font/woff2', '.ico': 'image/x-icon',
};
const found = new Set();
let badSyntax = false;
const report = (file, text) =>
  found.add(`LINE ${file} ${String(text).replaceAll('http://127.0.0.1:8765/', '').replace(/\\s+/g, ' ').slice(0, 400)}`);

const server = http.createServer((request, response) => {
  const name = decodeURIComponent(new URL(request.url, 'http://x').pathname);
  const file = path.join(ROOT, name.endsWith('/') ? name + 'index.html' : name);
  if (!file.startsWith(ROOT + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    response.writeHead(404).end();
    return;
  }
  const type = TYPES[path.extname(file)] || 'application/octet-stream';
  const send = () => {
    response.writeHead(200, { 'Content-Type': type + '; charset=utf-8' });
    fs.createReadStream(file).pipe(response);
  };
  // On a real connection the page shows before its scripts, data and pictures are there.
  setTimeout(send, /\\.(html|css)$/.test(file) ? 0 : 120);
});

// Runs in the page before its own scripts. Notes what moves, and what the scripts fill in.
function watch() {
  const name = (e) => e.tagName.toLowerCase() + (e.id ? `#${e.id}` : e.classList[0] ? `.${e.classList[0]}` : '');
  window.__moved = 0;
  window.__filled = new Set();
  new PerformanceObserver((list) => {
    for (const shift of list.getEntries()) if (!shift.hadRecentInput) window.__moved += shift.value;
  }).observe({ type: 'layout-shift', buffered: true });
  new MutationObserver((changes) => {
    if (document.readyState === 'loading') return;
    for (const { target, addedNodes } of changes) {
      if (target.nodeType === 1 && document.body?.contains(target) && [...addedNodes].some((n) => n.nodeType === 1)) {
        window.__filled.add(name(target));
      }
    }
  }).observe(document, { childList: true, subtree: true });
}

const BUY = /add to (the )?(cart|bag|basket)|buy|καλάθι|αγορ/i;

function checkSyntax(folder) {
  for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
    const full = path.join(folder, entry.name);
    if (entry.isDirectory() && entry.name !== 'node_modules') checkSyntax(full);
    else if (/\\.m?js$/.test(entry.name)) {
      const { status, stderr } = spawnSync(process.execPath, ['--check', full], { encoding: 'utf8' });
      const name = path.relative(ROOT, full);
      const line = (stderr.match(/:(\\d+)\\n/) || [])[1];
      const error = (stderr.match(/^\\w*Error: .*$/m) || [stderr])[0];
      if (status !== 0) report(name, `${error} (${name}:${line})`);
    }
  }
}

async function open(browser, name, width) {
  const context = await browser.newContext({ viewport: { width, height: 800 } });
  const page = await context.newPage();
  await page.addInitScript(watch);
  const where = `at ${width} pixels wide:`;
  page.on('dialog', (dialog) => dialog.dismiss().catch(() => {}));
  page.on('pageerror', (error) => {
    if (error.name === 'SyntaxError' && badSyntax) return; // reported for its own file
    const frame = (error.stack || '').match(/127\\.0\\.0\\.1:8765\\/([^?:)\\s]+)[^:)\\s]*:(\\d+)/);
    report(name, `${error.message}${frame ? ` (${frame[1]}:${frame[2]})` : ''}`);
  });
  page.on('console', (message) => {
    if (message.type() !== 'error' || /Failed to load resource/.test(message.text())) return;
    const { url, lineNumber } = message.location();
    const file = url.split('?')[0];
    report(name, `console error: ${message.text()}${file ? ` (${file}:${lineNumber + 1})` : ''}`);
  });
  page.on('response', (answer) => {
    if (answer.status() >= 400 && !answer.url().endsWith('/favicon.ico')) {
      report(name, `asks for ${answer.url()}, which is not there`);
    }
  });
  page.on('requestfailed', (request) => {
    if (!request.url().startsWith('http://127.0.0.1:8765/')) {
      report(name, `loads ${request.url()} from another website`);
    }
  });
  try {
    await page.goto(`http://127.0.0.1:8765/${name}`, { waitUntil: 'load', timeout: 20000 });
    await page.waitForLoadState('networkidle', { timeout: 5000 }).catch(() => {});
    await page.waitForTimeout(300);
    const aboutOne = /(^|\\/)products?([/.]|$)/.test(name);
    const seen = await page.evaluate(({ buy, aboutOne }) => {
      const wide = document.documentElement.scrollWidth;
      const limit = document.documentElement.clientWidth;
      const boxes = [...document.body.querySelectorAll('*')]
        .filter((e) => e.getBoundingClientRect().right > limit + 1);
      const first = boxes[0];
      const sheet = [...document.styleSheets].find((s) => s.href)?.href;
      const button = [...document.querySelectorAll('main button, main a, main input[type=submit]')]
        .find((e) => new RegExp(buy, 'i').test(e.innerText || e.value || '') && e.checkVisibility());
      const numbered = [...document.querySelectorAll('nav ol > li')].some((e) => {
        const style = getComputedStyle(e);
        return style.display === 'list-item' && style.listStyleType === 'decimal';
      });
      return {
        moved: window.__moved,
        filled: [...window.__filled].slice(0, 5).join(', '),
        hidden: aboutOne && button ? Math.round(button.getBoundingClientRect().bottom + scrollY - innerHeight) : 0,
        numbered,
        text: document.body.innerText.trim().length,
        wide, limit,
        widest: first ? `<${first.tagName.toLowerCase()} class="${first.getAttribute('class') || ''}">` : '',
        sheet: sheet ? ` (${sheet}:1)` : '',
      };
    }, { buy: BUY.source, aboutOne });
    if (!seen.text) report(name, `${where} the page shows no text`);
    if (seen.moved > 0.1) {
      report(name, `${where} the content moves while the page loads (layout shift ${seen.moved.toFixed(2)}, at most 0.1). `
        + (seen.filled ? `Reserve the height of what scripts fill in: ${seen.filled}` : 'Give every picture a width and height')
        + seen.sheet);
    }
    if (width > 1000 && seen.hidden > 0) {
      report(name, `${where} the buy button is ${seen.hidden} pixels below the screen. Put the picture beside the name, price and button, and limit its height${seen.sheet}`);
    }
    if (seen.numbered) report(name, `the path of links shows list numbers. Use list-style: none${seen.sheet}`);
    if (seen.wide > seen.limit + 1) {
      report(name, `${where} the page is ${seen.wide} pixels wide and scrolls sideways, because of ${seen.widest}${seen.sheet}`);
    }
  } catch (error) {
    report(name, `${where} ${error.message}`);
  }
  await context.close();
}

(async () => {
  checkSyntax(ROOT);
  badSyntax = found.size > 0;
  await new Promise((done) => server.listen(8765, '127.0.0.1', done));
  const browser = await chromium.launch({ chromiumSandbox: false });
  const names = process.argv.slice(2);
  const opened = names.slice(0, names.indexOf('--'));
  for (const name of names.slice(opened.length + 1)) {
    const answer = await fetch(`http://127.0.0.1:8765/${name}`);
    if (!answer.ok || !(await answer.text()).trim()) report(name, 'is empty or not there');
  }
  for (const name of opened) {
    for (const width of [375, 1440]) await open(browser, name, width);
  }
  await browser.close();
  server.close();
  if (found.size) console.log([...found].slice(0, 40).join('\\n'));
  process.exit(found.size ? 1 : 0);
})().catch((error) => { console.log(String(error.stack || error).slice(0, 2000)); process.exit(2); });
""").replace("LINE ", f"{SITE_CHECK_LINE} ", 1)
