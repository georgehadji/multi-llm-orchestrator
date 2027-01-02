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
  response.writeHead(200, { 'Content-Type': type + '; charset=utf-8' });
  fs.createReadStream(file).pipe(response);
});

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
    const seen = await page.evaluate(() => {
      const wide = document.documentElement.scrollWidth;
      const limit = document.documentElement.clientWidth;
      const boxes = [...document.body.querySelectorAll('*')]
        .filter((e) => e.getBoundingClientRect().right > limit + 1);
      const first = boxes[0];
      const sheet = [...document.styleSheets].find((s) => s.href)?.href;
      return {
        text: document.body.innerText.trim().length,
        wide, limit,
        widest: first ? `<${first.tagName.toLowerCase()} class="${first.getAttribute('class') || ''}">` : '',
        sheet: sheet ? ` (${sheet}:1)` : '',
      };
    });
    if (!seen.text) report(name, `${where} the page shows no text`);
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
