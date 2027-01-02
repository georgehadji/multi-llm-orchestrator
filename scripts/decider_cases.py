"""Code files with their requirements, and faults that each break exactly one of them."""

# name, file, requirements, sound code, faults: (requirement broken, old text, new text)
CASES = [
    (
        "slug",
        "app/slugs.py",
        [
            "unique_slug(title, taken) returns the title in lower case with every run of characters other than a-z and 0-9 replaced by one hyphen.",
            "The slug never starts or ends with a hyphen.",
            "The slug is at most 60 characters long, the number added for uniqueness included.",
            'When nothing is left of the title, the slug is "item".',
            "When the slug is in `taken`, add -2, or else -3 and so on, and return the first one that is free.",
            "unique_slug does not change `taken`.",
        ],
        '''import re
from collections.abc import Collection

MAX_LENGTH = 60


def _shorten(text: str, length: int) -> str:
    return text[:length].strip("-")


def unique_slug(title: str, taken: Collection[str]) -> str:
    """Return a slug for the title that is not taken yet."""
    words = re.sub(r"[^a-z0-9]+", "-", title.lower())
    base = _shorten(words.strip("-"), MAX_LENGTH) or "item"
    if base not in taken:
        return base
    number = 2
    while True:
        suffix = f"-{number}"
        candidate = _shorten(base, MAX_LENGTH - len(suffix)) + suffix
        if candidate not in taken:
            return candidate
        number += 1
''',
        [
            (0, "[^a-z0-9]+", "[^a-z0-9]"),
            (1, 'return text[:length].strip("-")', "return text[:length]"),
            (2, "_shorten(base, MAX_LENGTH - len(suffix)) + suffix", "base + suffix"),
            (4, "number = 2", "number = 1"),
        ],
    ),
    (
        "limiter",
        "app/limiter.py",
        [
            "RateLimiter(limit, window, clock=time.monotonic) allows at most `limit` calls per key in any period of `window` seconds.",
            "allow(key) returns True when the call may go ahead and False when it may not.",
            "A refused call does not count towards the limit.",
            "Each key has its own limit.",
            "retry_after(key) returns the seconds until the next call is allowed, and 0.0 when one is allowed now.",
            "The constructor raises ValueError when limit is below 1 or window is not above 0.",
        ],
        '''import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    """Sliding-window rate limiter."""

    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if limit < 1 or window <= 0:
            raise ValueError("limit must be at least 1 and window above 0")
        self._limit = limit
        self._window = window
        self._clock = clock
        self._calls: defaultdict[str, deque[float]] = defaultdict(deque)

    def _recent(self, key: str) -> deque[float]:
        calls = self._calls[key]
        oldest = self._clock() - self._window
        while calls and calls[0] <= oldest:
            calls.popleft()
        return calls

    def allow(self, key: str) -> bool:
        calls = self._recent(key)
        if len(calls) >= self._limit:
            return False
        calls.append(self._clock())
        return True

    def retry_after(self, key: str) -> float:
        calls = self._recent(key)
        if len(calls) < self._limit:
            return 0.0
        return calls[0] + self._window - self._clock()
''',
        [
            (
                2,
                """        if len(calls) >= self._limit:
            return False
        calls.append(self._clock())
        return True""",
                """        allowed = len(calls) < self._limit
        calls.append(self._clock())
        return allowed""",
            ),
            (
                4,
                "return calls[0] + self._window - self._clock()",
                "return calls[-1] + self._window - self._clock()",
            ),
            (5, "if limit < 1 or window <= 0:", "if limit < 1 or window < 0:"),
        ],
    ),
    (
        "import",
        "app/importer.py",
        [
            "read_contacts(path) reads a UTF-8 CSV file with the columns name, email and phone, and returns a pair: the contacts and the errors.",
            "Spaces around a value are removed.",
            "Email addresses are turned into lower case.",
            "A row without an email address is left out and reported as an error.",
            "When an email address occurs again, the first row is kept and the later one is reported as an error.",
            "Each error names the line number in the file, where the header is line 1.",
            "An empty phone number becomes None.",
        ],
        '''import csv
from pathlib import Path
from typing import Any


def read_contacts(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the usable contacts of a CSV file, and what was wrong with the rest."""
    contacts: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    with path.open(encoding="utf-8", newline="") as file:
        for line, row in enumerate(csv.DictReader(file), start=2):
            name = (row["name"] or "").strip()
            email = (row["email"] or "").strip().lower()
            phone = (row["phone"] or "").strip()
            if not email:
                errors.append(f"line {line}: no email address")
                continue
            if email in contacts:
                errors.append(f"line {line}: {email} occurs twice")
                continue
            contacts[email] = {"name": name, "email": email, "phone": phone or None}
    return list(contacts.values()), errors
''',
        [
            (
                4,
                """                errors.append(f"line {line}: {email} occurs twice")
                continue
""",
                """                errors.append(f"line {line}: {email} occurs twice")
""",
            ),
            (5, "start=2", "start=1"),
            (6, '"phone": phone or None', '"phone": phone'),
        ],
    ),
    (
        "tasks",
        "app/tasks.py",
        [
            "TaskStore(conn) works on a sqlite3 connection with the table tasks(id, owner_id, title, done, created_at).",
            "add(owner_id, title) stores a task that is not done and returns its id.",
            "find(owner_id, text) returns only the tasks of that owner.",
            "find matches `text` anywhere in the title, and % and _ in `text` have no special meaning.",
            "find returns the newest task first.",
            "delete(owner_id, task_id) deletes the task only when it belongs to that owner, and returns whether it deleted one.",
            "Every change is committed.",
        ],
        '''import sqlite3


class TaskStore:
    """Tasks in a SQLite database."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def add(self, owner_id: int, title: str) -> int:
        with self._conn:
            cursor = self._conn.execute(
                "INSERT INTO tasks (owner_id, title, done, created_at)"
                " VALUES (?, ?, 0, strftime('%Y-%m-%d %H:%M:%f', 'now'))",
                (owner_id, title),
            )
        return int(cursor.lastrowid)

    def find(self, owner_id: int, text: str) -> list[tuple[int, str, bool]]:
        for special in ("\\\\", "%", "_"):
            text = text.replace(special, "\\\\" + special)
        rows = self._conn.execute(
            "SELECT id, title, done FROM tasks"
            " WHERE owner_id = ? AND title LIKE ? ESCAPE '\\\\'"
            " ORDER BY created_at DESC, id DESC",
            (owner_id, f"%{text}%"),
        )
        return [(task_id, title, bool(done)) for task_id, title, done in rows]

    def delete(self, owner_id: int, task_id: int) -> bool:
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM tasks WHERE id = ? AND owner_id = ?", (task_id, owner_id)
            )
        return cursor.rowcount == 1
''',
        [
            (
                3,
                """        for special in ("\\\\", "%", "_"):
            text = text.replace(special, "\\\\" + special)
""",
                "",
            ),
            (4, "ORDER BY created_at DESC, id DESC", "ORDER BY created_at, id"),
            (
                5,
                """"DELETE FROM tasks WHERE id = ? AND owner_id = ?", (task_id, owner_id)""",
                """"DELETE FROM tasks WHERE id = ?", (task_id,)""",
            ),
            (
                6,
                """        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM tasks WHERE id = ? AND owner_id = ?", (task_id, owner_id)
            )
""",
                """        cursor = self._conn.execute(
            "DELETE FROM tasks WHERE id = ? AND owner_id = ?", (task_id, owner_id)
        )
""",
            ),
        ],
    ),
    (
        "invoice",
        "app/invoice.py",
        [
            "total(lines, discount_percent, vat_percent) takes lines of (quantity, unit price as Decimal) and returns a Decimal.",
            "The discount is taken off before VAT is added.",
            "The result is rounded to cents, with half a cent rounded up.",
            "Money is never turned into a float.",
            'An empty list of lines gives Decimal("0.00").',
            "A negative quantity, and a discount below 0 or above 100, raise ValueError.",
        ],
        '''from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
HUNDRED = Decimal(100)


def total(
    lines: Iterable[tuple[int, Decimal]], discount_percent: Decimal, vat_percent: Decimal
) -> Decimal:
    """Return what the customer pays."""
    if not 0 <= discount_percent <= 100:
        raise ValueError("the discount must be between 0 and 100")
    net = Decimal(0)
    for quantity, unit_price in lines:
        if quantity < 0:
            raise ValueError("a quantity must not be negative")
        net += quantity * unit_price
    net *= (HUNDRED - discount_percent) / HUNDRED
    gross = net * (HUNDRED + vat_percent) / HUNDRED
    return gross.quantize(CENT, rounding=ROUND_HALF_UP)
''',
        [
            (
                1,
                """    net *= (HUNDRED - discount_percent) / HUNDRED
    gross = net * (HUNDRED + vat_percent) / HUNDRED
""",
                """    discount = net * discount_percent / HUNDRED
    gross = net * (HUNDRED + vat_percent) / HUNDRED - discount
""",
            ),
            (2, "gross.quantize(CENT, rounding=ROUND_HALF_UP)", "gross.quantize(CENT)"),
            (
                5,
                """        if quantity < 0:
            raise ValueError("a quantity must not be negative")
""",
                "",
            ),
        ],
    ),
    (
        "cart",
        "js/cart.js",
        [
            'createCart(storage) keeps the cart in `storage` under the key "cart", so that it is still there after a reload.',
            "add(id, quantity = 1) raises the quantity when the product is in the cart already.",
            "No product can have a quantity above 99.",
            "setQuantity(id, 0) removes the product from the cart.",
            "count() returns the number of pieces in the cart, not the number of different products.",
            "When the stored text is not valid JSON, the cart starts empty and no error is thrown.",
        ],
        """const KEY = "cart";
const MAX_QUANTITY = 99;

export function createCart(storage) {
  let items = load();

  function load() {
    try {
      return JSON.parse(storage.getItem(KEY)) ?? {};
    } catch {
      return {};
    }
  }

  function setQuantity(id, quantity) {
    if (quantity <= 0) {
      delete items[id];
    } else {
      items[id] = Math.min(quantity, MAX_QUANTITY);
    }
    storage.setItem(KEY, JSON.stringify(items));
  }

  return {
    setQuantity,
    add(id, quantity = 1) {
      setQuantity(id, (items[id] ?? 0) + quantity);
    },
    count() {
      return Object.values(items).reduce((sum, quantity) => sum + quantity, 0);
    },
    entries() {
      return Object.entries(items);
    },
  };
}
""",
        [
            (1, "setQuantity(id, (items[id] ?? 0) + quantity);", "setQuantity(id, quantity);"),
            (
                3,
                """    if (quantity <= 0) {
      delete items[id];
    } else {
      items[id] = Math.min(quantity, MAX_QUANTITY);
    }""",
                """    items[id] = Math.max(0, Math.min(quantity, MAX_QUANTITY));""",
            ),
            (
                4,
                "Object.values(items).reduce((sum, quantity) => sum + quantity, 0)",
                "Object.keys(items).length",
            ),
            (
                0,
                """      items[id] = Math.min(quantity, MAX_QUANTITY);
    }
    storage.setItem(KEY, JSON.stringify(items));""",
                """      items[id] = Math.min(quantity, MAX_QUANTITY);
      return;
    }
    storage.setItem(KEY, JSON.stringify(items));""",
            ),
        ],
    ),
    (
        "filter",
        "js/catalog.js",
        [
            "filterProducts(products, options) returns the products that match every option that is given.",
            "options.query is looked for in the name, and capitals make no difference.",
            "options.maxPrice keeps the products that cost that much or less.",
            "options.inStock, when true, keeps only the products with stock above 0.",
            'options.sort can be "price-asc" or "price-desc"; without it the products stay in their order.',
            "The `products` array that is passed in is never changed.",
            "productCard(product) returns HTML in which the name is escaped.",
        ],
        """const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (character) => ESCAPES[character]);
}

export function filterProducts(products, { query = "", maxPrice, inStock, sort } = {}) {
  const wanted = query.trim().toLowerCase();
  const found = products.filter(
    (product) =>
      product.name.toLowerCase().includes(wanted) &&
      (maxPrice === undefined || product.price <= maxPrice) &&
      (!inStock || product.stock > 0),
  );
  if (sort === "price-asc") found.sort((a, b) => a.price - b.price);
  if (sort === "price-desc") found.sort((a, b) => b.price - a.price);
  return found;
}

export function productCard(product) {
  return `<article class="card">
  <h3>${escapeHtml(product.name)}</h3>
  <p>${product.price.toFixed(2)} €</p>
</article>`;
}
""",
        [
            (1, "product.name.toLowerCase().includes(wanted)", "product.name.includes(wanted)"),
            (2, "product.price <= maxPrice", "product.price < maxPrice"),
            (
                5,
                """  const found = products.filter(
    (product) =>
      product.name.toLowerCase().includes(wanted) &&
      (maxPrice === undefined || product.price <= maxPrice) &&
      (!inStock || product.stock > 0),
  );
  if (sort === "price-asc") found.sort((a, b) => a.price - b.price);
  if (sort === "price-desc") found.sort((a, b) => b.price - a.price);
  return found;""",
                """  if (sort === "price-asc") products.sort((a, b) => a.price - b.price);
  if (sort === "price-desc") products.sort((a, b) => b.price - a.price);
  return products.filter(
    (product) =>
      product.name.toLowerCase().includes(wanted) &&
      (maxPrice === undefined || product.price <= maxPrice) &&
      (!inStock || product.stock > 0),
  );""",
            ),
            (6, "${escapeHtml(product.name)}", "${product.name}"),
        ],
    ),
    (
        "contact",
        "contact.html",
        [
            "The page has exactly one h1.",
            "Every form field has a label that is tied to it.",
            "The email field accepts only email addresses and must be filled in.",
            "The form is sent with POST to /contact.",
            "Every image has a text alternative.",
            "The page loads css/style.css, and no script or style from another site.",
            "The opening hours are in a table with header cells.",
        ],
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Contact | Corner Bakery</title>
  <link rel="stylesheet" href="css/style.css">
</head>
<body>
  <header>
    <a href="index.html"><img src="img/logo.svg" alt="Corner Bakery" width="120" height="40"></a>
  </header>
  <main>
    <h1>Contact us</h1>
    <form action="/contact" method="post">
      <label for="name">Name</label>
      <input id="name" name="name" autocomplete="name" required>
      <label for="email">Email</label>
      <input id="email" name="email" type="email" autocomplete="email" required>
      <label for="message">Message</label>
      <textarea id="message" name="message" rows="6" required></textarea>
      <button type="submit">Send</button>
    </form>
    <section>
      <h2>Opening hours</h2>
      <table>
        <tr><th scope="col">Day</th><th scope="col">Hours</th></tr>
        <tr><th scope="row">Monday to Friday</th><td>7:00 to 18:00</td></tr>
        <tr><th scope="row">Saturday</th><td>8:00 to 14:00</td></tr>
      </table>
      <img src="img/shop.jpg" alt="The shop front on a sunny morning" width="640" height="400">
    </section>
  </main>
  <script src="js/menu.js" defer></script>
</body>
</html>
""",
        [
            (1, '<label for="message">Message</label>', '<label for="msg">Message</label>'),
            (2, 'type="email" autocomplete="email" required', 'type="email" autocomplete="email"'),
            (3, 'action="/contact" method="post"', 'action="/contact"'),
            (4, ' alt="The shop front on a sunny morning"', ""),
        ],
    ),
]


def versions(case):
    """Yield (version name, code, index of the broken requirement or None)."""
    name, _, _, sound, faults = case
    yield "sound", sound, None
    for number, (broken, old, new) in enumerate(faults, 1):
        if sound.count(old) != 1:
            raise ValueError(f"{name} {number}: the text to replace must occur once")
        yield f"fault{number}", sound.replace(old, new), broken
