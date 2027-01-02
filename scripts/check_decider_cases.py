"""Checks every label of decider_cases.py by running the code. Needs node."""

import json
import subprocess
import tempfile
import sqlite3
import re
import sys
from pathlib import Path
from decimal import Decimal as D
from html.parser import HTMLParser
from decider_cases import CASES, versions


def t(f):
    try:
        return bool(f())
    except Exception as e:
        return False


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def ns(code):
    g = {}
    exec(compile(code, "x", "exec"), g)
    return g


def slug(c):
    u = ns(c)["unique_slug"]
    L = "a" * 60
    tk = {"x", "x-2"}
    u("x", tk)
    return [
        t(lambda: u("A  b!!C", []) == "a-b-c"),
        t(
            lambda: all(
                not s.startswith("-") and not s.endswith("-")
                for s in [u("--hi--", []), u("a" * 59 + " b", [])]
            )
        ),
        t(lambda: len(u(L, [L])) <= 60 and len(u(L + "b", [])) <= 60),
        t(lambda: u("!!", []) == "item"),
        t(lambda: u("x", ["x"]) == "x-2" and u("x", ["x", "x-2"]) == "x-3"),
        tk == {"x", "x-2"},
    ]


def limiter(c):
    R = ns(c)["RateLimiter"]
    now = [0.0]

    def mk(l=2):
        now[0] = 0.0
        return R(l, 10, lambda: now[0])

    def basic():
        r = mk()
        return [r.allow("a") for _ in range(3)] == [True, True, False]

    def refused():
        r = mk(1)
        r.allow("a")
        now[0] = 9
        r.allow("a")
        now[0] = 10.5
        return r.allow("a")

    def keys():
        r = mk(1)
        return r.allow("a") and r.allow("b")

    def after():
        r = mk()
        r.allow("a")
        z = r.retry_after("a")
        now[0] = 4
        r.allow("a")
        return z == 0.0 and r.retry_after("a") == 6

    return [
        t(basic),
        t(basic),
        t(refused),
        t(keys),
        t(after),
        raises(lambda: R(0, 1)) and raises(lambda: R(1, 0)) and raises(lambda: R(1, -1)),
    ]


def imp(c):
    f = ns(c)["read_contacts"]
    p = Path(tempfile.mktemp())
    p.write_text(
        "name,email,phone\n Ann , A@x.eu ,1\nBob,,2\nAnn2,a@X.eu,\nCy,c@x.eu,\n", encoding="utf-8"
    )
    cs, er = f(p)
    by = {x["email"].strip().lower(): x for x in cs}
    return [
        len(cs) == 2,
        all(v == v.strip() for x in cs for v in x.values() if v),
        all(x["email"] == x["email"].lower() for x in cs),
        len(er) == 2 and len(cs) == 2,
        by["a@x.eu"]["name"].startswith("Ann") and by["a@x.eu"]["name"] != "Ann2" and len(er) == 2,
        er[0].startswith("line 3") and er[1].startswith("line 4"),
        by["c@x.eu"]["phone"] is None,
    ]


def tasks(c):
    S = ns(c)["TaskStore"]
    p = tempfile.mktemp()
    q = sqlite3.connect(p)
    q.execute("create table tasks(id integer primary key,owner_id,title,done,created_at)")
    q.commit()
    s = S(q)
    a = s.add(1, "50% off")
    b = s.add(1, "500 a_b")
    x = s.add(2, "50% other")
    own = [i for i, _, _ in s.find(1, "50")]
    res = [
        True,
        s.find(2, "") == [(x, "50% other", False)],
        x not in own,
        [i for i, _, _ in s.find(1, "0%")] == [a]
        and [i for i, _, _ in s.find(1, "a_b")] == [b]
        and s.find(1, "%0") == [],
        own == [b, a],
    ]
    r = (s.delete(2, a), s.delete(1, a), s.delete(1, a))
    res.append(r == (False, True, False))
    o = sqlite3.connect(p)
    res.append(not q.in_transaction)
    return res


def invoice(c):
    f = ns(c)["total"]
    d = D
    return [
        isinstance(f([(1, d(1))], d(0), d(0)), D),
        f([(1, d(100))], d(10), d(20)) == d(108),
        f([(1, d("0.125"))], d(0), d(0)) == d("0.13")
        and f([(1, d("0.135"))], d(0), d(0)) == d("0.14"),
        "float" not in c,
        str(f([], d(0), d(0))) == "0.00",
        raises(lambda: f([(-1, d(1))], d(0), d(0)))
        and raises(lambda: f([], d(-1), d(0)))
        and raises(lambda: f([], d(101), d(0))),
    ]


def node(code, js):
    d = Path(tempfile.mkdtemp())
    (d / "m.mjs").write_text(code, encoding="utf-8")
    (d / "t.mjs").write_text(
        "import * as m from './m.mjs';const T=f=>{try{return !!f()}catch{return false}};\n" + js
    )
    r = subprocess.run(["node", str(d / "t.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def cart(c):
    return node(
        c,
        """const S=(v)=>{const o=v===undefined?{}:{cart:v};return{getItem:k=>o[k]??null,setItem:(k,x)=>{o[k]=x}}};const N=(s=S())=>m.createCart(s);
console.log(JSON.stringify([T(()=>{const s=S();N(s).add("a",2);return N(s).entries()[0][1]===2}),T(()=>{const c=N();c.add("a",2);c.add("a");return c.entries()[0][1]===3}),
T(()=>{const c=N();c.add("a",98);c.add("a",5);c.setQuantity("b",200);return c.entries().every(e=>e[1]<=99)}),T(()=>{const c=N();c.add("a");c.setQuantity("a",0);return c.entries().length===0}),
T(()=>{const c=N();c.add("a",2);c.add("b",3);return c.count()===5}),T(()=>N(S("{bad")).entries().length===0)]))""",
    )


def filt(c):
    return node(
        c,
        """const P=()=>[{name:"Blue Lamp",price:9,stock:1},{name:"red lamp",price:5,stock:0},{name:"Chair",price:7,stock:2}];const n=a=>a.map(p=>p.price).join();const f=m.filterProducts;
console.log(JSON.stringify([T(()=>n(f(P(),{query:"lamp",maxPrice:8}))==="5"),T(()=>n(f(P(),{query:"LAMP"}))==="9,5"),T(()=>n(f(P(),{maxPrice:7}))==="5,7"),T(()=>n(f(P(),{inStock:true}))==="9,7"),
T(()=>n(f(P(),{sort:"price-asc"}))==="5,7,9"&&n(f(P(),{sort:"price-desc"}))==="9,7,5"&&n(f(P()))==="9,5,7"),T(()=>{const p=P();f(p,{sort:"price-asc"});return n(p)==="9,5,7"}),T(()=>!m.productCard({name:"<b>",price:1}).includes("<b>"))]))""",
    )


def contact(c):
    tags = []

    class H(HTMLParser):
        def handle_starttag(s, tag, a):
            tags.append((tag, dict(a)))

    H().feed(c)

    def g(n):
        return [a for x, a in tags if x == n]

    fs = g("input") + g("textarea")
    fo = {a["for"] for a in g("label")}
    em = [a for a in fs if a["name"] == "email"][0]
    return [
        len(g("h1")) == 1,
        all(a["id"] in fo for a in fs),
        em.get("type") == "email" and "required" in em,
        g("form")[0].get("method") == "post" and g("form")[0]["action"] == "/contact",
        all(a.get("alt") for a in g("img")),
        "http" not in c and "css/style.css" in c,
        len(g("table")) == 1 and len(g("th")) > 1,
    ]


V = {
    "slug": slug,
    "limiter": limiter,
    "tasks": tasks,
    "invoice": invoice,
    "cart": cart,
    "filter": filt,
    "contact": contact,
}
V["import"] = imp
bad = n = q = 0
for case in CASES:
    for v, code, br in versions(case):
        got = V[case[0]](code)
        want = [i != br for i in range(len(case[2]))]
        n += 1
        q += len(want)
        if got != want:
            bad += 1
            print("MISMATCH", case[0], v, got, want)
print(n, "files", q, "questions", bad, "bad")
