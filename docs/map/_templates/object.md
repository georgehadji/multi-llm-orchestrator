---
type: object
cluster: {cluster}
universe: live
status: stub
verified: {date} at {commit}
entity: {path to the owning file}
---

# {Name}

{One sentence. If the product word and the file/type name differ, say both.}

## Why this shape

{The load-bearing why, not a field tour.}

## Shape

- {keys, constraints, or owning files}

Citations: `{full path from the repo root}`, `{symbol}`

## Connected to

- **owns:**
- **owned-by:**
- **joins:**
- **looks-like-but-is-not:**

## If you change this

- **Hits:**
- **Does not hit:** {the neighbour people wrongly expect, and how you know}
- Tests: `{full path}`, `{test name}`

## Surfaces

| Surface | Role |
|---|---|
| {who} | {reads / writes / none} |

## See

- {Only if a cited file has uncommitted edits: Checked against the working tree, which had uncommitted edits to `{file}`.}
