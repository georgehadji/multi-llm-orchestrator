# The four design skills that website builds use

George asked for these on 2 January 2027. All copies are unmodified; licence texts are in
`licenses/` and beside the data. The loader leaves out the YAML front matter.

| Project | Copied | Commit | Licence | Used for |
|---|---|---|---|---|
| https://github.com/pbakaus/impeccable | `plugin/skills/impeccable/reference/craft-floor.md` as `impeccable.SKILL.md` | a4c48620 | Apache-2.0 | What to check and refuse, in every frontend task; `refused()` in `generators/website_design.py` checks four of its rules |
| https://github.com/Leonxlnx/taste-skill | `skills/taste-skill/SKILL.md` as `default.SKILL.md`, `skills/taste-copywriting/SKILL.md` | 033b4aa6 (2.6) | MIT | Layout, wording and finish, in every frontend task |
| https://github.com/Ilm-Alan/frontend-design | `SKILL.md` as `frontend_design.SKILL.md` | f8966e6c | MIT | The directions to choose from, where the design of a site is decided |
| https://github.com/nextlevelbuilder/ui-ux-pro-max-skill | `products`, `colors`, `typography` and `ui-reasoning` CSV files, in `design/catalogs/ui_ux_pro_max/` | 06e6878a | MIT | Colours, fonts and cautions of a trade (`design/catalogs/product_design.py`) |

**Not copied:** their scripts, browser checkers and reference files. Those are made for a coding
agent with a shell. The models here only write text, and no third-party script runs in a build.

# Other taste-skill files

**Repository:** https://github.com/Leonxlnx/taste-skill  
**Last pushed:** 2026-05-26T19:31:39Z (the files below, except `default.SKILL.md`)  
**License:** MIT — Copyright (c) 2026 Leonxlnx  

## Files vendored

| Local filename | Upstream path |
|---|---|
| `redesign.SKILL.md` | `skills/redesign-skill/SKILL.md` |
| `soft.SKILL.md` | `skills/soft-skill/SKILL.md` |
| `minimalist.SKILL.md` | `skills/minimalist-skill/SKILL.md` |
| `brutalist.SKILL.md` | `skills/brutalist-skill/SKILL.md` |
| `imagegen_web.SKILL.md` | `skills/imagegen-frontend-web/SKILL.md` |
| `image_to_code.SKILL.md` | `skills/image-to-code-skill/SKILL.md` |
| `animation_vocabulary.SKILL.md` | `skills/animation-vocabulary/SKILL.md` |
| `apple_design.SKILL.md` | `skills/apple-design/SKILL.md` |
| `apple_springs.SKILL.md` | `skills/apple-design/SKILL.md` (extracted reference) |
| `review_animations.SKILL.md` | `skills/review-animations/SKILL.md` |
| `animation_standards.SKILL.md` | `skills/review-animations/STANDARDS.md` |

**Animation skill upstream source:** https://github.com/emilkowalski/skills

## senior-frontend (separate upstream)

| Local filename | Upstream path |
|---|---|
| `senior_frontend.SKILL.md` | `cli-tool/components/skills/development/senior-frontend/SKILL.md` |

**Repository:** https://github.com/davila7/claude-code-templates (listing: https://www.aitmpl.com/component/skills/development/senior-frontend)
**Version vendored:** 2.0.0, fetched 2026-11-11, unmodified.
**License:** MIT, author claude-code-templates. The skill's own workflow text is original to that project.
**Not vendored:** `references/` (ui-checklist.md, react-patterns.md, NOTICE.md: adapted from Vercel Labs and Addy Osmani MIT material) and `scripts/` (a Node + Playwright browser checker). They add about 22 KB per frontend task, and this model only writes code, so it cannot run the checker. `taste_skill_service.py` prefixes the injected text with a note saying so.
**Refresh:** re-fetch it with `gh api -H "Accept: application/vnd.github.raw" repos/davila7/claude-code-templates/contents/<path above>`.

## awwwards-mcp (not vendored, run at build time)

`design/awwwards_client.py` runs the npm package `awwwards-mcp` (https://github.com/INSANE0777/Awwwards-mcp, MIT, Node >= 22.13) through `npx -y awwwards-mcp@<pinned version>` and asks it for a design brief before an LLM website build. The version is pinned in `PACKAGE`; bump it deliberately, and prefer a release at least two weeks old. Off by default; `ORCH_AWWWARDS_ENABLED=true` turns it on. The package gets only the environment variables listed in `_ENV_KEYS`, never API keys. It still runs as the current user, so it can read files that user can read, including a `.env` file. It keeps a cache in `~/.awwwards-mcp`. The upstream README describes the tool as for personal design inspiration, tells commercial users to review awwwards.com's terms, and says screenshots and content stay with Awwwards and the site creators.

## To refresh

Copy the files again from the paths above, keep them unmodified, and update the commits.
