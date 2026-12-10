# CLAUDE.md

Full project context lives in the brief below and is loaded automatically. Keep that file up to date instead of duplicating it here.

@projectbriefForclaude.md

## Quick rules
- Don't write code, install packages or train models unless the user explicitly asks.
- Deliverable documents go in `docs/` as PDF (HTML printed with headless Edge), unless the user asks otherwise.
- Never change FROZEN items (brief, section 9) after results have been seen.
- When building or changing the engine, follow `engine/ENGINE_SPEC.md` (milestones, contracts, acceptance criteria) and `engine/README.md` (formats). Build one milestone at a time, tests first, using the development loop and decision log in `engine/DEVLOG.md`.
