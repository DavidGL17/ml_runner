# claude_docs

Claude's working notes for this repo, kept between sessions, and its memory for the repo: new things worth remembering go in a file here, not in Claude's personal memory directory. `CLAUDE.md` holds
the short, always-loaded rules; this folder holds the longer background:
measurements, why things are the way they are, what was tried and dropped, and
what is still open. Read the file that matches the task before starting on it,
and update it when the work changes what it says.

| File | Read it when |
| --- | --- |
| [benchmarking.md](benchmarking.md) | Measuring anything: local or on the Pis, noise, helper scripts |
| [performance.md](performance.md) | Touching a kernel or a backend: per-model numbers, where time goes, kernel findings |
| [decisions.md](decisions.md) | Changing a design choice: the reasons behind the current ones, and dead ends |
| [open_work.md](open_work.md) | Picking what to do next |
| [preferences.md](preferences.md) | Every session: how the owner wants Claude to work (PR flow, markdown style) |
| [scripts/](scripts/) | Helper scripts used by the notes above |

Conventions for these notes:

- Dates are absolute (`2026-11-29`), never "last week".
- Numbers carry the machine, the feature set and the date they were measured.
- When a note turns out to be wrong, fix or delete it rather than adding a
  contradicting one.
- The external roadmap doc (Claude Docs, private to the owner) is
  "ml_runner improvement roadmap": https://claude.ai/artifact/F8J9H85zofPhabRKYiNb9Y
  It mirrors `open_work.md` for human readers; keep both in step.
