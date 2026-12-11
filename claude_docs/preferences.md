# Owner preferences

How the owner wants Claude to work on this repo, learned from feedback. Each entry has the date, why, and how to apply it. Add new ones here (this folder is Claude's memory for the repo; see `CLAUDE.md`).

## No stacked PRs (2026-12-11)

When several issues are tackled in one session, branch each one off an up-to-date `master` and open independent PRs. Don't build one PR's branch on another open PR's branch.

- **Why:** on 2026-12-11 seven stacked PRs (#10–#17) had to be merged strictly in order, GitHub kept showing earlier PRs' changes until each branch was re-synced, and README edits caused merge conflicts down the stack.
- **How to apply:** if issue B depends on issue A's code, finish A's PR and wait for the owner to merge it before starting B, or do B's independent parts first. When two PRs touch the same file (e.g. the README), say so in both PRs so a small conflict is expected.

## User-facing markdown: one line per paragraph, padded tables (2026-12-11)

In README.md, `docs/*.md`, CHANGELOG.md, CONTRIBUTING.md and the example READMEs, write each paragraph and each list item on one line, and pad table columns so the pipes line up (centred cells for `:---:` columns, right-aligned for `---:`), as the README's tables are. Don't hard-wrap prose at ~80 columns.

- **Why:** the owner flagged hard-wrapped lines added to the README in PR #13 and re-padded the tables by hand.
- **How to apply:** check new text for mid-paragraph line breaks and unpadded tables before committing. `claude_docs/` itself is internal and may stay wrapped.
