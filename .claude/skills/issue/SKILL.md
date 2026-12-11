---
name: issue
description: Draft a GitHub issue for ml_runner from the current discussion, show it to the owner, then create it with gh. Use when the owner says /issue or asks to "write an issue" for something discussed.
argument-hint: "[topic or short title]"
---

# Write an issue

Turn what was discussed in this session (focused on `$ARGUMENTS` if given) into a GitHub issue on `DavidGL17/ml_runner`.

1. **Gather context.** Re-read the relevant parts of the discussion. Look at the code involved, and at `claude_docs/open_work.md`, `claude_docs/decisions.md` or `claude_docs/performance.md` if the topic touches them, so the issue names real files and functions. Check that no open issue already covers it: `gh issue list --search "<keywords>" --state open`.
2. **Draft** using this structure:

   ```markdown
   ## Context
   Why this matters: the problem, the motivation, or the numbers behind it.

   ## Proposal
   The approach agreed in discussion. Mention alternatives that were rejected, and why, when it helps.

   ## Acceptance criteria
   - [ ] Concrete, checkable outcomes (tests pass for every feature, a new fixture, a doc updated, a perf target on a named machine...)

   ## Files likely touched
   - `path/to/file.rs`: what changes there

   ## Notes
   Open questions, risks, follow-ups (optional).
   ```

   Give it a short, imperative title (e.g. "Add Softmax axis support to the exporter"). Pick labels from `bug`, `enhancement`, `documentation`, `performance`.
3. **Show the owner** the title, labels and body, and wait for their approval or edits. Don't create anything before that.
4. **Create it.** Write the body to a file in the scratchpad, then run `gh issue create --title "..." --body-file <file> --label <l>`. If a label doesn't exist yet (`gh api repos/DavidGL17/ml_runner/labels -q ".[].name"`), create it first with `gh api -X POST repos/DavidGL17/ml_runner/labels -f name=<label>`.
5. **Report** the issue number and URL. Mention that `/tackle <n>` starts work on it. If the issue replaces an entry in `claude_docs/open_work.md`, add the issue number to that entry.
