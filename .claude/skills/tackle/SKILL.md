---
name: tackle
description: Implement a GitHub issue of ml_runner end to end - branch, code, test, push, open a PR that closes it. Use when the owner says /tackle <n> or "tackle issue #n".
argument-hint: "<issue number>"
---

# Tackle issue #$ARGUMENTS

Follow the Workflow section of `CLAUDE.md`. Steps:

1. **Read the issue.** Run `gh issue view $ARGUMENTS --comments`. If it's closed, or already has a linked PR (`gh pr list --search "$ARGUMENTS in:body"`), stop and tell the owner. Read the `claude_docs/` file that matches the task, as `CLAUDE.md` says.
2. **Clarify.** If the scope or approach is ambiguous, or the issue conflicts with something in `claude_docs/decisions.md`, ask the owner before writing code. For a non-trivial change, summarise the plan in a few lines first.
3. **Branch.** Check `git status`. If the working tree isn't clean, stop and ask: never carry unrelated changes into the branch. Then run:
   ```sh
   git fetch origin
   git switch -c issue-$ARGUMENTS-<short-slug> origin/master
   ```
4. **Implement.** Follow the project's conventions (see "Adding a layer end-to-end" and the sync rules in `CLAUDE.md`). Add or extend tests that cover the acceptance criteria. Commit in logical steps, with messages that reference `#$ARGUMENTS`.
5. **Verify** with the CI checks for what changed:
   - Rust: `cargo test -F default`, `-F simd`, `-F blas`, `-F simd,parallel`.
   - Python: `./lint.sh`. Regenerate the affected fixtures if exporter output changed.
   - Perf claims: measure following `claude_docs/benchmarking.md`.
   Don't push while anything fails. Fix it, or report the failure to the owner with its output.
6. **Docs.** Update `claude_docs/` (with absolute dates and machine details), README tables, and `docs/compatibility.md` when relevant. Tick off or remove the matching item in `claude_docs/open_work.md`.
7. **Push and open the PR.**
   ```sh
   git push -u origin HEAD
   gh pr create --base master --title "<imperative title>" --body-file <scratchpad file>
   ```
   The body has these sections: **Summary**, **Changes**, **Testing** (the commands actually run and their results), any **Notes/follow-ups**, then `Closes #$ARGUMENTS`, then the PR attribution line from the system reminder.
8. **Report** the PR URL and anything left open. Never merge the PR. Tell the owner they can type `/steward` to have the PR's CI and review comments watched.
