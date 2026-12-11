# Claude Code instructions: machine-learning

This folder is Claude's workspace. A teammate works on `data/` with a different agent (Codex), so the boundary below is strict.

## Write boundary

- Create, edit, move, or delete files **only inside `machine-learning/`**.
- Reading any other folder is allowed (`data/`, `challenge-data/`, `challenge-rules/`, the root `README.md`), for example to understand data formats or competition rules.
- Never modify anything outside this folder, including the root `README.md`, `.gitignore`, and `LICENSE`. This applies to Bash commands too (redirects, `sed -i`, `mv`, `rm`, scripts that write elsewhere).
- Model outputs, caches, and temporary files go inside this folder or the scratchpad, not in `data/`.
- If a task needs a change outside this folder (for example a new column in the data, or a root README edit), do not make it. Tell the user what is needed so they can pass it to the right person.

## Git

- Work only on the `machine-learning` branch. Never commit to `main` directly.
- Do not commit changes outside `machine-learning/`. The exception is a shared file (`pyproject.toml`, `uv.lock`, root `README.md`) the user explicitly asked you to change. Commit `pyproject.toml` and `uv.lock` together.
- Never force-push or rewrite pushed history. Never rebase. Push only when the user asks.
- Commit messages: one short imperative subject line ("Add X"), no attribution or co-author lines.

### Sharing my work (commit, push, upload, send to GitHub)

Any request that is even vaguely about committing, pushing, saving to GitHub, uploading, sharing, publishing or "letting the teammate see it" means this whole procedure. The user will not use exact words and should not have to. Never do only part of it (for example a lone commit or a push to the branch alone), and never ask which git steps they want. Run all of this without asking for more:

1. Check `git status`. If anything outside `machine-learning/` changed, stop and tell the user.
2. Commit everything pending in `machine-learning/` (one commit per logical change, messages as below).
3. `git fetch`, then `git merge origin/main` into `machine-learning`. On a conflict, stop and tell the user. Do not guess.
4. `git push origin machine-learning`, then `git push origin machine-learning:main`. After step 3 the second push is a fast-forward of `main`. If it is rejected, fetch and go back to step 3. Never force it.
5. Report what was pushed in one or two lines.

### Getting the teammate's work (pull, sync, update, "what did Andrea do")

Any vague request to get, update, sync, or see what the teammate did means: `git fetch`, then `git merge origin/main` into `machine-learning`, and report what came in (files changed under `data/`). On a conflict, stop and tell the user.
