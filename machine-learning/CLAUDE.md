# Claude Code instructions: machine-learning

This folder is Claude's workspace. A teammate works on `data/` with a different agent (Codex), so the boundary below is strict.

## Write boundary

- Create, edit, move, or delete files **only inside `machine-learning/`**.
- Reading any other folder is allowed (`data/`, `challenge-data/`, `challenge-rules/`, the root `README.md`), for example to understand data formats or competition rules.
- Never modify anything outside this folder, including the root `README.md`, `.gitignore`, and `LICENSE`. This applies to Bash commands too (redirects, `sed -i`, `mv`, `rm`, scripts that write elsewhere).
- Model outputs, caches, and temporary files go inside this folder or the scratchpad, not in `data/`.
- If a task needs a change outside this folder (for example a new column in the data, or a root README edit), do not make it. Tell the user what is needed so they can pass it to the right person.

## Git

- Work on the `machine-learning` branch.
- Do not commit changes outside `machine-learning/`.
