# Data workspace boundaries

This directory is the Codex-owned workspace for data-related work in this repository.

## Allowed

- Read files anywhere in the repository when needed for context, interfaces, schemas, or coordination.
- Create, edit, rename, move, and delete files only within the `data/` directory and its descendants.
- Run read-only commands against files outside `data/`.

## Prohibited

- Do not modify, create, rename, move, or delete any file or directory outside `data/`.
- Do not run formatters, generators, tests, build tools, or scripts that write caches, artifacts, lockfiles, logs, or other output outside `data/`.
- Do not change repository-wide configuration, Git metadata, branches, commits, tags, or hooks as part of data work.
- Do not discard or overwrite another collaborator's changes.

If completing a task requires a change outside `data/`, stop and ask the user to make or explicitly authorize that change. Suggestions and proposed patches for files outside `data/` may be described in chat, but must not be applied.
