# hermes-rheo for AI coding assistants

These files teach an AI coding assistant to use hermes-rheo instead of
writing its own parsing, FFT, shifting or fitting code for rheological
data. They are plain Markdown and work with any assistant that accepts
skill or instruction files (GitHub Copilot, Claude, Cursor, Codex,
Databricks Genie Code, chat assistants).

| File | Content | Loaded |
|---|---|---|
| [`skills/hermes-rheo/SKILL.md`](skills/hermes-rheo/SKILL.md) | **Skill** in the [Agent Skills](https://agentskills.io) format: data model, readers, task-to-tool table, recipes, export, plot helpers and common problems. | When a task involves rheological data |
| [`project_instructions.md`](project_instructions.md) | **Project instructions** template: libraries, installation, data locations, conventions. | In every conversation in the project |
| [`user_instructions.md`](user_instructions.md) | **Personal instructions** template: your work, data paths, plot and response style. | In every conversation you start |

The skill holds the API details; the instruction files hold short rules.
Fill in the `<angle brackets>` in the templates before use.

## Where to put the files

Locations at the time of writing; check your tool's documentation.

| Tool | Skill | Project instructions | Personal instructions |
|---|---|---|---|
| GitHub Copilot (VS Code, CLI) | `.github/skills/hermes-rheo/SKILL.md` or `~/.copilot/skills/hermes-rheo/SKILL.md` | `.github/copilot-instructions.md` or `AGENTS.md` | VS Code user instructions |
| Claude Code | `.claude/skills/hermes-rheo/SKILL.md` or `~/.claude/skills/hermes-rheo/SKILL.md` | `CLAUDE.md` | `~/.claude/CLAUDE.md` |
| Cursor | project rule in `.cursor/rules/` | `AGENTS.md` or a project rule | *User Rules* in settings |
| Codex and other `AGENTS.md` tools | the tool's skills folder, or a reference to `SKILL.md` in `AGENTS.md` | `AGENTS.md` | global `AGENTS.md` |
| Databricks Genie Code | `/Users/<email>/.assistant/skills/hermes-rheo/SKILL.md` or `/Workspace/.assistant/skills/hermes-rheo/SKILL.md` (all users) | `/Workspace/.assistant_workspace_instructions.md` | `/Users/<email>/.assistant_instructions.md` |
| Chat assistants | upload `SKILL.md` as a project file or skill | project instructions | custom instructions |

- Keep the folder name `hermes-rheo` and the `name` and `description`
  fields of the skill: the assistant uses the description to decide when
  to load it.
- Most tools load new or edited files only in a new conversation.
- To keep the skill up to date, point the tool at a clone of this
  repository and `git pull`.
