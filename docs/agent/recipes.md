# Agent guide: recipes, plugin and MCP server

Read this only for a whole-job request (plan, approval, evidence) or when you use the MCP server.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 10. Recipes — from request to plan, approval, run and evidence

`recipes/` has one workflow per kind of request. Each follows the same six stages
(ask, plan, approve, execute, verify, out of scope — defined in
`recipes/README.md`) on top of the sections above, and ends with the helpers that
are planned but not implemented yet. Read the section here, then the recipe for
the request at hand:

| Request | Section | Recipe |
|---|---|---|
| install / verify envs | §9 | `recipes/setup.md` |
| single point / relaxation | §3A | `recipes/run.md` |
| CatBench | §3B | `recipes/catbench.md` |
| fine-tuning | §3C | `recipes/finetune.md` |
| distillation | §3D | `recipes/distill.md` |

Claude Code reaches a recipe through `skills/<name>/SKILL.md`; Codex and other
agents through the table above. Recipe text is not copied here or into the
skills (`tests/test_onramp_contract_no_dup.py`, `tests/test_recipe_contract.py`).

To test a different checkout than the installed plugin: in Claude Code, start
with `claude --plugin-dir <checkout>` and set `OH_MY_MLIP_HOME` to the same
checkout; in Codex, start inside that checkout so its `AGENTS.md` is read. A
session started without either uses the installed plugin, and its results say
nothing about the other checkout (`recipes/README.md`).

A recipe explains and calls; it does not duplicate what executable files own.
Package sets and their order live in `install.sh` with `envs/<env>.yml` and
`envs/<env>.build.sh`; run commands live in the generators under `scripts/` and
the files they write; the agent supplies the scientific inputs (models, data,
targets, budget). A failure those files do not handle is reported as failed and
fixed by changing the owning file, never by installing or upgrading packages
inside an env during a job.

### Plugin and MCP server

The **Claude Code plugin** (`.claude-plugin/` + `skills/`) adds
`/oh-my-mlip:setup`, `/oh-my-mlip:run`, `/oh-my-mlip:catbench`,
`/oh-my-mlip:finetune` and `/oh-my-mlip:distill`. The skills only point here and
to the recipes; model facts stay in `models.json`.

The **MCP server** (`python -m oh_my_mlip.mcp_server`) is optional: it offers the
same registry information and run/install entry points as typed tools, as a thin
adapter (see `oh_my_mlip/mcp_server.py`). Launch it from an interpreter with
`requirements-mcp.txt` installed, with `OH_MY_MLIP_HOME` exported. Every tool
answers `{"ok": true, ...}` or `{"ok": false, "error": ...}`; `install_model`
only reports the command (a build is launched and polled per §9.4), and
`verify_model` is the done-check. `run_relax` and `run_catbench` start a job
and return at once with a `job_id` and a log path (the job runs in its own
process under `$OH_MY_MLIP_HOME/.mcp_jobs/`, stopped after `timeout_s`); poll
`job_status(job_id)` with a pause between calls until it reports `done`
(with `result`), `failed` or `timeout`.

| Section | MCP tool |
|---|---|
| §0–1 registry and layout | `list_models` |
| §0 one model's `resolve()` dict | `describe_model` |
| §5 gated / weights status | `model_status` |
| §1, §6 is an env installed / the command that builds it | `install_model` |
| §9.4 verify an install on the GPU | `verify_model` |
| §3A single point | `run_singlepoint` |
| §3A relaxation | `run_relax` |
| §3B CatBench across models | `run_catbench` |
| a started relaxation or CatBench job | `job_status` |
