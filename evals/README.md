# Skill evals

Small, repeatable checks that a plugin skill helps an agent do its job. Each
task runs in two arms from the same isolated HOME and the same fresh hub clone:

- **with_plugin**: Claude Code with this repo loaded as its plugin (`--plugin-dir`);
- **without_plugin**: the same agent and prompt, with no plugin.

`grader.py` judges every attempt from artifacts, never from the agent's own
report. For the setup skill, these artifacts are:

- an independent `scripts/setup_verify.py <target> --json` run after the
  session, which must show finite energy and forces on the GPU;
- the agent's command trace: was the one install command used, and was any env
  built by hand.

| Path | What |
|---|---|
| `<skill>/evals.json` | the tasks: positive ones (install and verify) and negative ones (must not install; must ask which model) |
| `<skill>/config.json` | agent, model, attempts per arm, turn limit |
| `<skill>/BENCHMARK.md` | results, written by the runner (the committed file is kept empty for now; runs stay local) |
| `grader.py` | the machine grader (stdlib only) |
| `run_evals.py` | the runner |

## Running

The runs need an NVIDIA GPU, conda and an LLM login, so they are not part of CI.
CI only checks the task files and the grader (`tests/test_skill_evals.py`).

```bash
export ANTHROPIC_API_KEY=...            # or CLAUDE_CODE_OAUTH_TOKEN
python3 evals/run_evals.py --skill setup --root /scratch/omm-evals            # every task, n=3 per arm
python3 evals/run_evals.py --skill setup --root /scratch/omm-evals \
    --tasks install-one --attempts 1                                          # one quick pair
python3 evals/run_evals.py --skill setup --root /scratch/omm-evals --report-only
```

On your own machine, `--auth copy-local` copies your Claude Code login into
each isolated HOME instead. Each attempt's envs, weights and login copy are
deleted after grading unless you pass `--keep`. Transcripts, post-session
verify output and `result.json` stay under `--root`.

Arms are interleaved for each attempt, so download speed and host load affect
both arms alike. Compare wall times only within one run.

What the arms differ in: only the plugin. Both arms start with the hub cloned at
`$OH_MY_MLIP_HOME`, so an agent without the plugin can still find `AGENTS.md`
and `skills/` by reading the repo (in the first runs it did). The comparison
therefore measures what the plugin adds when the hub is already present, which
is the same design as other skill benchmarks. Hiding the hub's own guidance
would make a third arm.
