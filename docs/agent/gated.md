# Agent guide: gated models

Read this only when a target is gated (UMA, eSEN, ...) or the sweep reports `skipped_gated`.

Section numbers refer to the agent guide files: ground rules and §0–2, §7 in `docs/agent/basics.md`; §3–4 `docs/agent/workflows.md`; §5 `docs/agent/gated.md`; §6 `docs/agent/compile.md`; §8 `docs/agent/recovery.md`; §9 `docs/agent/install.md`; §9.6 `docs/agent/hpc.md`; §10 `docs/agent/recipes.md`. The entry point is `AGENTS.md`.

## 5. Gated and open models

Check `gated`, `license_url` and `weights` in `models.json` before fetching:

- **Open models** (`gated: false`, most of them): weights are `bundled` in the
  framework package, `auto-download`ed by name on first use, or `on-demand-hf`
  from the Hugging Face Hub. No token needed.
- **Gated models** (`gated: true`: all UMA variants and eSEN-30M-OAM): the user
  must (1) accept the license at the model's `license_url` with their own
  Hugging Face account (`https://huggingface.co/facebook/UMA`,
  `https://huggingface.co/facebook/OMAT24`) and (2) make a read token available,
  preferably with `hf auth login` in their own terminal (alternatives:
  `HF_TOKEN_PATH`, `OMM_HF_TOKEN_FILE`, `HF_TOKEN`). This repository never
  redistributes gated weights. Without an accepted license or a token the
  download fails by design.

**When a gated model is requested:** check only whether a token is available,
never read or print it:
`python3 -c "import sys; sys.path.insert(0, 'scripts'); from setup_survey import token_source; print(token_source())"`
(with `$OH_MY_MLIP_HOME` as the working directory). If it prints `none`, stop
the gated targets only (install the others meanwhile), give the user each
`license_url` and the steps in `docs/hf_token.md`, and ask them to log in
themselves (in Claude Code: `! hf auth login` in the prompt). Never ask them to
paste a token into the conversation or onto a command line. Resume when the
check prints a source. HTTP 401 or 403 on the fetch means the license or access
request is not approved yet for that account: show the `license_url` again and
do not retry in a loop. Full flow: `docs/gated_models.md`.
