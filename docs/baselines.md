# Baselines

**English** | [简体中文](zh/baselines.md)

Baseline policies support **Qwen3.6-27B** and **Qwen3.8-27B** on **BrowseComp-Plus** (830 search tasks), **Terminal-Bench 2.1** (89 code tasks), and **QwenClawBench v1.1** (100 working tasks). `self_context` handles dispatch; `benchmarks/baselines/` contains policy sources and adapters. See [native launch](native-launch.md) for Terminal-Bench / QwenClawBench jobs and [BCP CLM](bcp-clm.md) for its Docker backend.

## Sources and licenses

| Policy | Upstream | Source reference | License |
|---|---|---|---|
| Vanilla Harness | Project passthrough | `src/self_context/engine/proxy` | Apache-2.0 |
| SLA | [stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) | `1271183f6c73729d0c5e1602e12951fba59cf657` | Paper reference |
| CLM | [context-language-models](https://github.com/facebookresearch/context-language-models) | `648a48b2b2305624b58204288367026823911828` + packaged patch | CC BY-NC 4.0 |
| Spell | [spell](https://github.com/lukejoconnor/spell) | `29cc920158124747022a6e5bc607c59ffd1e89ff` + packaged changes | MIT |
| ACM | [agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) | `f06f90e728af8580a4515812425c1620144145a2` | MIT |
| Context-Folding | [FoldAgent](https://github.com/sunnweiwei/FoldAgent) | `58a2d6964ecebe99940529eace50a0558901b8a5` | Apache-2.0 |
| Self-Compact | [selfcompact](https://github.com/tianjianl/selfcompact) | `12958172dacb77e71883d189b40638f693cd20de` | MIT; retain NOTICE |
| Mem1 | [MEM1](https://github.com/MIT-MI/MEM1) | `7571dccad9cbabc95ac7f46de4998e48a5472a19` (inference-file/license reference) | MIT |

Keep component licenses and notices when redistributing. CLM's noncommercial terms apply to its fetched code and patch-derived implementation. Both memory-method directories include the shared SelfCompact dependency with its license and notice. First-party adapters use Apache-2.0; this does not change component restrictions.

## Acquire and check sources

From the release root with Python 3.12:

```sh
python scripts/vendor_baselines.py --verify
uv run --no-sync python -m pytest tests/test_baseline_sources.py -v

python scripts/vendor_baselines.py --fetch clm --destination external/clm
python scripts/vendor_baselines.py --fetch mem1 --destination external/mem1
python scripts/vendor_baselines.py --fetch folding --destination external/FoldAgent
```

CLM fetch checks out the pinned revision, applies `patches/local.patch` and checks file hashes. Folding fetch supplies the upstream checkout required by `verl`. MEM1's inference subset is already included; its fetch command copies the local files and license without network access. Fetching does not install dependencies or execute policy code.


## Runtime dependencies

Use separate environments where Harbor versions differ.

- **SLA:** standard-library adapter with Advisor and Worker prompts.
- **CLM:** Python `>=3.12,<3.14`, `harbor==0.16.1`, `litellm>=1.70,<2`, `tiktoken>=0.7`, `pyyaml>=6.0`. BCP retrieval uses packaged `self_context.engine.env_bcp`.
- **Spell:** install Clojure CLI and Java 21, then invoke `build_bundle.sh` to build Maven dependencies, AOT classes and a `jlink` runtime. Keep `upstream/data/pricing.edn` with the runtime resources and use the Maven pins in `upstream/deps.edn`. Supply the TB musl shim separately. JREs, JARs and built bundles are external assets.
- **ACM:** the sandbox requires mini-swe-agent **2.4.6**, litellm **1.86.2**, openai **2.53.0**, pydantic **2.12.5**, and jinja2. Stage the two payload modules before importing the actor; the offline installer also needs its source/wheel assets.
- **Context-Folding:** set `SELF_CONTEXT_FOLDAGENT_PATH` to the fetched FoldAgent checkout. Dependencies include `ray`, `tensordict`, `torch`, `transformers`, `numpy`, `omegaconf`, `aiohttp`, `httpx`, `pydantic`, `requests` and `unidiff==1.0.1`; consult upstream `requirements.txt` for ranges and resolve the full environment. Use `benchmarks/baselines/folding/run_bcp.py` for BCP, `benchmarks/baselines/folding/native_bridge_tb.py` for TB, and `benchmarks/baselines/folding/native_bridge_qc.py` for QC. Shared native CLI evidence handling lives in `benchmarks/baselines/context_policies/native_cli_evidence.py`.
- **Self-Compact / Mem1:** each directory includes its controller/bridge and shared policy dependencies. Runtime needs `httpx`, `transformers` and the selected tokenizer. Keep `official/selfcompact/evaluation/browsecomp.py` and `official/mem1_public/Mem1/inference/data_pipelines.py` in both roots: `run_bcp.py` reads them at runtime. The OpenClaw adapters require the build and patch checks described in [QwenClawBench](qwenclawbench.md).

### Environment inputs

Supply credentials at runtime, outside source assets and generated job configs. SPELL requires `OPENAI_API_KEY`.

| Variable | Meaning |
|---|---|
| `SELF_CONTEXT_MODEL_URL` | Full OpenAI-compatible chat-completions URL for controllers/bridges |
| `SELF_CONTEXT_API_BASE` | Model API base for SPELL and Folding |
| `BCP_SEARCH_URL` | BCP retrieval service base; SPELL passes it to Clojure as `SPELL_BCP_URL` |
| `SELF_CONTEXT_QWEN_TOKENIZER_ROOT` | Tokenizer directory prefix, **including a trailing separator**; lookup appends `model + '-FP8'` |
| `SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER` | Qwen2.5-7B-Instruct bookkeeping tokenizer, separate from the actor tokenizer |
| `SELF_CONTEXT_FOLDAGENT_PATH` | Fetched FoldAgent checkout |
| `SELF_CONTEXT_SPELL_BASELINE`, `SELF_CONTEXT_ENGINE`, `SELF_CONTEXT_TASKS830_JSONL`, `SELF_CONTEXT_PYTHON`, `SELF_CONTEXT_SPELL_JOBS`, `SELF_CONTEXT_SHIM` | SPELL adapter paths; use package roots, supplied task data and new output directories |
| `FOLD_ENDPOINT`, `FOLD_TOOL_WORKERS`, `FOLD_CPU_REQUEST` | Folding transport/thread-worker settings; these do not allocate a Pod |

## Limits and accounting

| Policy | Controls |
|---|---|
| SLA | One Worker lane, three trials per Advisor epoch. Advisor calls count toward usage. Evidence/result/report limits are 500/600 characters; task caps come from the harness. |
| Spell BCP | Depth 31 gives 30 chained calls; temperature 0, thinking off, window 131072. Legacy `--max-tokens` default is 4096; a run config can override it. |
| Spell native | Depth 100, shell timeout 600 seconds, output 32768, temperature 0.6, top-p 0.95, thinking on. |
| ACM BCP | `MAX_TURNS=30`, 30 external tools, auxiliary output cap 4096. Compression/retrieval calls contribute token usage under ACM's loop accounting. Native summarizer cap is also 4096. |
| Context-Folding BCP | 36 total model calls including branch/return, 30 external tools, output 1024, temperature 0, seed 100, thinking off, window 131072. Uses the packaged `toy_example.txt` demonstration. |
| Context-Folding native | 100 total calls including branches and auxiliary summaries, window 131072, output at most 32768; sampling comes from native requests. |
| Self-Compact / Mem1 | 100 total calls including probes, summaries and rejections; window 131072. BCP: 30 external tools, output 1024, thinking off. TB/QC: output 32768 and native request sampling. Self-Compact gates: minimum round 3, minimum context 40000 tokens, probe period 2. Summary requests share the output cap. Mem1 uses the initial prompt, latest response and newest tool observations; the adapter uses the configured actor model rather than a separate RL-trained checkpoint. |

CLM's BCP and native settings are listed below. Keep method-specific limits separate when constructing jobs.

## Installed-agent integration

ACM, SPELL and CLM use installed actors for native tasks. Their model backend is the supplied actor API endpoint.

### ACM payload

```python
from baselines.acm.resources import stage_payload
payload = stage_payload(output / "acm-payload")  # new directory
launch_environment["NATIVE_POLICY_PAYLOAD"] = str(payload)
# Import the actor only after setting its environment.
```

`NATIVE_POLICY_PAYLOAD` is read at import time by `harnesses.native.policy_agent`. The payload contains `harbor_acm.py` and `harbor_hooked_agent.py`; installation uploads them to `/tmp/mswea-config` and `/opt/harbor-acm-payload`, installs a `.pth` and checks imports. The actor also needs `NATIVE_MINISWE_SOURCE` and `HARBOR_AGENT_OFFLINE_BUNDLE`; job construction sets these from the profile.

`baselines.acm.resources.PAYLOAD_IMPORTS` lists required imports and `AGENT_PINS` lists pinned versions. Use `benchmarks/baselines/acm/policy.yaml`: `step_limit: 100`, `cost_limit: 0`, `agent_class: harbor_acm.AcmAgent`, `model_class: harbor_acm.AcmModel`, summary output 4096, actor temperature 0.6, top-p 0.95, output 32768 and `drop_params: true`.

### CLM installation and retrieval skills

```sh
python scripts/vendor_baselines.py --fetch clm --destination external/clm
python3.12 -m venv external/clm-venv
external/clm-venv/bin/python -m pip install -e external/clm
export PYTHONPATH="$PWD/external/clm/clm${PYTHONPATH:+:$PYTHONPATH}"
```

Use `clm_harness.clm_agent.harness:ClmAgent` from this checkout in its Harbor 0.16.1 environment.

`external/clm/clm/clm_harness/configs/bcp.yaml` defaults to `CLM_EDIT_GATE: shrink`, 500 steps, output 4096, temperature 0.7, top-p 0.95, command timeout 120, persistent bash, observation ceiling 60000, context budget 28672, reserve 2048, nudge ratios `0.25,0.5,0.75`, persistent nudge 0.9, retry-on-limit 6, retry margin 2048 and finalize nudges 3. It uses `ctx_hint: default`, `task_template: open_problems`, `cost_metric: flops` and `flops_model_key: 27b`.

The Qwen BCP launcher selects `--clm-config bcp` and overrides `max_steps=30`, `temperature=0`, `enable_thinking=false`, the BCP skill and model API base. Native TB/QC instead use 100 steps, temperature 0.6, top-p 0.95, output 32768, thinking on, `context_budget_tokens=32000`, `flops_model_key="27b"` and `cost_metric="usd"`.

Bind the retrieval URL into a staged skill for remote sandboxes:

```python
from baselines.clm.skills import stage_skill
skill = stage_skill(output / "clm-bcp-skill", launch_environment["BCP_SEARCH_URL"])
actor_kwargs["skill_dirs"] = str(skill)
```

`stage_skill` copies five source/prompt files and binds the URL in that copy. It rejects credential-bearing URLs and existing destinations. CLM mounts the skill under `/tmp/harbor_skills/<directory-name>`, adds it to PATH and injects `SKILL.md`.

Alternatively, set host `BCP_SEARCH_URL` **before constructing** `ClmAgent` and pass `skill_env_keys="BCP_SEARCH_URL"`. Merely setting the host variable does not forward it into the sandbox. Unstaged `_bcp_call.py` also requires `BCP_SEARCH_URL` when imported or executed.

### SPELL resources

```python
from baselines.spell.resources import validate_resources
validate_resources(launch_environment, bundle_path)
```

Supply a built bundle, `SELF_CONTEXT_SHIM` directory containing `musl_shim.sh`, `SELF_CONTEXT_API_BASE` and `OPENAI_API_KEY` before resolving the actor: the adapter reads the shim and API base at import time. The shim is required even for glibc tasks, where it is a no-op. Pass `bundle_path` through actor kwargs for a custom bundle location.

Native jobs use **`harnesses.native.spell_agent:SpellTBAgent`**, the wrapper that retains request/response files and traces. `build_installed_job` selects it automatically and enables tracing.

## Memory-method runner help

```sh
for method in selfcompact mem1; do
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/src:$PWD/benchmarks/vendor/bcp/src:$PWD/benchmarks/baselines/$method" \
  BCP_ROOT="$PWD/benchmarks/vendor/bcp" \
  python3.12 "benchmarks/baselines/$method/run_bcp.py" --help
done
```

## Context-Folding bookkeeping tokenizer

Download the seven tokenizer/license/config files for `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` and set the path before importing a Folding runner:

```sh
python -B scripts/download_tokenizers.py --tokenizer folding_bookkeeping \
  --output-dir "$PWD/aux-tokenizers"
export SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER="$PWD/aux-tokenizers/Qwen/Qwen2.5-7B-Instruct"
```

Folding bookkeeping and actor delivery use different tokenizers. See [auxiliary assets](datasets.md#auxiliary-tokenizer-assets) for selected files and BCP retrieval tokenizer setup.
