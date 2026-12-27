# OpenAI Build Week — judge demo

This is the **Developer Tools** demo we submitted to [OpenAI Build Week](https://openai.devpost.com/). It installs [Batchwork from PyPI](https://pypi.org/project/batchwork-ai/), so you can try it without building the main project.

Both demos send four prompts to OpenAI. The same Python API and CLI work with Azure OpenAI, Anthropic, Google Gemini, Groq, Mistral, Together AI and xAI. See the [provider guide](https://batchwork.ajanraj.com/docs/providers) for the workloads each supports.

## Setup

You’ll need Python 3.11 or later and [uv](https://docs.astral.sh/uv/) on macOS, Linux or Windows.

```bash
cd hackathon
uv sync --upgrade-package batchwork-ai
cp -n .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Both demos submit real, billable requests to `gpt-5.4-nano`. The job may finish in minutes, but OpenAI allows up to 24 hours. Stopping the demo leaves the remote job running.

## Run the CLI demo

Submit the prompts once. Use the name `demo` to check the job later and fetch the results when it finishes.

```bash
uv run --env-file .env batchwork submit text prompts.txt \
  --model openai/gpt-5.4-nano --name demo
uv run --env-file .env batchwork status demo
uv run --env-file .env batchwork results demo
```

You can also submit, wait and print the results with one command. Running it after the example above creates a second batch.

```bash
uv run --env-file .env batchwork run text prompts.txt --model openai/gpt-5.4-nano
```

The CLI shows a summary in a terminal. Redirect output to get JSON or JSONL. Use `uv run batchwork list` to find saved jobs and `uv run batchwork --help` to explore the commands.

### Or install the CLI globally

To use Batchwork outside this project, install the tool and set `OPENAI_API_KEY` in your shell.

```bash
uv tool install batchwork-ai

batchwork run text prompts.txt --model openai/gpt-5.4-nano
```

If you interrupt `run`, use `batchwork list` to find the job and `batchwork results JOB` to fetch its output.

## Run the Python demo

```bash
uv run --env-file .env python demo_package.py
```

The script prints the job’s status as it polls, then matches each answer to its prompt by `custom_id`.

The [classification guide](https://batchwork.ajanraj.com/docs/guides/classification) shows a larger run. Classifying 300 public YouTube comments cost about $0.007 in July 2026.

## How Codex and GPT-5.6 built this project

The entire package was built in the Codex CLI with **GPT-5.6-sol** (with GPT-5.6-luna and GPT-5.6-terra subagents) over roughly five days. The main session — where the core functionality was built — is the one referenced by the `/feedback` session ID in the submission form (Codex session `019f67dd-3cab-75b1-b125-cf7f7d10dbf4`, ~55 prompts over three days). Its arc:

1. **Plan.** Starting prompt: port an existing TypeScript batch SDK to Python with complete parity. Codex split read-only discovery across three parallel Explore subagents (API surface, behavior, packaging), then ran a structured interview to lock every product decision — no assumptions — before producing the plan.
2. **Implement.** GPT-5.6-sol implemented the full package: seven provider adapters, text/embedding/image workloads, normalized jobs/results/usage/errors, stores, polling, and signed webhooks. A subagent migrated type checking from mypy to ty with nothing suppressed.
3. **Harden.** Repeated automated-review loops surfaced and fixed real P1/P2 issues: SSRF protection on injected media transports, Together's presigned upload protocol, credential-stripping on borrowed HTTP clients, Google inline embedding result parsing, webhook retry semantics, and timeout edge cases.
4. **Verify live.** Codex tested against real OpenAI and Gemini keys, ran the 300-comment classification evaluation end to end (90.3% accuracy, ~$0.007), and reproduced it from a clean temporary uv project installing only the published wheel.
5. **Ship.** Codex drove repo creation, PyPI trusted-publishing setup, the docs site, and Cloudflare Pages deployment.

Later GPT-5.6 sessions in the same workspace built the rest of the product, end to end: the `batchwork` CLI (submit/run/status/wait/results/cancel, the schema-versioned machine output contract, the SQLite job registry, TOML profiles, the exit-code catalog), the `batchwork-ai` Agent Skill, the documentation site, and the CI release pipeline. Codex handled the breadth (seven providers × three modalities × serialization quirks, plus a full CLI surface) that would normally make a project like this a multi-week effort; the human role was direction, review feedback, and live-key approval.

## Where key decisions were made

- **Provider-neutral core, vendor adapters:** all serialization quirks isolated per provider, decided during the planning interview.
- **Security as a feature:** SSRF-pinned media fetching, signed webhooks, and credential hygiene came out of the Codex review loops rather than being bolted on later.
- **Agent-first CLI:** machine schema versioning, never auto-retrying acceptance-ambiguous submissions, and explicit spend guards were designed for coding agents as first-class users.
