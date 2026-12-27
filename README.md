# Batchwork

![Batchwork for Python](https://batchwork.ajanraj.com/og-image.png)

Run AI batch jobs from Python or the command line. Submit a file of prompts, close your terminal, and come back for the results. Batchwork keeps track of the provider job ID and matches answers to your inputs even when they arrive out of order.

Batchwork works with OpenAI, Azure OpenAI, Anthropic, Google Gemini, Groq, Mistral, Together AI and xAI. Each job runs on the provider’s batch API. Eligible requests can cost up to 50% less than synchronous requests, depending on the model and provider.

The Python client handles messages, tools, media, polling, usage and errors. You can also run a persistent poller and receive signed webhooks. The package needs no provider SDKs or JavaScript runtime.

[Read the documentation](https://batchwork.ajanraj.com) or [compare the eight providers](https://batchwork.ajanraj.com/docs/providers).

## Installation

Use Python 3.11 or newer. Install the package with uv or pip.

```bash
uv add batchwork-ai
# or
pip install batchwork-ai
```

Set the API key for the provider you plan to use. The examples below use OpenAI.

```bash
export OPENAI_API_KEY="..."
```

See [Configuration](https://batchwork.ajanraj.com/docs/configuration) for every provider credential, endpoint override, model format, and batch limit.

### Command-line tool

Installing the package also gives you the `batchwork` command. If you only need the CLI, install it as a standalone tool.

```bash
uv tool install batchwork-ai
batchwork --version
```

Make a file named `prompts.txt` with one question per line. The following commands submit a real batch, which can incur charges. Replace `BW_RECORD_ID` with the ID printed by `submit`.

```bash
batchwork submit text prompts.txt --model openai/gpt-6-luna
batchwork list
batchwork status BW_RECORD_ID
batchwork results BW_RECORD_ID
```

In the terminal, `status` and `wait` show token counts when the provider reports them. `results` sums usage across successful requests. Use `batchwork --human list` to see saved counts offline.

For a script, stream one JSON record per line.

```bash
batchwork --jsonl --quiet run text requests.jsonl --model openai/gpt-6-luna
```

Put global flags like `--jsonl`, `--profile` and `--quiet` before the command. Machine output uses schema version 1. Save the first job record and capture stdout, stderr and the exit code separately. If the connection drops during submission, check whether the provider accepted the job before you try again. A second submission can incur a second charge.

The optional `batchwork-ai` Agent Skill explains how to resume interrupted jobs and when to ask before spending money.

```bash
npx skills add ajanraj/batchwork-ai@batchwork-ai
```

See the [CLI guide](https://batchwork.ajanraj.com/docs/cli), [configuration and registry reference](https://batchwork.ajanraj.com/docs/reference/cli-configuration-registry), [machine schema](https://batchwork.ajanraj.com/docs/reference/cli-machine-schema), and [exit catalog](https://batchwork.ajanraj.com/docs/guides/cli-exits).

## Python quick start

```python
import asyncio

from batchwork import BatchRequest, Batchwork


async def main() -> None:
    async with Batchwork() as client:
        job = await client.batch(
            model="openai/gpt-6-luna",
            requests=[BatchRequest(custom_id="hello", prompt="Say hello")],
        )
        print(job.provider, job.id)
        await job.wait(timeout=3600)

        for result in await job.collect():
            print(result.custom_id, result.text)


asyncio.run(main())
```

Once the provider accepts your batch, `client.batch()` returns a `BatchJob`. Save its provider and ID. A job can take minutes or up to 24 hours. If the one-hour wait times out, [resume the same job](https://batchwork.ajanraj.com/docs/guides/jobs) to avoid submitting it twice.

The same client can transcribe a recording. Inside the `async with` block, use an audio URL Groq can fetch.

```python
from batchwork import BatchTranscriptionRequest

job = await client.batch_transcriptions(
    model="groq/whisper-large-v3",
    requests=[
        BatchTranscriptionRequest(
            custom_id="call-1",
            audio_url="https://example.com/call-1.mp3",
        )
    ],
)
```

Write model names as `provider/model`. Match each result to its request by `custom_id`.

## Providers

| Provider | Text | Embeddings | Image generation | Image edits | Moderation | Transcription | Translation | Video |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenAI | Yes | Yes | Yes | Yes | Yes | No | No | No |
| Azure OpenAI | Yes | No | No | No | No | No | No | No |
| Anthropic | Yes | No | No | No | No | No | No | No |
| Google Gemini | Yes | Yes | Yes | No | No | No | No | No |
| Groq | Yes | No | No | No | No | Yes | Yes | No |
| Mistral | Yes | Yes | No | No | Yes | Yes | No | No |
| Together AI | Yes | No | No | No | No | Yes | Yes | No |
| xAI | Yes | No | Yes | Yes | No | No | No | Yes |

A model that can read an image may only return text. The [provider overview](https://batchwork.ajanraj.com/docs/providers) lists which models accept images, PDFs, text files and audio, along with batch limits and credentials.

## Optional Redis store

Install the Upstash integration if your poller needs to keep its state across restarts.

```bash
uv add "batchwork-ai[redis]"
# or
pip install "batchwork-ai[redis]"
```

The base package does not import or require `upstash-redis`.

## Documentation

- [Installation](https://batchwork.ajanraj.com/docs/installation)
- [Configuration](https://batchwork.ajanraj.com/docs/configuration)
- [Jobs](https://batchwork.ajanraj.com/docs/guides/jobs)
- [Results](https://batchwork.ajanraj.com/docs/guides/results)
- [Text, embeddings, and other modalities](https://batchwork.ajanraj.com/docs/modalities/text)
- [Provider overview](https://batchwork.ajanraj.com/docs/providers)
- [Polling and webhooks](https://batchwork.ajanraj.com/docs/guides/server)
- [Stores](https://batchwork.ajanraj.com/docs/guides/stores)
- [Security](https://batchwork.ajanraj.com/docs/guides/security)
- [Examples](https://batchwork.ajanraj.com/docs/examples)
- [Public API](https://batchwork.ajanraj.com/docs/api)
- [FAQ](https://batchwork.ajanraj.com/docs/faq)

## Built with Codex and GPT-5.6

The original version of Batchwork was built entirely in the OpenAI Codex CLI with GPT-5.6 during [OpenAI Build Week](https://openai.devpost.com/) in July 2026. That release covered seven providers and three types of work. It included the Python library, CLI, local registry, machine output, Agent Skill, tests and documentation site.

Codex worked through the design in an interview, implemented the adapters, reviewed the security controls, checked the integrations against live APIs and managed the PyPI and documentation releases. The [Build Week demo](hackathon/README.md) tells the story and includes a self-contained project for the judges.

## License

[MIT](https://opensource.org/licenses/MIT) © [Ajanraj](https://github.com/ajanraj)

## Acknowledgements

Inspired by [Hayden Bleasel's Batchwork](https://github.com/haydenbleasel/batchwork).
