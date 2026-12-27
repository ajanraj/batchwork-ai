# Changelog

All notable changes to `batchwork-ai` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

## [0.4.1] - 2026-12-27

- Gemini 4 and Helium batches now keep Google Search and other built-in tools alongside your own functions. The Pro and Flash `-latest` aliases also keep both. Use [the follow-up example](https://batchwork.ajanraj.com/docs/providers/google#continue-after-a-search-and-a-function-call) to send the full signed response back to Gemini. Batchwork omits sampling settings Gemini 4 and Helium ignore and catches unsupported `cachedContent` before upload.
- GPT Image 2.6 Flare and Sunburst now accept `complexity`, SVG output and animated GIFs for generation and edits. Use `frameCount` and `frameDurationMs` to control an animation. SVG and GIF output require OpenAI project access.
- Image edits accept the same option names as generation. Existing OpenAI edit options still work, including `n` and `size`. The CLI counts all requested variations before upload. It saves GIFs as `.gif` and records SVG files as `image/svg+xml` in the manifest, keeping the `.bin` extension.
- Updated the [provider examples](https://batchwork.ajanraj.com/docs/providers) and switched the OpenAI demo to GPT-6 Luna.

## [0.4.0] - 2026-12-27

Check token usage in the terminal, review saved jobs offline and use newer model options across all eight providers. Batchwork still supports Python 3.11 and later. JSON and JSONL output keep schema version 1.

### CLI and local jobs

- `status` and `wait` show the provider’s token counts. `results` adds up usage across successful requests and marks incomplete counts as partial. `run` prints one summary and prefers the provider’s total, even if it arrives during result collection. [#36](https://github.com/ajanraj/batchwork-ai/issues/36)
- `batchwork --human list` shows saved counts without contacting the provider. A complete result download can fill in missing usage in any output mode. An invalid token count no longer hides an otherwise successful result.
- The CLI backs up registry versions 1 through 3 before upgrading to version 4. Existing jobs keep their IDs and aliases. Run `status` or `results` to populate usage for an older job.
- Two CLI processes can now open a new registry at the same time without mistaking a concurrent setup for an unversioned database.
- Direct recovery commands keep your connection overrides and use `--no-profile` to avoid picking up credentials from a different default profile.
- Interrupting `wait` while the CLI connects or reads a response stops local polling and prints the command to resume it. The remote job keeps running.

### Provider changes

- **OpenAI** supports GPT-6 reasoning controls and custom dimensions for GPT Image 2 generation and edits. Batchwork checks incompatible settings before upload.
- **Azure OpenAI** accepts Responses batches from the CLI and reads OpenAI options under `openai`. New jobs remember the resource used at submission. For jobs saved with `AZURE_RESOURCE_NAME` in 0.3.0, keep that variable set to the original resource. An authorization header skips automatic key lookup. Gateways that require both headers can still use an explicitly selected API key.
- **Anthropic** accepts a JSON schema through `outputFormat`. Recognized Claude 5 models use the updated output limits and omit unsupported sampling controls.
- **Google Gemini** can stream results from a file as well as read inline responses. Batchwork checks the 20 MiB inline limit and supports new embedding settings and image sizes.
- **Groq** accepts `includeReasoning`. Choose it or `reasoningFormat` for a given request.
- **Mistral** accepts embedding dimensions and output data types on compatible models.
- **Together AI** checks the 10 MB line limit and 100 MB upload limit locally, before sending any requests.
- **xAI** supports Chat Completions alongside the default Responses endpoint, accepts stored file IDs for image edits and video inputs, and recognizes `GROK_API_KEY` when `XAI_API_KEY` is absent.

### Documentation and tooling

- Reworked the [guides and API reference](https://batchwork.ajanraj.com/docs), including examples for all eight workloads, resuming jobs, handling webhook retries and interpreting usage.
- Updated the Python, demo and documentation dependencies, moved the site to Blume 2 and added Python 3.15 to CI alongside 3.11 and 3.14.

## [0.3.0] - 2026-09-20

This release adds five new batch modalities — image editing, moderation, audio transcription, audio translation, and video generation — plus Azure OpenAI Batch support for text deployments.

### Added

- `batch_image_edits()` and `submit|run image-edits` — batch image editing for OpenAI and xAI via `/v1/images/edits`. Source images are `BatchImageFileRef`/`BatchImageUrlRef` references with an optional `mask` on OpenAI; xAI accepts image URLs only and rejects masks and file IDs before any network request. Edited images land on `result.images` exactly like generation.
- `batch_moderations()` and `submit|run moderations` — batch content moderation for OpenAI (`omni-moderation-latest`, text + `image_urls`) and Mistral (text-only). Verdicts land on `result.moderation` as `BatchModeration` (`flagged`, `categories`, `category_scores`); Mistral's missing top-level flag is computed as "any category flagged".
- `batch_transcriptions()` and `submit|run transcriptions` — batch audio transcription for Groq, Mistral, and Together AI from hosted audio URLs, with `language` and `timestamp_granularities` support. Transcripts land on `result.text` with timestamped `result.segments` when requested.
- `batch_translations()` and `submit|run translations` — batch audio translation to English for Groq and Together AI. Mistral batches transcriptions but not translations and raises `UnsupportedProviderError`.
- `batch_videos()` and `submit|run videos` — batch video generation for xAI (Grok Imagine). Prompts go through `/v1/videos/generations`, with per-line routing to `/v1/videos/edits` and `/v1/videos/extensions` via `provider_options["xai"]` (`videoUrl`, `mode`, `referenceImageUrls`, `resolution`, `imageUrl`). Results land on `result.videos` as signed URLs that expire ~1h after completion; the CLI does not materialize videos. OpenAI's Videos API (Sora) is deliberately unsupported — it is deprecated and shuts down September 2026 — and Google's Veo models are not batch-compatible; both raise `UnsupportedProviderError`.
- Azure OpenAI Batch provider (`azure/<deployment>`) for Chat Completions, Responses, and legacy Completions text batches. Authenticates with an `api-key` header from `AZURE_API_KEY` or `AZURE_OPENAI_API_KEY`, resolves the resource from `AZURE_RESOURCE_NAME` or a base URL, and reads `provider_options` under the `openai` key.
- CLI: `submit` and `run` subcommands for all five new modalities with JSON, JSONL, constrained CSV, and text transports (text excluded for image edits); new `models.*` profile keys; `azure` provider and `videos`/`image-edits`/`moderations`/`transcriptions`/`translations` `modality` values in machine output.
- Machine output contract additions (schema version stays 1, additive): `moderation`, `segments`, and `videos` result fields.
- Registry schema version 3 with automatic backup-and-migrate for v1/v2 databases, widening provider/modality constraints for `azure` and the new modalities.
- `generated_videos` soft volume gate at 20 requested videos (`--allow-large-batch`).

### Changed

- The `batchwork-ai` Agent Skill is now version 0.2.0, covering the new modalities, Azure provider, and video/audio result guidance.

## [0.2.3] - 2026-07-23

### Changed

- Python `Batchwork` submissions now reject unsupported canonical settings, provider options, collisions, and non-empty unsupported submission-level batch metadata instead of silently discarding them. Empty metadata mappings are treated as omitted, and low-level body builders retain their explicit `strict` control.
- `BatchJob.wait()` now requires a positive finite polling interval and a finite non-negative timeout, and retries transient provider reads up to three total attempts while honoring bounded `Retry-After` delays.
- Terminal `BatchJob` snapshots are reused when retrieving results, avoiding redundant provider status requests.

### Fixed

- Malformed media `Content-Length` headers now fall back to the streamed-byte limit instead of leaking `ValueError`.
- xAI cancellation markers are normalized correctly, result pagination rejects repeated continuation tokens and duplicate result IDs, and a 10,000-page ceiling stops unique-token loops before another request.
- Unknown, missing, or malformed OpenAI-compatible and Mistral batch statuses now fail as non-retryable provider protocol errors instead of being treated as in progress.

### Security

- Intentionally hardened trusted custom provider base URLs: HTTPS is required except when an HTTP host is exactly `localhost` or a literal loopback IP; userinfo, query, and fragment components are rejected, and validation errors no longer echo rejected credential-bearing routing values.

## [0.2.2] - 2026-07-20

### Changed

- `batchwork list` human output now shows when each job was submitted and completed (UTC), in both the wide table and the narrow block layout. Machine output is unchanged; it already carried these timestamps.

## [0.2.1] - 2026-07-20

### Fixed

- Compressed provider responses (for example `Content-Encoding: gzip`) are no longer decompressed twice, which raised `httpx.DecodingError: incorrect header check` and made every affected request fail — including OpenAI file uploads during batch submission. The bounded response rebuild now drops the original `content-encoding` and `content-length` headers because the body is already decoded.

## [0.2.0] - 2026-07-20

This release adds the installable `batchwork` command-line tool and the portable Agent Skill, so batches can be submitted and managed from the terminal, from scripts, and by coding agents without writing Python.

### Added

- `batchwork` CLI installed with the package (`uv tool install batchwork-ai`), with `submit`, `run`, `status`, `wait`, `results`, and `cancel` for text, embedding, and image batches on all seven providers.
- Machine output contract (schema version 1): `--json` and `--jsonl` envelopes with snake_case keys, UTC timestamps, stable symbolic error codes, and stable process exit categories. The generated JSON Schema ships at `docs/public/schemas/batchwork-cli-v1.schema.json`.
- Local job registry: a private per-user SQLite database with immutable `bw_` record IDs, optional aliases, route-complete identity fingerprints, and `list`, `forget`, `prune`, and `registry check`/`registry reset --backup` commands.
- Non-secret TOML profiles (`config path`, `config validate`, `config show`) for model defaults, credential variable names, base URLs, and headers. Secrets stay environment-only.
- Input transports for creation commands: canonical JSON and JSONL, constrained CSV, and one-value-per-line text, with whole-source validation before any provider request.
- Explicit image materialization through `--output-dir`: atomic writes, deterministic filenames, a schema-v1 `manifest.json`, bounded HTTPS downloads, and no files without the flag.
- Soft volume gate (`--allow-large-batch`) above 10,000 requests, 50 MiB serialized upload, or 100 requested images, on top of the existing hard limits.
- Provider-neutral embedding settings and defaults in the Python API, including canonical `dimensions` support.
- The `batchwork-ai` Agent Skill (0.1.0), installable with `npx skills add ajanraj/batchwork-ai@batchwork-ai`, which teaches coding agents the CLI contract, authorization boundaries, and recovery flows.
- CLI documentation: quick starts, command selection, selectors, input formats, machine schema reference, exit catalog, and configuration/registry reference.

### Changed

- README and documentation now cover the CLI and Agent Skill alongside the Python API.

### Security

- Resolved credentials and secret headers are never persisted in configuration, the registry, or machine output; sensitive literal header names are rejected.
- Custom base URLs require HTTPS (loopback HTTP excepted) and reject userinfo, query, and fragment components.
- Image downloads revalidate redirect targets and resolved addresses, and never forward provider credentials or configured headers.

## [0.1.1] - 2026-07-18

First release published to PyPI as `batchwork-ai`.

### Added

- Typed async Python API for provider-native batch jobs on OpenAI, Anthropic, Google Gemini, Groq, Mistral, Together AI, and xAI.
- Text, embedding, and image batch workloads with normalized jobs, snapshots, results, usage, and errors correlated by `custom_id`.
- Messages, tools, structured content, and local/remote media inputs with safe media resolution.
- `BatchPoller`, in-memory and Upstash Redis stores, and signed completion webhooks for production polling.

## [0.1.0] - 2026-07-18

Initial tagged version; superseded by 0.1.1 for the PyPI name change.

[Unreleased]: https://github.com/ajanraj/batchwork-ai/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/ajanraj/batchwork-ai/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ajanraj/batchwork-ai/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ajanraj/batchwork-ai/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/ajanraj/batchwork-ai/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/ajanraj/batchwork-ai/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ajanraj/batchwork-ai/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ajanraj/batchwork-ai/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ajanraj/batchwork-ai/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ajanraj/batchwork-ai/releases/tag/v0.1.0
