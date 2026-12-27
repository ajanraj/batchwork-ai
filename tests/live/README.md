# Live provider acceptance

These tests create real provider jobs and can incur charges. Set `BATCHWORK_RUN_LIVE=1`, configure the provider credentials, and choose only the models you want to test. For example, the following values enable a subset of the matrix.

```text
BATCHWORK_LIVE_OPENAI_TEXT_MODEL=gpt-6-luna
BATCHWORK_LIVE_OPENAI_EMBEDDINGS_MODEL=text-embedding-3-small
BATCHWORK_LIVE_GOOGLE_IMAGES_MODEL=gemini-nano-banana-3
BATCHWORK_LIVE_OPENAI_IMAGES_MODEL=gpt-image-2.6-flare
BATCHWORK_LIVE_XAI_IMAGES_MODEL=grok-imagine-image-2.0
```

For Azure, set `BATCHWORK_LIVE_AZURE_TEXT_MODEL` to your deployment name. Supply `AZURE_API_KEY` or `AZURE_OPENAI_API_KEY` and either `AZURE_RESOURCE_NAME` or a full `AZURE_BASE_URL`.

Use `BATCHWORK_LIVE_<PROVIDER>_<MODALITY>_MODEL` for each case. The suite covers eight text, three embedding and three image jobs. Each case skips if its model variable is missing. Run `uv run pytest tests/live` to test the configured cases.
