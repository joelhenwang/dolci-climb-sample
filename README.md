# climb-local

`climb-local` is a single-machine, resumable pipeline for:

- scanning `.jsonl.zst` pretraining corpora
- chunking records with GPT-2 token boundaries from `tiktoken`
- embedding chunks with a semantic embedder
- clustering the resulting vectors
- materializing clustered chunk shards
- running a small CLIMB-like mixture search with proxy language models

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m climb_local scan --input-dir /path/to/corpus --work-dir ./artifacts
python -m climb_local chunk --work-dir ./artifacts
python -m climb_local embed --work-dir ./artifacts --backend hash
python -m climb_local cluster-fit --work-dir ./artifacts
python -m climb_local cluster-assign --work-dir ./artifacts
python -m climb_local materialize --work-dir ./artifacts
python -m climb_local search --work-dir ./artifacts
```

The `hash` embedder exists for testing and smoke runs. For real use on ROCm/PyTorch, install the optional `ml` dependencies and use the default embedding backend.
