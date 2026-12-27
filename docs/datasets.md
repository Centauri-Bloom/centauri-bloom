# Datasets & Corpus Mixtures

Bloom pretraining corpora are versioned mixtures defined in [`bloom/pretrain/sources.py`](../bloom/pretrain/sources.py) and compiled into hash-verified token shards (`manifest.json`, `tokenizer.json`, and `*.bin` shards) via `python -m bloom.pretrain.build_data`.

## Pretraining mixtures

### `s4` (default in `build_data`)
- FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`): 72%
- Cosmopedia v2 (`HuggingFaceTB/smollm-corpus`): 8%
- FineMath 4+ (`HuggingFaceTB/finemath`): 8%
- Stack Exchange (`donfu/oa-stackexchange`, filtered): 4.5%
- Generated arithmetic: 3.5%
- GoodWiki (`euirim/goodwiki`, category-filtered): 3%
- TinyStories (`roneneldan/TinyStories`): 1%

### `s5` (used for Bloom Text 0.4 Session 5)
- FineWeb-Edu: 62%
- English Wikipedia (`wikimedia/wikipedia`, `20231101.en`, filtered for stubs/lists/disambiguations): 12%
- Cosmopedia v2: 7%
- FineMath 4+: 7%
- YouTube-Commons transcripts (`PleIAs/YouTube-Commons`, educational transcripts, not comments): 4.5%
- Stack Exchange Q&A: 4%
- Generated arithmetic: 2.5%
- TinyStories: 1%

At the default 2.0B token shard budget, a 12% Wikipedia share represents ~240M token slots rather than a full pass over Wikipedia. **Do not rebuild `s5` just to continue training** when the exact `s5` shard dataset is available; matching `manifest.json` enables exact cursor-resume.

## Published `s5` training shards

The exact pre-tokenized `s5` shards used for Bloom Text 0.4 Session 5 are published in two places. Use either copy when you want exact cursor-resume. Rebuilding `s5` from upstream Hugging Face sources is not an exact substitute: the builder follows the latest upstream revision, and a changed `manifest.json` makes the trainer reset data cursors unless the run is an intentional data switch.

- **Kaggle:** attach [`westonrosch/bloom-100m-shards-s5`](https://www.kaggle.com/datasets/westonrosch/bloom-100m-shards-s5) as notebook input. This remains the Kaggle training path.
- **Hugging Face mirror:** [InterstellarNerd8760/bloom-shards-s5](https://huggingface.co/datasets/InterstellarNerd8760/bloom-shards-s5). Download with:

```sh
hf download InterstellarNerd8760/bloom-shards-s5 --repo-type dataset --local-dir bloom-shards-s5
```

Point the trainer at the directory that contains `manifest.json`, `tokenizer.json`, and the source shard folders. The training workflow is in [`docs/training.md`](training.md) and [`notebooks/train.ipynb`](../notebooks/train.ipynb).

### Future mixtures (`s6` and beyond)
Define new versioned mixtures explicitly rather than mutating `s5`. When continuing from an existing checkpoint onto a new shard manifest, build the shards with the parent checkpoint's `tokenizer.json` and enable `--allow-data-switch` (configured via `DATA_SWITCH_MODE` in [`notebooks/train.ipynb`](../notebooks/train.ipynb)).

## Public-domain English corpus

The small historical corpus in [`datasets/public-domain-v1/`](../datasets/public-domain-v1/README.md) is built with the standard-library `bloom.dataset` pipeline:

```sh
python -m bloom.dataset build datasets/public-domain-v1/sources.json runs/public-domain-v1
python -m bloom.dataset verify runs/public-domain-v1
```

The offline text fixture used by CPU smoke tests is documented in [`tests/fixtures/text/README.md`](../tests/fixtures/text/README.md). Related smoke commands are in [`docs/training.md`](training.md).

## Datasets migrated out of Git

To keep the Git repository lean, multi-megabyte data files have been removed from the working tree. They are preserved under git tag `archive/pre-cleanup` and published on Hugging Face at [InterstellarNerd8760/bloom-datasets](https://huggingface.co/datasets/InterstellarNerd8760/bloom-datasets):

- **Jaron's cleaned v2 instruction dataset** (`jaron-instruct/bloom_instruction_expanded_v2.json`, 99,971 rows, 11.3 MB, SHA-256 `395fbe80c62ed9890a1646944d9b266a2825936c2e0dee6adc913fcc5fef88b0`, credited to Jaron, she/her; no SPDX license recorded yet): [https://huggingface.co/datasets/InterstellarNerd8760/bloom-datasets](https://huggingface.co/datasets/InterstellarNerd8760/bloom-datasets). The same file was also proposed on `Centauri-Bloom/Bloom-Text-Instructions`.
- **Pretraining source samples** (`samples/fineweb-edu.jsonl`, `samples/cosmopedia-v2.jsonl`, `samples/finemath.jsonl`, `samples/goodwiki.jsonl`, `samples/stackexchange.jsonl`, `samples/tinystories.jsonl`, ~9.5 MB total): [https://huggingface.co/datasets/InterstellarNerd8760/bloom-datasets](https://huggingface.co/datasets/InterstellarNerd8760/bloom-datasets). Unit tests generate lightweight deterministic synthetic fixtures on the fly in `tests/pretrain/conftest.py`.
- **Small repo fixtures retained:** `datasets/public-domain-v1/`, `datasets/rft-eval-v1/`, and `tests/fixtures/text/` stay in Git because they are kilobyte-scale test/eval fixtures.
