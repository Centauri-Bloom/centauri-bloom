# Local candidate review

The Air can poll Hugging Face pull requests and compare each candidate against the
current merged Bloom Text checkpoint. The reviewer writes local JSON reports.
It never merges, comments on, or uploads a pull request.

## Setup

Install Python 3.11 and the project in a virtual environment from the repository
root. Supply a trusted local shard directory with the matching tokenizer,
manifest and validation files. Keep evaluation data separate from training data.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,test]'
python -m bloom.hardware_report
python -m unittest discover -s tests -p test_review_policy.py
```

Run a single public PR, replacing the PR number and shard path.

```sh
python -m bloom.review_candidate --pr 3 --shards /path/to/shards \
  --device cpu --out reports/pr-3.json
```

Poll for open or draft PRs and save a report for each parent/candidate revision
pair. A changed revision is evaluated again. Failed network or compute attempts
are retried on the next poll.

```sh
python -m bloom.review_candidate --watch --shards /path/to/shards \
  --device mps --out reports --interval 300
```

Use `cpu`, `cuda`, or `mps` according to available hardware. CPU is the
default. Press Ctrl-C to stop. Run only one watcher per report directory.
Public repositories do not need a write token. Private repositories require
appropriate read access via the standard Hugging Face login.

## Results and limitations

The reviewer pins the parent and candidate revisions, checks the recipe's
parent step and weight digest, checks config/tokenizer and validation file hashes,
and evaluates identical fixed validation windows per source. It also compares
plain and chat-formatted exact-number accuracy on a small locked arithmetic set.
The report records the revisions, hashes, scores, device, and recommendation.

An improved aggregate loss with no source loss regression above 2% and no
arithmetic regression is eligible for review. The threshold is configurable.
An absent arithmetic test forces review. These thresholds are provisional and
have not been calibrated. Set `--retention-items 0` for a loss-only diagnostic,
which always requires review.

The arithmetic set and the 20-item output pilot are small and public. The pilot
scores instruction following, reasoning, grounding, safe responses and Bloom
facts using exact answers, JSON checks and patterns. Reports retain generated
answers and category scores. Any category decline forces review.

Supply a trusted private suite with `--output-suite /path/to/private.json` using
the same schema as `datasets/output-pilot-v1.json`. Keep private suites out of
Git and training data. Pattern checks can miss harmful or incorrect meaning.
Expand and calibrate the suite before relying on it for chat or fine-tuned models. A recipe's claimed lineage is checked for
consistency and cannot prove how weights were trained. This first version
supports same-architecture Text continuation PRs only. Changed tokenizers,
architectures, and Chat PRs require separate evaluation protocols.

The watcher caches reports by revision. It writes a not-eligible report for
incompatible candidates. Review the results manually before merging. Full
GPU/MPS and end-to-end HF evaluation require testing on the target machine.
