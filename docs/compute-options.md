# Compute options for Bloom

Choose a provider according to the workload. CI credits generally cover build runners and tests. Confirm that model training, accelerator type, runtime, storage and checkpoint export are allowed before launching a run.

| Option | Use | Conditions |
| --- | --- | --- |
| [Kaggle Notebooks](https://www.kaggle.com/code) | Bounded GPU training | Availability and quotas vary. Attach compatible shards and use the universal notebook. |
| [Offstage](https://console.offstage.cloud/ci) | Mac Studio GitHub Actions runners (`runs-on: offstage-macos`) | Open-source credit covers CI runners only, not standalone sandboxes. Requires an organization-owned repository. See [`train-offstage.yml`](../.github/workflows/train-offstage.yml) and the [training guide](training.md#headless-runs-and-offstage-macs). |
| [Modal for Builders](https://modal.com/builders) | GPU training and inference | The application form says new submissions are not actively reviewed and requires a Modal workspace. |
| [Vultr Open Source](https://discover.vultr.com/open-source-credits) | Cloud infrastructure | Published program asks for 100+ GitHub stars; eligible services and quotas apply. |
| [AWS Open Source Credits](https://aws.amazon.com/blogs/opensource/aws-cloud-credits-for-open-source-projects-affirming-our-commitment/) | Project infrastructure and testing | Eligibility and active maintenance requirements apply. |
| [AWS Cloud Credits for Research](https://aws.amazon.com/grants/) | Research workloads | Requires accredited research institution affiliation and an institutional email; supports finite projects. |
| [CircleCI Open Source](https://circleci.com/open-source/) | Linux, macOS and Windows builds | CI allowance; confirm plan and project eligibility. |
| [Google Cloud Research](https://support.google.com/google-cloud-higher-ed/answer/10324705?hl=en) | Research cloud workloads | Requires eligible faculty, PhD, postdoctoral or nonprofit research affiliation. |

For a training run, use [the universal notebook](../notebooks/train.ipynb) and [training guide](training.md). Confirm the checkpoint, dataset manifest, hardware and budget before starting. Publishing and live telemetry are optional. Keep credentials in your own environment or Kaggle Secrets. Never commit tokens or upload private billing information.
