# Compute options for Bloom

Choose a provider according to the workload. CI credits generally cover build runners and tests. Confirm that model training, accelerator type, runtime, storage and checkpoint export are allowed before launching a run.

| Option | Use | Conditions |
| --- | --- | --- |
| [Kaggle Notebooks](https://www.kaggle.com/code) | Bounded GPU training | Availability and quotas vary. Attach compatible shards and use the universal notebook. |
| [Offstage](https://console.offstage.cloud/ci) | macOS CI runners and PR workflows | Confirm standalone Mac Studio training and workload coverage with the provider before provisioning. |
| [Modal for Builders](https://modal.com/builders) | GPU training and inference | Application reviewed; credits are not guaranteed. |
| [Vultr Open Source](https://discover.vultr.com/open-source-credits) | Cloud infrastructure | Published program asks for 100+ GitHub stars; eligible services and quotas apply. |
| [AWS Open Source Credits](https://aws.amazon.com/blogs/opensource/aws-cloud-credits-for-open-source-projects-affirming-our-commitment/) | Project infrastructure and testing | Eligibility and active maintenance requirements apply. |
| [AWS Cloud Credits for Research](https://aws.amazon.com/grants/) | Research workloads | Check research eligibility and eligible services. |
| [CircleCI Open Source](https://circleci.com/open-source/) | Linux, macOS and Windows builds | CI allowance; confirm plan and project eligibility. |
| [Google Cloud Research](https://cloud.google.com/edu/researchers) | Research cloud workloads | Research program eligibility applies. |

For a training run, use [the universal notebook](../notebooks/train.ipynb) and [training guide](training.md). Confirm the checkpoint, dataset manifest, hardware and budget before starting. Publishing and live telemetry are optional. Keep credentials in your own environment or Kaggle Secrets. Never commit tokens or upload private billing information.
