# Hardware support

| Backend | Status |
| --- | --- |
| NVIDIA CUDA | Existing Kaggle two-GPU training path |
| Apple MPS | Used for Bloom Text 0.4 pretraining on Offstage Mac Studios |
| CPU | Proposed local notebook path for smoke tests and small runs |
| AMD ROCm/HIP | PyTorch may expose devices through its CUDA interface, untested |
| Intel XPU | Planned backend integration |
| Google TPU/XLA | Planned backend integration |
| WebGPU | Browser inference exists; training integration remains experimental |
| Multi-host distributed | Requires a separate deployment and resume test |

Run `python -m bloom.hardware_report` to inspect the installed PyTorch runtime.
A detected device does not establish training compatibility. The notebook
currently selects CUDA, MPS or CPU. Additional backends need implementation and
numerical, checkpoint and resume tests before they can be marked supported.

Historical naming note: the removed `hf/Bloom-Chat-0.5-README.md` in Git history describes a 98.4M instruction-tuned checkpoint based on Text 0.3. It does not specify a 350M Text 0.5 architecture.
