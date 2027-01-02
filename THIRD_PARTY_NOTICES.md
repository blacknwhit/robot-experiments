# Third-party notices

This repository preserves source attribution and license notices. It does not relicense third-party code or redistribute training datasets/model weights.

| Component | Source | Terms retained here |
|---|---|---|
| StarVLA-alpha residual action head | [starVLA/starVLA-alpha at 360f591](https://github.com/starVLA/starVLA-alpha/tree/360f591b746dd500ceeb5bf34fe8779b5f30c889) | [MIT](experiments/exp002_cross_vla/vendor/alpha/LICENSE) and original header |
| EXP-002 external encoders and policies | [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812), [Isaac-GR00T](https://github.com/robocasa-benchmark/Isaac-GR00T/tree/9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | External checkouts and model weights are obtained separately under upstream terms. [Smoke inputs](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos) must be obtained with the user's own access. |
| EXP-013 RTC modifications | [RoboChallenge/openpi](https://github.com/RoboChallenge/openpi/tree/dd5c5ca93ce229017477a75fdda9f16654ab91ef), based on Physical Intelligence OpenPI | [Apache-2.0](runtimes/table30_arx5/LICENSE) and upstream headers. The materialized checkout retains the upstream Gemma notice. [Table30v2](https://huggingface.co/datasets/RoboChallenge/Table30v2) and model weights must be obtained separately. |
| StarVLA and experiment adaptations | https://github.com/starVLA/starVLA | Root LICENSE and each runtime/LICENSE; existing source headers |
| OpenPI, openpi-client | https://github.com/Physical-Intelligence/openpi and https://github.com/robocasa-benchmark/openpi | Each `runtimes/*/playground/Code/openpi_robocasa365/LICENSE` (Apache-2.0) and `LICENSE_GEMMA.txt` |
| Transformers patch files | OpenPI's pinned `models_pytorch/transformers_replace`; upstream Hugging Face Transformers | Original copyright/Apache headers preserved; full installed Transformers is generated locally, not vendored |
| StreamPI JAX temporal core | https://github.com/hku-sail/StreamPI commit ba024b2149ed94542a6c3352554f4f52f766a26d | `runtimes/streampi/LICENSE`, `LICENSE_GEMMA.txt`, and original headers; no weights/tokenizer redistributed |
| RoboCasa training registry | https://github.com/robocasa/robocasa commit `6f90063c0ec2b9916bbd977368b54c98d9c2d908` | `assets/ROBOCASA_LICENSE` |
| RoboCasa-compatible simulator wrappers | StarVLA/NVIDIA source | Apache-2.0 notices in each wrapper |

The downloaded RoboCasa/NVIDIA datasets, kitchen/robot assets, PI0.5/PaliGemma weights and tokenizer have their own upstream license/terms. A code repository license is not permission to ignore those terms. Download scripts fetch from the original public hosts; review their model/data cards before redistribution or commercial use.

Small normalization statistics and task definitions are included solely as preprocessing/protocol artifacts with their source identifiers in the handoff. User-trained parameters and operational credentials are not included.
