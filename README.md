# CD-OPD: Contextual Digest for On-Policy Distillation

[Framework PDF](Figure3.pdf) · [Installation](#installation) · [Models and data](#models-and-data) · [Training](#training) · [Outputs](#outputs) · [How training works](#how-training-works)

A student can misapply correct teacher guidance when it loses track of an earlier assumption or intermediate result. **CD-OPD** brings those prerequisites back into the solution as a **Contextual Digest**. During training, **online meta-reweighting** uses the student's independent answers to estimate which Digest segments help it solve problems on its own.

[![CD-OPD framework. The teacher builds a Contextual Digest from a dependency graph. The student uses independent answers to weight the Digest segments during the policy update.](Framework.png)](Figure3.pdf)

*The teacher constructs a Digest during generation (top). The trainer weights each Digest segment during the policy update (bottom).* [Full-size PNG](Framework.png) · [PDF](Figure3.pdf)

The teacher generates guidance privately. Each Digest includes the original guidance **once**, as its last segment. When both takeovers occur, the trajectory ends with the second Digest.

```text
problem → student prefix → Digest 1 → student continuation → Digest 2 → stop
```

When the guidance needs no earlier context, the Digest consists of the guidance alone.

## Installation

This release covers mathematical reasoning data preparation, training and student model export. Benchmark evaluation is separate.

The paper reports Ubuntu 22.04, Python 3.10, PyTorch 2.8.0 and CUDA 12.8 on four NVIDIA RTX PRO 6000 Blackwell GPUs with 96 GB each. This release pins Transformers 4.55.4 and vLLM 0.11.0 for compatibility with that PyTorch version. The paper does not specify these two library versions. See [requirements.txt](requirements.txt) for the full dependency list.

Unpack the source archive and run the following commands from the directory containing `pyproject.toml`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Models and Data

Both Qwen3 students use non-thinking mode and the same frozen teacher, **Qwen3-4B-Instruct-2507**.

| Student | Training configuration | Default output directory |
| --- | --- | --- |
| Qwen3-0.6B | [qwen3_0.6b.json](configs/qwen3_0.6b.json) | `runs/cd_opd_0.6b/` |
| Qwen3-1.7B | [qwen3_1.7b.json](configs/qwen3_1.7b.json) | `runs/cd_opd_1.7b/` |

Download both students, the teacher and the 14,116-row English training split of DAPO-Math-17K.

```bash
python scripts/download_models.py --student-size both
python scripts/download_data.py --output-dir data --cache-dir runtime/downloads
```

Use `--student-size 0.6b` or `--student-size 1.7b` to download one student and the teacher. The scripts write models to `models/` and training examples to `data/train.parquet`. The [model revisions](configs/model_sources.json) and [dataset revision](configs/data_sources.json) are pinned.

To reuse prepared data, set `train_data` to the Parquet path. Each row must contain a `prompt` with a system message and a user problem, plus an integer answer in `reward_model.ground_truth`. The trainer rebuilds the [reasoning prompt](opd/contextual_digest/prompts.py) from the problem and uses the reference answer only to score student-only responses.

## Training

### Check the configuration

The [trainer](opd/contextual_digest/train.py) checks the student and execution settings without loading model weights. Substitute `configs/qwen3_1.7b.json` to check the larger student.

```bash
python -m opd.contextual_digest.train \
  --config configs/qwen3_0.6b.json \
  --execution-config configs/execution_vllm.json --check-config
```

### Train a student

Choose one command and a new or empty `output_dir` for each run.

**Qwen3-0.6B**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh configs/qwen3_0.6b.json
```

**Qwen3-1.7B**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh configs/qwen3_1.7b.json
```

The [launcher](scripts/train.sh) starts two training processes. Each pairs one student GPU with one teacher GPU, using visible device pairs `(0, 2)` and `(1, 3)`. The [vLLM settings](configs/execution_vllm.json) control memory fractions, proposal length and micro-batch sizes. To try one update, append `--max-steps 1` and use a separate `output_dir` for the full run.

## Outputs

The trainer writes the following files under `output_dir`.

| Path | Contents |
| --- | --- |
| `run.json` | Training configuration, execution settings and process count |
| `metrics/step_<N>.json` | Loss, gradient norm, task rewards and Digest statistics |
| `audit/step_<N>/rank_<R>.json` | Response tokens, source spans, selected nodes and segment weights |
| `checkpoints/step_<N>/student/` | Hugging Face student model and tokenizer, exported every five updates and at the final step |

After five updates, load the first Qwen3-0.6B export from the repository root.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "runs/cd_opd_0.6b/checkpoints/step_5/student"
tokenizer = AutoTokenizer.from_pretrained(path)
student = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto").eval()
```

## How training works

At each step, the [data loader](opd/contextual_digest/data.py) draws two disjoint batches. The same student policy generates one trajectory for each of 128 problems and two unassisted answers for each of eight additional problems.

| Stage | What happens | Implementation |
| --- | --- | --- |
| Teacher takeover | The teacher intervenes when its most likely token is a reflection marker and none of the student’s top five tokens is a marker (`K=5`). Guidance ends at three blank-line-delimited paragraphs (`L=3`), 256 tokens including the trigger, or EOS, whichever comes first. The student resumes after the first Digest if the response is still active. The second Digest (`M=2`) ends the trajectory and remains in the distillation loss. | [`rollout.py`](opd/contextual_digest/rollout.py) |
| Contextual Digest | The teacher uses a [dependency graph](opd/contextual_digest/graph.py) to select prerequisites from the problem and student prefix. It summarizes them in dependency order. The Digest, including guidance, fits within 1,024 tokens. | [`digest.py`](opd/contextual_digest/digest.py) |
| Online meta-reweighting | The trainer computes a task gradient from independent answers using leave-one-out advantages. It scores each segment by the dot product of its gradient with the task gradient, clipping negative scores to zero. The weights average one across all Digest tokens. If every score is zero, all weights default to one. | [`meta.py`](opd/contextual_digest/meta.py) |
| Policy update | Both models score each response token at its actual prefix. Ordinary student tokens have weight one in the [clipped loss](opd/contextual_digest/losses.py). The trainer clips the gradient norm to 1.0 and updates the student once with AdamW at `1e-6`. | [`update.py`](opd/contextual_digest/update.py) |

The default configuration uses seed 42 and one epoch. The prepared split yields 110 updates after the loader drops the incomplete final batch. Student responses and teacher guidance use temperature 1.0 and top-p 1.0. Each training response is limited to 16,384 tokens.
