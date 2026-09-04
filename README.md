# Value-Augmented Sampling for GSM8K

RLHF fine-tuning and critic-guided inference-time decoding for math
reasoning: a Llama-3.2-3B policy PPO-trained on GSM8K via
[VERL](https://github.com/volcengine/verl), a separately trained critic
model, and an implementation of **Value-Augmented Sampling** (VAS) — a
method for steering a frozen policy's generations with a learned value
function at decode time, without further policy training (Han et al.,
2024, [arXiv:2405.06639](https://arxiv.org/abs/2405.06639)).

## What's here

- **A PPO-fine-tuned policy** —
  [`samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12`](https://huggingface.co/samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12),
  Llama-3.2-3B trained with PPO on GSM8K via VERL.
- **A trained critic** —
  [`samhitha2601/llama3-gsm8k-critic`](https://huggingface.co/samhitha2601/llama3-gsm8k-critic),
  a separate value/reward model used to score candidate continuations.
- **Two decoding implementations** that use the critic to guide generation
  rather than sampling from the policy alone:
  - [`inferencing/scripts/greedy_decoding.py`](inferencing/scripts/greedy_decoding.py) —
    the full VAS evaluation harness (`VASLogitsProcessor`) against the GSM8K test set.
  - [`inferencing/token_wise_decoding.py`](inferencing/token_wise_decoding.py) —
    token-wise shortlisting + critic scoring of candidates at each step.
  - [`controlled_decoding.py`](controlled_decoding.py) — an earlier, simpler
    blockwise prototype with an *untrained* (random-init) value head, kept
    for reference; superseded by the two files above once the real critic
    was trained.

## Measured results

The one completed, reproducible measurement in this repo is the **greedy
decoding baseline**: the PPO-trained policy alone (no critic guidance),
evaluated on the full GSM8K test set (1,319 problems):

| setup | accuracy | correct / total |
|---|---|---|
| PPO policy, greedy decoding | **75.66%** | 998 / 1,319 |

Raw predictions and generations for every test example are in
[`inferencing/outputs/gsm8k_greedy_fixed_results.json`](inferencing/outputs/gsm8k_greedy_fixed_results.json).

**What's not yet in this repo:** a completed run of the critic-guided (VAS)
decoding path compared against this baseline. The evaluation harness for it
exists and is configured against the trained critic (`greedy_decoding.py`
defaults to both `actor_path` and `critic_path` above), but a full GSM8K
pass with it wasn't finished — that comparison is the natural next step to
actually validate what value guidance buys over the greedy baseline.

## Reproduce the baseline

```bash
pip install -r requirements.txt
python inferencing/scripts/greedy_decoding.py \
  --actor_path samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12 \
  --critic_path samhitha2601/llama3-gsm8k-critic \
  --data_path inferencing/data/gsm8k/test.jsonl
```

Requires a GPU with enough memory for a 3B-parameter model plus a critic.

## Tech stack

PyTorch, Transformers, TRL, VERL (for PPO training), GSM8K.

## License

MIT
