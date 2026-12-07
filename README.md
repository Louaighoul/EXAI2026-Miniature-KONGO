# Miniature: compressing a 28.5 M-parameter chess transformer to 1.3 MB

**Team KONGO, EXAI 2026 National AI Datathon, Challenge 02 "Miniature".**

The task: take a frozen chess model (a 12-layer transformer that predicts the move a strong human would
play, 28.5 M parameters, 114 MB in fp32) and make it **as small as possible while it keeps playing the
same moves**. The compressed model must decode back into the *exact official architecture*, every
tensor at its official shape. The only training data allowed is 10,000 positions supplied by the
organisers.

Our final entry is **1.29 MB, about 89× smaller than the original**. On the organisers' format-check
set it agrees with the original model's top move **61% of the time**, and the original's move is in
its top 3 **87% of the time**.

---

## The challenge in one paragraph

You write four functions: `compress` (official weights to a starting state), a `Trainer`
(one optimisation step per call, run by the official driver), `export` (state to artifact files) and
`decode` (artifact to an official `state_dict`, run in a locked CPU sandbox). Size = `submission.py` +
the artifact files. Quality compares your decoded model with the original on a hidden test set:

```
Q     = Top1^(7/15) × Top3^(3/15) × Mate^(5/15)
Score = Q² × e^(−0.115 × size_MB)          (formula shown on the competition site)
```

Every extra MB costs about 11% of the score, and every 1% of Q is worth about 2%. Training is capped at
25 M positions and must be **replayable**: after the deadline an audit re-runs `compress` and random
segments of training from your checkpoints, and checks that it lands on the same weights.

> The kit's README gives a different formula, √(Q × e^(−0.23 × size)), and the kit's local scorer
> uses it. We tuned against the formula on the competition site. Under √Q, size matters about four
> times more than under Q², so the two formulas favour very different designs.

## Approach

Everything stays inside the official architecture. We compress *how the weights are stored*, not the
network's shape.

| Component | What we do |
|---|---|
| **Low-rank factors** | Every weight matrix is replaced by a truncated SVD of the **official weights**, `W ≈ U·V`, with `U = u·√s` and `V = √s·vᵀ`. Ranks (out of 512): QKV 32, attention out 20, MLP 32/32, GAB generator 12/12, shared GAB template 24, policy q/k 64. The embedding is kept full-rank. |
| **4-bit quantisation-aware training** | `U` and `V` are fake-quantised to signed 4-bit, with one **learned** scale per rank component (LSQ-style straight-through estimator). Scales are rounded to fp16 *during training*, so the trained model is bit-identical to what `decode` rebuilds (max difference 6e-8). |
| **Vectors** | Biases and LayerNorm parameters use a 6-bit affine quantiser with a learned scale and offset. |
| **Value head** | Dropped (decoded as zeros): it isn't scored. |
| **Distillation** | Loss = KL(target ‖ student) over legal moves + 0.5 × cross-entropy on the target's top move. The target runs in fp32 on the same positions. |
| **Three views of each position** | As given (42%); **re-rated** (28%: both players at 1800 or 2200, since the hidden set is mostly rated 1600-2400); **puzzle-style** (30%: current board copied into all 7 history slots, ratings 2400, which is exactly how the scored mate-in-one puzzles are presented). Only ratings and history planes change, never the current board (allowed by rule R2). |
| **Teacher cache** | The target's log-probabilities are memoised per (position, view) in CPU RAM, because the target forward pass dominated step time. |
| **Optimiser** | Hand-written Adam (moments kept in bf16 to keep checkpoints small), warm-up + cosine decay, lr 1e-3. All state lives in `state()`. |
| **Artifact** | One file: a JSON header + fp16 scales + int8 codes, compressed with raw LZMA2 (preset 9e, `lc=lp=pb=0`). |

Why keep all 12 layers? Zeroing a pre-norm block makes it an exact identity, so dropping layers is
allowed and cheap in bytes. But removing any single layer costs 8% to 85% top-1 agreement (layer 0 is
critical). Low rank in every layer kept more for the same bytes.

## Results

Final run: 1,280 steps × 512 positions = 0.66 M positions, on one RTX 4060 Laptop GPU.

Measured locally on `miniature_format_check_set.npz` (4,096 positions, never trained on):

| Metric | Value |
|---|---|
| Size (submission.py + artifact) | **1,287,831 bytes** |
| Top-1 agreement with target | **0.609** |
| Top-3 agreement | **0.871** |
| Puzzle agreement (512 puzzles, no mate-in-one among them) | 0.580 |
| Q without Mate (Top1^0.7 × Top3^0.3) | 0.678 |
| Score estimate, site formula (no Mate) | ≈ 0.40 |
| Score printed by the kit's scorer (README formula) | 0.710 |

Mid-run checkpoint at step 400: Top-1 0.575, Top-3 0.852.

### Audit status: the local audit flagged this run

We ran the official audit locally (`configs/audit_local.json`, which only disables the GPU-speed limit,
as the kit README allows). Results:

| Check | Result |
|---|---|
| manifest, compression replay, final link | ✅ pass (exact) |
| segment 0→40 | ✅ pass (exact replay) |
| segments 440→480, 880→920, 1240→1280 | ❌ replays drift by 16-20% of the segment's movement (limit 2%) |
| segment 640→680 | ❌ Windows file lock during the local audit (not a method problem) |
| trajectory | ❌ a few scalar quantiser offsets move ~0 in one interval and then move, so their per-tensor ratio explodes |

**Root cause:** the teacher cache. The first segment replays exactly because both runs start with an
empty cache. Later segments start cold during replay but were warm in the original run. The cached fp16
teacher values were computed in differently composed batches, and fp32 matmul results depend slightly on
batch shape. Those tiny differences flip some argmax targets in the CE term, and the replayed training
drifts. The fix is listed below.

## Lessons (what we'd do next time)

1. **Make replay deterministic by construction.** Don't memoise teacher outputs across steps, or compute
   them in a fixed per-position way that doesn't depend on batch composition. Freeze tiny scalar
   parameters (quantiser offsets) rather than training them at a reduced lr.
2. **Read the live rules first.** The site and the kit disagreed on the score formula; we found out
   mid-run and had to restart.
3. **Profile before scaling.** Our step time was dominated by kernel-launch overhead and memory (stored
   64×64 attention maps), not FLOPs. Fused attention (`scaled_dot_product_attention`) and bigger batches
   were the fix.
4. **Own the GPU.** Two unrelated jobs started on the same GPU during the final run and slowed it about 15×.
5. **Use the budget.** We used 0.66 M of the 25 M positions allowed. With the cache fixed, a 2-3 hour run
   is the obvious next step for Top-1.

## Repository layout

```
submission.py            the submitted module: compress / Trainer / export / decode (18 KB)
recipe.json              the final recipe (seed 7, 1,280 × 512, checkpoint every 40, ranks, 4-bit, lr 1e-3)
configs/audit_local.json the official audit limits with the GPU-speed check disabled (local use only)
scripts/
  _paths.py              kit location (env MINIATURE_KIT)
  layer_ablation.py      zero each layer, measure top-1 agreement
  check_decode.py        compress → export → sandboxed decode; shape/size/equality checks
  eval_checkpoint.py     Top-1/Top-3 + score estimate for any checkpoint
  produce_score_audit.sh produce → score → audit → tar.gz with the official CLI
results/                 manifest, per-step losses, local score and audit reports of the final run
results/artifact/m       the submitted compressed model (1.27 MB); decode it with submission.decode()
kit/                     the official challenge kit, shared with the organisers' permission after the event:
                         data/ (target model via Git LFS, fine-tuning and format-check sets), code/, examples/
```

The 33 training checkpoints (745 MB) and the uploaded archive (641 MB) are not in the repository: they
are too large for GitHub.

## Reproduce

Requirements: Python ≥ 3.10, PyTorch 2.x with CUDA, NumPy, Git LFS (for `kit/data/miniature_target.pt`).

```bash
git lfs install && git clone <this repo> && cd <repo>
(cd kit && sha256sum -c SHA256SUMS.txt)            # every line must say OK
python scripts/check_decode.py                     # size + sandboxed decode check (no training)
bash scripts/produce_score_audit.sh run/KONGO_main # full run: produce, score, audit, archive
python scripts/eval_checkpoint.py run/KONGO_main/checkpoints/step_0001280.pt
```

The kit's sandbox runs Python with `-I`, which ignores user site-packages. If NumPy/PyTorch are installed
per-user, run the kit from a venv (or add a `.pth` file pointing at them).

## Credits

Data: Lichess game database (CC0). Challenge, model and kit (`kit/`): the EXAI 2026 organisers, redistributed here with their permission.
