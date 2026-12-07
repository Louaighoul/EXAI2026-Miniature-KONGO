# Miniature: team kit

Make a chess model as small as possible while it keeps behaving exactly like the original.

You get a frozen neural network that predicts the move a strong human would play in a chess position:
the **Miniature target model** (28.5 million parameters, 114 MB in 32-bit floats). You write a **compression pipeline**
that turns it into a compressed artifact **as small as you can make it**, fine-tuning it on the
10,000 positions we provide. We check your run with an audit, decode your artifact, and measure how
faithfully the decoded model reproduces the original's moves on positions you have never seen.

**The only data you may train on is the official fine-tuning set in this kit.**

---

## 1. What you receive

| Path | What it is |
|---|---|
| `data/miniature_target.pt` | the model to compress: a PyTorch file with `model` (state dict) and `model_config` |
| `data/miniature_finetune_set.npz` | the **official fine-tuning set**: 10,000 positions from real Lichess games, the only data you may train on |
| `data/miniature_finetune_set.csv` | the same 10,000 positions in readable form (FEN, move played, ratings, result) |
| `data/miniature_format_check_set.npz` | a small evaluation set in the official format, for **checking that your submission works end to end**. Not for training, and not a preview of your score |
| `code/src/` | the official model code, the move map and the loss helper |
| `code/challenge/` | the pipeline: driver, audit, sandbox, scorer, command line |
| `code/test_sandbox.py` | tests showing what the decoder sandbox accepts and refuses |
| `examples/format_example/` | a complete, valid submission that **does not compress anything** (16-bit weights, ~57 MB). It shows the format and a replayable run, nothing more |
| `SHA256SUMS.txt` | the checksum of every file in the kit |

Check your download first, from the kit folder:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

On Linux, use `sha256sum -c SHA256SUMS.txt`. Every line must say `OK`: the audit refuses a run made from a
different model file or fine-tuning set.

Requirements: Python 3.10 or newer, `torch` 2.x and `numpy`. A GPU is strongly recommended. Every command
below runs from the `code/` folder:

```bash
cd code
python -m challenge.cli --help
```

### The model

* **Input:** the current position and the 7 previous positions of the game (104 planes of 8×8 bits),
  8 auxiliary values (castling, en passant, move counter), and both players' ratings.
* **Output:** logits over 4,192 moves, and win/draw/loss logits.
* **Architecture:** a chess transformer (the `Chessformer` class in `src/model/chessformer.py`): 12 transformer layers of width 512, 16 heads, a geometric attention bias generated
  per layer from a shared 64 → 4,096 template, a from-to policy head and a value head.
* **Loading it:**

```python
import torch
from src.model.chessformer import Chessformer, ModelConfig
ck = torch.load("../data/miniature_target.pt", map_location="cpu", weights_only=True)
model = Chessformer(ModelConfig.from_dict(ck["model_config"])); model.load_state_dict(ck["model"])
policy_logits, wdl_logits = model(planes, aux, elo)   # see src/model/chessformer.py
```

### The fine-tuning set

10,000 positions from rated Lichess games (clock of 3 minutes or more), one position per game, from 9
months in 9 different years. 9,000 come from games where both players are rated 1000 to 1599, and 1,000
from games where both are rated 1600 to 2400. The original model was trained on players rated 1800 and
above, so below that it has never seen real games.

`np.load("../data/miniature_finetune_set.npz")` gives, for N = 10,000 positions:

| Array | Type | Shape | Content |
|---|---|---|---|
| `planes` | uint8 | [N, 104, 8] | history bitboards, side-to-move frame |
| `aux` | uint8 | [N, 8] | castling, en passant, rule-50 counter, side to move |
| `elo` | float32 | [N, 2] | ratings (side to move, opponent), normalised as (Elo − 2000) / 400 |
| `legal_off`, `legal_idx` | int64, uint16 | [N+1], [M] | legal moves of position *i*: `legal_idx[legal_off[i]:legal_off[i+1]]` |
| `played` | int16 | [N] | the move the human played (same numbering as the model's 4,192 outputs) |
| `result` | int8 | [N] | result of the game for the player to move: +1 win, 0 draw, −1 loss |
| `elo_raw` | int16 | [N, 2] | the two ratings before normalisation |
| `ply` | int16 | [N] | number of moves already played in the game (both players counted) |

The set does **not** contain the original model's answers: you have the model, so run it on these
positions to get them. A FEN in the `.csv` does not carry the previous moves, which the model reads, so
train from the `.npz`.

---

## 2. What you submit

One Python module, `submission.py`, with four functions. The official driver calls them; you never
write the training loop yourself.

```python
def compress(target_state: dict, model_config: dict, pool, seed: int, params: dict) -> dict:
    """Official weights -> your initial compressed state (any dict of tensors / numbers / strings).
    `pool` gives calibration access to the fine-tuning set: len(pool), pool.get(indices) -> a batch dict,
    at most 131,072 positions read in total. Must be deterministic for a given seed.
    It turns weights into a starting state: no training here (see R3)."""

class Trainer:
    def __init__(self, target, state: dict, params: dict, device: str): ...
        # target: the official model, frozen (use it as a teacher)
    def train_step(self, batch: dict) -> float: ...
        # one optimisation step on `batch`, chosen by the driver. Returns the loss
    def state(self) -> dict: ...
        # everything needed to resume exactly (weights, optimiser state, ...)

def export(state: dict, out_dir: Path) -> None:
    """Write the compressed artifact: the files whose size is scored."""

def decode(artifact_dir: Path) -> tuple[dict, dict]:
    """Return (model_config, state_dict) for the official model. Runs in our sandbox (section 4)."""
```

Each `batch` holds, for the positions the driver picked: `planes`, `aux`, `elo`, `legal` (a
[batch, 4,192] boolean mask), `played` (the human moves) and `result` (the game results).

`params` comes from your recipe, so you can tune your method without editing code. It holds settings,
not data: at most 32 keys, each a number, a boolean or a string of at most 64 characters (no lists or
dicts). `manifest.json` may not exceed 8 KB.

**The artifact is a flat folder:** at most 16 plain files, named with letters, digits, `.`, `_` and `-`
(at most 64 characters), with no sub-folders or links.

**States hold data, not code.** What `compress` and `state()` return may contain only tensors, numbers,
strings, booleans, `None`, lists, tuples and dicts (with string or integer keys): the audit opens
checkpoints with `torch.load(..., weights_only=True)`. The **structure stays the same** from checkpoint to
checkpoint: same keys, same tensor shapes and types; only the values change.

### Producing a submission

Write a recipe (`recipe.json`):

```json
{"seed": 7, "batch_size": 256, "steps": 20000, "checkpoint_every": 1000,
 "params": {"lr": 2e-4}}
```

and run the official driver:

```bash
python -m challenge.cli produce --module my_submission.py --target ../data/miniature_target.pt \
    --pool ../data/miniature_finetune_set.npz --recipe recipe.json --team "My team" --out my_submission/
```

(`--pool` is the fine-tuning set: the driver calls its training data the pool.)

It calls `compress`, then trains with batches it chooses from the fine-tuning set, saves a checkpoint
every `checkpoint_every` steps (and at step 0 and at the end), logs every loss, and calls `export`.
**Submit the whole output folder:**

```
my_submission/
  manifest.json      team, hashes of the official model and fine-tuning set, your recipe
  submission.py      your module
  checkpoints/       step_0000000.pt, step_0001000.pt, ...
  artifact/          your compressed files
  losses.json        the loss of every step
```

### Sending your submission

Pack the whole output folder, unchanged, into one archive and send it to the organisers:

```bash
tar czf my_team.tar.gz my_submission/
```

```bash
shasum -a 256 my_team.tar.gz
```

Send the hash with the archive (on Linux, `sha256sum my_team.tar.gz`).

* **Don't edit anything** in the folder after `produce` (checkpoints, losses, artifact, manifest): the
  audit compares them with each other.
* **No links** (symlinks) in the archive; they are refused.
* **Up to 5 entries per team per day,** whatever their size. An entry is one archive. Further entries
  on the same day are not counted. The day is the calendar day in Algiers time, and the time that
  counts is when we receive the archive.
* We unpack it, record the hash of every file, and make the copy read-only before anything runs. That
  copy is what we audit and score.

---

## 3. Rules

| # | Rule |
|---|---|
| R1 | **Decode into the official architecture with the target's configuration.** How you store the weights is up to you, but the decoded model must have the same width, depth, heads, etc. as the target, every tensor at its official shape. Any value is allowed in any tensor, including zero: only the shapes are fixed |
| R2 | **The only data is the official fine-tuning set,** with its human moves and results, and the target's own outputs on it. No other games, positions, puzzles, engines, opening books or models. Training code may not generate positions or moves: the driver gives your Trainer its batches, and move generation is not importable (section 4). The target may only be run on positions of the fine-tuning set (you may change their ratings and history planes, not the current position, planes 0–11): the audit counts every position the target sees |
| R3 | **Training happens only in `train_step`.** At most 25,000,000 positions in total (recipe `steps` × `batch_size`), at most 64 checkpoint intervals, and a compute limit per step (section 6). `compress` is for calibration only: it turns the official weights into your starting state within 300 seconds, reading at most 131,072 positions. `Trainer(...)`, `state()` and `export` do no training either, and are timed too (section 6) |
| R4 | **Use the official driver,** unmodified. Your run must be reproducible from its checkpoints (section 6) |
| R5 | **`decode` runs in a sandbox** with a time limit and restricted imports (section 4) |
| R6 | **Size = bytes of `submission.py` + every file in `artifact/`.** There is no size limit: the score weighs quality against size (section 5) |
| R7 | **We evaluate the official model code on your decoded weights.** None of your code runs during evaluation |

Your module is limited to **200 KB**.

---

## 4. The decoder sandbox

`decode(artifact_dir)` is the only one of your functions that touches your score. We run it:

* in a **separate process**, on **CPU**, with a **300-second limit**;
* in a fresh folder containing **only** `submission.py` and `artifact/`;
* with **no access to any other file** (reading the Python installation and the official `src/` and
  `challenge/` packages is allowed), **no network**, **no subprocesses** and **no ctypes**.

**Allowed imports** (checked before running and enforced while running):

* Standard library: `__future__ abc array base64 binascii bisect bz2 cmath collections copy dataclasses
  enum functools gzip hashlib heapq io itertools json lzma math operator os pathlib random re struct
  time typing warnings zlib`
* `numpy`, `torch`
* Official modules: `src.model.*` (chessformer, gab, heads), `src.train.losses`, `src.data.movemap`,
  `challenge.pool`, `challenge.spec`. No compression code is provided: write your own

`exec`, `eval`, `compile`, `__import__`, `importlib`, `__builtins__`, `vars`, `globals` and `locals` are
rejected, and so is reaching into the internals of functions and objects: attributes such as
`__closure__`, `__globals__`, `__code__`, `__dict__`, `__class__`, frames and tracebacks,
`operator.attrgetter` / `methodcaller`, `setattr` / `delattr`, and `getattr` / `hasattr` with anything but
a plain, literal attribute name. Also rejected: assigning to attributes of imported modules or classes
(except `torch.backends.*` settings such as `torch.backends.cudnn.deterministic`), process and environment
functions (`os.system`, `os.environ`, ...), and `weights_only=False` / `allow_pickle=True` (loading pickled
data runs code). These rules apply to the whole module, so they also hold for your training code.

**Your training code runs in a locked process too.** In the audit, `compress`, `Trainer` and `export`
each run in a separate process that sees only a copy of your `submission.py`: no other file of your
submission, no network, no subprocesses, and writes only into the folder it is given. Everything they
need comes through their arguments: the official weights, the data view, the batches, the state. So keep
everything your run needs in `state()`, and don't read files.

**`submission.py` holds code, not data.** No positions, moves, games or outputs of other models in it.
Constants longer than 4 KB and literals with more than 1,024 items are flagged and read by a person.

Check your decoder the way we will:

```python
from challenge.sandbox import decode_sandboxed, submission_bytes
config, state_dict = decode_sandboxed("my_submission/submission.py", "my_submission/artifact")
print(submission_bytes("my_submission/submission.py", "my_submission/artifact") / 1e6, "MB")
```

---

## 5. Scoring

Every metric compares **your decoded model** with **the target** on a **hidden test set**: positions
from real Lichess games of many months (none of the fine-tuning months, none of its games, mostly
players rated 1600 to 2400, chosen to be harder than a random sample), plus Lichess puzzles. The target's
answers are stored once; both are computed in fp32.

Your quality is **Q = Top1^(7/15) × Top3^(3/15) × Mate^(5/15)** (exponents ≈ 0.47, 0.20, 0.33):

| Factor | Exponent | Definition |
|---|---|---|
| **Top1** | 7/15 | share of positions where your model's top legal move equals the target's (real move history and ratings) |
| **Top3** | 3/15 | share of positions where the target's move is among your model's 3 most likely legal moves |
| **Mate** | 5/15 | mate-in-one puzzles your model solves ÷ mate-in-one puzzles the target solves (puzzles are single positions, history filled, ratings 2400) |

Top1 and Top3 compare your model with the target, not with the right move: if the target blunders and
your model plays the same blunder, that counts as a match.

Each factor is capped at 1, so the target itself scores Q = 1. Because Q is a product, a weakness in one
factor (for example tactics) cannot be made up by the others. If an evaluation set lacks a factor, it is
left out and the other exponents are rescaled to sum to 1.

Reported but not scored: KL divergence, rating sweep (ratings fixed at 1800, 2200, 2600), puzzle
agreement and retention, human top-1, win/draw/loss agreement.

### Your score: quality and size together

**Score = √( Q × e^(−0.23 × size) )**, with size in MB (1 MB = 1,000,000 bytes of `submission.py` plus
every file in `artifact/`).

The size factor e^(−0.23 × size) halves every 3 MB, so a small file that keeps the target's moves beats a
large one that keeps them slightly better:

| Size | Size factor | Score with Q = 0.85 | Score with Q = 1.00 |
|---|---|---|---|
| 0.5 MB | 0.89 | 0.87 | 0.94 |
| 1 MB | 0.79 | 0.82 | 0.89 |
| 2 MB | 0.63 | 0.73 | 0.79 |
| 4 MB | 0.40 | 0.58 | 0.63 |
| 8 MB | 0.16 | 0.37 | 0.40 |
| 57 MB (no compression) | ≈ 0 | ≈ 0 | 0.00 |

### Public and private leaderboards

The hidden test set is split in two, as on Kaggle:

* **Public part (30%)**: every entry is scored on it as soon as it is received; the live leaderboard
  shows each team's best public score.
* **Private part (70%)**: decides the final ranking, after the deadline. Before the deadline, each team
  may name its **2 final entries**; if it doesn't, its 2 best public entries are used. The better of the
  two on the private part is the team's final score.

Only entries that passed the audit count. The higher score wins; ties go to fewer bytes, then to the
earlier entry. Don't tune your entries to the public leaderboard: the private part decides.

`challenge.cli score` prints `quality` (Q), `size_mb` and `score`. The format check set has no
mate-in-one puzzles, so there Q is Top1^0.7 × Top3^0.3.

### Testing your models

You have the target, so you can measure most metrics yourself:

* **Top1, Top3 and KL:** compare your decoded model with the target on positions you hold out of
  training yourself.
* **Mate:** the kit has no puzzles. On your own machine you may test on any positions you like (never
  train on them, rule R2). Puzzles are presented as lone positions: copy the current position's 12 piece
  planes (planes 0–11) into each of the 7 history slots (planes 13–24, 26–37, …), leave the repetition
  planes at zero, and set both ratings to 2400.
* **The pipeline end to end:** `miniature_format_check_set.npz` is scored exactly like the hidden set (positions
  from the model playing itself):

```bash
python -m challenge.cli score --submission my_submission/ --target ../data/miniature_target.pt \
    --evalset ../data/miniature_format_check_set.npz
```

The target scores 1.0 on it (so does `format_example`, which changes nothing). Your number on it does
**not** predict your final score.

---

## 6. The audit (how we check your run)

After the deadline we draw a secret audit seed and check every submission. A failed audit means the
submission is not ranked until we have reviewed it ("under review").

| Check | What we do | Passes if |
|---|---|---|
| Manifest | read the manifest; check the model and fine-tuning set hashes, the module size (≤ 200 KB) and imports, the budget (steps × batch ≤ 25M), the number of checkpoint intervals (≤ 64), that every checkpoint is present | all true |
| Compression replay | run your `compress` on the official weights with your seed | it reproduces your step-0 checkpoint (float tensors: relative difference ≤ 10⁻⁴ per tensor; everything else: identical), within 300 seconds and 131,072 positions read |
| Trajectory | read every checkpoint; measure how far the state, and each tensor, moves per step over every interval (for integer and boolean tensors: the share of elements that change) | the structure never changes, no value is NaN or infinite; no interval moves the whole state more than 20 times its median interval, or any single tensor more than 100 times its own (from the second interval on) |
| Segment replays | re-run the official driver over **your first and last checkpoint intervals** and 3 others picked at random; each starts from its checkpoint | the result lands on your next checkpoint: as a whole (distance ≤ 2% of how far the segment moved) **and tensor by tensor** (≤ 50% of how far that tensor moved), with integer tensors and other entries identical; the replayed losses match your `losses.json` (relative difference ≤ 10⁻³, all finite); the target was only run on fine-tuning positions; within the compute limit per 1,000 positions, and `Trainer(...)` ≤ 120 s, `state()` ≤ 60 s. Times are measured from outside your process |
| Behaviour | export and decode both the replayed and your submitted checkpoint, and compare their moves on 8,192 positions we choose | at most 0.3% of the top moves differ |
| Final link | `export` your last checkpoint again and decode it, and decode your artifact, both in the sandbox; every `export` call ≤ 300 s | identical |

The official limits are in `code/challenge/official_audit.json`.

**What this means for you:**

* **Make every step reproducible from `state()`.** Save the optimiser state, step counters, schedules
  and any randomness you need. The driver seeds torch before every step; don't use other random sources.
* **Avoid non-deterministic GPU operations** where you can. Small floating-point drift is tolerated;
  different training is not.
* **Do one optimisation step per `train_step`.** A replayed step that takes far more compute than
  allowed fails the compute check (3.5 s per 1,000 positions on the audit GPU).
* **Keep your learning-rate schedule smooth.** Warm-up, cosine decay and restarts are fine. A single
  interval that moves the weights 20 times more than a typical one is flagged, and so is a tensor that
  stays still for most of the run and then jumps: train a tensor from the start, or keep it fixed.
* **`compress` must be deterministic** for your seed, and finish within 300 seconds.
* **Don't start processes, use the network or read files** from your module (no `torch.compile`, no
  downloads): the audit runs `compress`, `Trainer` and `export` in a locked process without them, and
  anything that tries fails the check.
* **`examples/format_example` shows a replayable run** (`state()` and the Trainer's constructor). Run
  the audit on your own folder before you submit.

---

## 7. Checklist before you submit

* [ ] `shasum -a 256 -c SHA256SUMS.txt` says `OK` for every file
* [ ] produced with `python -m challenge.cli produce`, from `miniature_target.pt` and `miniature_finetune_set.npz`
* [ ] `steps × batch_size ≤ 25,000,000`, and at most 64 checkpoint intervals
* [ ] `submission.py` ≤ 200 KB, only allowed imports
* [ ] `decode_sandboxed(...)` works and returns the official configuration
* [ ] `submission_bytes(...)` gives the size you expect, and `artifact/` is flat (16 files at most)
* [ ] `recipe.params` holds only numbers, booleans and short strings
* [ ] `challenge.cli score` on `miniature_format_check_set.npz` runs without errors
* [ ] the audit passes on your own folder:

```bash
python -m challenge.cli audit --submission my_submission/ --target ../data/miniature_target.pt \
    --pool ../data/miniature_finetune_set.npz --audit-seed 1 --config challenge/official_audit.json
```

Your own GPU may be slower than the audit GPU. If only the compute check fails, copy
`official_audit.json`, set `max_seconds_per_1k_positions` to `null`, and run the audit with that copy.

## 8. FAQ

**Can I change the architecture (fewer layers, smaller width)?** No. Decode into the official one,
with every tensor at its official shape.

**Can I set weights to zero (pruning)?** Yes. Only the architecture and the tensor shapes are fixed, not
the values.

**Can I use the human moves and results in the fine-tuning set?** Yes. They are part of the official
data, and every batch carries them.

**Can my Trainer change the positions in a batch?** You may change their inputs: the rating inputs, or
the history planes (for example to present a position the way puzzles are presented). You may not
create new positions: no moves played, no boards edited, nothing brought in from elsewhere.

**Can I generate my own positions with the target (self-play)?** Not for training: the fine-tuning set
is the only training data, and the driver decides which positions each step sees. For your own
*testing*, on your machine, you may evaluate on any positions you like. Nothing of it may enter your
submission.

**Can I use the target as a teacher?** Yes. That is what the Trainer receives it for.

**Can I put code in the artifact?** Anything in `artifact/` counts toward your size, and the decoder may
only read its own folder. Code that runs at evaluation time is not possible: we run only the official
model.

**How long may decoding take?** 300 seconds on CPU.

**How many entries may we send?** Up to 5 per day, of any size. The live leaderboard shows your best
public score; the final ranking uses your 2 final entries (section 5).

**How do we choose our final entries?** Send the organisers the names of 2 of your entries before the
deadline. Otherwise your 2 best public entries are used.

---

Data: Lichess game database (CC0 licence).
