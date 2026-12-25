# training/

Model training side of BotUHC: dataset conversion, behaviour-cloning training, evaluation and the
online policy server. Everything lives in the Python package `seq/`.

## Requirements

- Python 3.12+ (tested with 3.13) and PyTorch (CUDA recommended), `pip install -r requirements.txt`
- Converted data in `recordings/seq/<snapshot>/` and checkpoints in `runs/` are local-only
  (not committed; see the root `.gitignore`).

## Package map (`seq/`)

| Module | Purpose |
|---|---|
| `recorder_dataset.py` | `pvprecorder` `.jsonl.gz` → match `.npz` conversion (state 536-dim, 43 item slots, 10 action heads) |
| `features.py` | `STATE_GROUPS` layout (536 dims), inventory packing (`pack_inventory`) and synthetic data (`synthetic_match`) |
| `vocab.py` | item vocabulary, slot constants, inventory-move encoding |
| `config.py` | model configs and presets (`S`, `M`, `M2`, `M4`, `L`) |
| `model.py` | `SeqPolicyNet` (transformer with KV cache, GQA, RoPE, 9 heads + inv_move + aux aim) |
| `train_bc.py` | behaviour-cloning trainer (`--preset M4`, class weights, EMA, delay conditioning) |
| `sampler.py` | chunk sampling over episodes, label shifting |
| `play_bot.py` | local TCP policy server for the mods (`NeuralBridge` protocol, port 25598) |
| `eval_bc.py`, `eval_compare.py`, `eval_wins.py` | validation loss / per-head metrics, checkpoint comparison, win-rate eval |
| `audit_stun.py`, `audit_recorder.py`, `opponent_dataset.py` | shield-stun audit, recording audit, opponent-perspective dataset |
| `test_seq.py`, `test_recorder_dataset.py`, `test_opponent_dataset.py` | unit/regression tests |
| `../bench_latency.py` | per-tick inference latency benchmark (full window vs KV cache) |

## 1. Convert recordings

The recorder (`mods/recorder`) writes to `<gameDir>/pvprecorder/records/` (human duels) and
`records_bot1/` (duels against the singleplayer test-map bot). Build a snapshot with:

```bash
py -3.13 -m seq.recorder_dataset \
  --records "D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records,D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records_bot1" \
  --mode all --include-env --out recordings/seq/all_YYYYMMDD
```

The snapshot directory gets one `.npz` per match plus `summary.json` and `vocab.json`.
Recordings are split into one match per duel/round; unreadable/in-progress files are skipped.

## 2. Train (behaviour cloning)

Current recipe (v17, preset M4, ~26M params, 8000 steps):

```bash
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261225/*.npz" \
  --preset M4 --steps 8000 --batch 8 --chunk 64 --stride 4 --window 200 \
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 \
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 \
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 \
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda \
  --log-every 50 --out runs/seq_all_M4_v17.pt
```

Outputs `runs/seq_all_M4_v17.pt` and `runs/seq_all_M4_v17.cw.json` (class weights used by the policy
server for sampling calibration). The best validation checkpoint is written atomically whenever val
loss improves.

## 3. Evaluate

```bash
py -3.13 -m seq.eval_compare --data "recordings/seq/all_20261225/*.npz" \
  --ckpts runs/seq_all_M4_v16.pt,runs/seq_all_M4_v17.pt \
  --exclude-summary recordings/seq/all_20261222/summary.json \
  --prev-summary recordings/seq/all_20261222/summary.json --prev-data-dir recordings/seq/all_20261222
py -3.13 -m seq.audit_stun --data recordings/seq/all_20261225 --model runs/seq_all_M4_v17.pt
py -3.13 -m seq.test_seq && py -3.13 -m seq.test_recorder_dataset && py -3.13 -m seq.test_opponent_dataset
```

## 4. Serve the policy

```bash
py -3.13 -m seq.play_bot --ckpt runs/seq_all_M4_v17.pt --class-weights runs/seq_all_M4_v17.cw.json \
  --port 25598 --device cpu --log-obs runs/neural_obs_v17.jsonl
```

or `./run_policy.ps1` (Windows). The server listens on `127.0.0.1:25598` and speaks the
`NeuralBridge` protocol (see `docs/architecture.md`). `mods/bot` and `mods/recorder`'s auto-battle
both connect to it.

## Research notes

Detailed experiment history and measurements are in `../docs/research/` (Chinese):
`seq-model-plan.md` (design log), `seq-results-*.md` (per-version results), `stun-audit.md`,
`opponent-dataset.md`, `latency-analysis.md`, `audit-recorder-item-ops.md`.
