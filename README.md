# W poker — table-state vision

Reads a poker client's screen and reconstructs the table state: which cards are on the board,
which cards the hero holds, and what hand that makes. Screenshots come from an Android device;
everything below runs on a PC with an AMD GPU (PyTorch 2.13 + ROCm 10.0, `--device cuda`).

## Pipeline

Two stages, deliberately split:

1. **Card detector** (`train.py`, Faster R-CNN ResNet-50): finds every card rectangle and calls it
   face-up or face-down. Weights are not in the repo (over GitHub's 100 MB per-file cap); retrain with
   `train_run.ps1`.
2. **Rank/suit matcher** (`tools/card_nn.py`): for each card, cuts the top-left index patch and
   classifies rank then suit by nearest-template matching on a 48x48 glyph canvas, with
   centroid-variance weighting (glyph centres differ, so per-class variance downweights dimensions
   where a class drifts). No learned weights — the template bank is rebuilt from
   `dataset/cards/labels.jsonl` at load, so labelling a crop changes behaviour immediately.

The two are joined in `tools/table_state.py`, which also uses fixed table geometry
(`config/slots.json`: five hero slots, five board slots, y ranges per band) and a y-shift ladder,
because the dealt fan staggers vertically by up to half a card height.

## Running

```
pip install torch torchvision opencv-python pillow         # ROCm build of torch for an AMD GPU

py -3 tools/table_state.py f02333s_069990.jpg --draw --json runs/table_state/diag.json
py -3 tools/audit_cmp.py runs/table_state/diag.json       # score against config/audit_truth.json
```

Current measured state on the 59 hand-reviewed frames: **417/429 cards correct** (recall 0.972,
precision 0.979, 3 wrong ranks, 6 invented, 12 missed). Board reads are effectively clean; the residue is
hero cards in the fan (clipped corner crops, and the three cards the client dims when hero wins).

## Running it end to end

```
py -3 tools/state_run.py [video]           # video -> changed frames -> dataset/raw -> table_state -> hand
STEP_S=10 MAX_FRAMES=100 py -3 tools/state_run.py
py -3 tools/state_run.py --dry-run f00123s_003690.jpg   # skip the video, read existing frames
```

`state_run.py` decodes the clip in order, crops the client window from `config/window.json` (the detector's
geometry is calibrated in that portrait frame, not in a desktop screenshot), keeps only frames that changed
enough to be a new hand, and writes `runs/table_state/stream.jsonl` — one record per frame with board, hero
and the best PLO hand (exactly 2 hole + 3 board, the way the client evaluates it).

## Labelling

* `tools/label_cards.py --port 8771` — one glyph crop at a time (rank, suit, back, junk).
  Writes `dataset/cards/labels.jsonl`.
* `tools/priority_queue.py --n 60 --ranks 9,q,7,8 --suit-weight 1.0` — orders the unlabelled crops by
  how close the matcher came to getting them wrong, so labelling effort goes where it pays.
* `tools/label_frames.py --sample 16` — frame-level ground truth: shows the annotated frame plus
  magnified board/hero strips and you fix the whole card list in one edit per frame. Writes
  `config/audit_truth.json`, which is what `audit_cmp.py` scores against.

## Layout

```
tools/          table_state.py (entry point), card_nn.py, rcnn.py, train/eval/audit/labelling tools
config/         slots.json (table geometry), audit_truth.json (frame-level ground truth)
dataset/raw/    1,264 captured frames
dataset/cards/  707 index crops + labels.jsonl (459 labelled) + queue.json
runs/           detector training runs, per-frame diagnostics (--draw overlays, --json reads)
preview/        frames under review
```

## Known open problems

* The hero fan staggers vertically, so a y-shift attempt can cut a card's index out of its
  neighbour's window; a 9 clipped at the top matches a 7 template. Several structural fixes
  (re-anchoring the slot window on a detected pip, a y-shift veto, y-aware dedupe, sharper template
  weights) were each measured and each lost to the current defaults — they exist as flags on
  `table_state.py`, defaulted off.
* Ground truth now covers 59 frames (429 expected cards), which is enough that a change worth shipping moves
  the audited score visibly. Options measured and rejected on that set: paper/pip/pip-y slot anchors,
  `--slot-veto on` (208/217), `--clip-gate on` (187/217), horizontal slot search `--x-shift` (404/429),
  `--card-wp-floor` anywhere between 60 and 150 (flat at 417/429). `--card-wp patch` is the one measured win.
* Face-down detection is effectively untrained (2 labelled backs); the neutrality gate in
  `table_state.py` carries it for now.
