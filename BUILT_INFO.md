# Built info: what the pipeline captures and calculates

Status legend: **verified** = checked against pixels/labels by eye or harness; **measured**
= a number exists from a harness; **partial** = works in some layouts, fails in others;
**broken** = currently produces wrong output; **not captured** = the information exists on
screen but the build does not extract it.

## 1. Geometry and identity (captured)

| Item | Source | Status |
|---|---|---|
| Felt region inside an arbitrary desktop capture | HSV felt mask `calibrate.FELT`, tight then loose | verified: found in 2310x1288, 2550x1294, 2555x1292 desktops |
| Table transform: `scale`, `dx`, `dy` | felt **shape fit** (IoU of closed felt masks), seeded by bbox band +-15% | measured: self-test scale error 0.1-2.2% over canvas scales 0.55-1.60; worst grid error 17.1 px |
| Fit quality | `reg["iou"]`, `reg["bbox_err_pct"]` | measured: 0.80-0.93 on desktop frames; round-trip re-fit lands on anchor at offset 0,0 / +3,+3 |
| Reject-not-guess gate | `FIT_MIN_IOU = 0.55`, felt aspect-mismatch gate | implemented; abstains rather than warping a non-table |
| Canonical canvas | 744x1130 (`CANON_H`), extended to 1240 (`CANON_EXT_H`) so the hero row exists | verified: hero digits only exist on the extended canvas |
| Card slots | `config/slots.json` + white-paper colour segmentation (sat<90, val>175), board band 427-549 / hero 983-1107 | measured: hero reads 51 -> 147 over a 40-frame sample |
| Card presence / face-down | white-paper fraction: full rect >0.05 = a card; corner <0.10 = face-down | verified against labelled backs (empty felt 0.000, back 0.12-0.16, face-up 0.71-0.77) |
| Detector (stage 1) card boxes | Faster R-CNN `rcnn.py`, stage-2 rank/suit/back classifier | partial: under-detects overlapping fan cards, so slots are unioned with colour runs |

## 2. Fields read off the screen (captured)

| Field | Grid / reader | Status |
|---|---|---|
| Board cards (rank+suit) | `slots.json` board band + card NN | measured against `config/audit_truth.json` |
| Hero cards | hero band + temporal vote (`hand_vote.py`) | measured; hero is the historic weak point (clipped band) |
| Opponent cards | only count of **backs** and junk is reported | not captured by design: an unrevealed hand is never invented |
| Hero stack | `hero_stack` grid, re-measured 2026-12-10 to x330-428 y1113-1152 | verified: `966K`, `1.03M`, `929,878` in the three frames |
| Seat stacks x4 | `seat_*_stack` grids, refit 2026-12-10 to measured spans | verified on all three frames: `555.6K`, `3.53M`, `942,440`, `525,554`, `5.51M`, `5.36M`, `1M`, `998K` |
| Empty seat | abstain "no stack line in this grid (yellow ink 0)" | verified: 091351 seat_tl genuinely reads "Empty" |
| Pot line ("Pot: 252K") | `pot_ocr.py` glyph bank, searched in a band not a row | partial: `252K` plausible, `1176K` unverified, conf 0.21-0.41 |
| Blinds / ante ("Blinds: 10K/20K Ante: 2,000") | `blinds` grid | measured: all three reference photos agree with the box |
| Bet chips per seat + hero bet | `seat_*_bet`, `hero_bet` | captured on photos, unverified on desktop frames |
| Action badges (Fold/Call/Check/Pot/D) | `seat_*_badge`, `hero_badge` | partial |
| Showdown revealed card rows | `showdown_win1_cards` (win2 is an empty box) | partial: win2 has never been measured |
| Showdown hand-name labels ("Full house") | `showdown_hand*_label` | verified for two seats |
| Winner profit badges ("+1.19M") | `showdown_profit*` colour pill probe | verified: gold badge marks the winner |
| Dealer "D" button | `showdown_dealer` | partial: the button moves with the dealing seat, so the fixed box is knowingly wrong and must be scanned per seat |
| Nicknames, country flags, avatars | region exists in `seat_*` boxes | **not captured** (never OCR'd) |
| Action clock | no grid, by decision | **not captured**: derived from frame timestamp instead |

## 3. What is calculated (not read)

| Derived value | How | Status |
|---|---|---|
| Stack as integer chips | `stack_ocr.parse_amount`: `998K`, `6.45M`, `11.03M`, `1,320,000` | measured; grammar now admits `1M` (verified a real round-million stack) |
| Whether a reading is trustworthy | ink-presence gate (`MIN_INK=40`) + amount grammar; **not** OCR confidence | required: a wrong `555` came back at conf 0.9988 |
| PLO hand strength | `hand_eval.py` best-of-7 restricted to exactly 2 hole + 3 board cards (client's own rule) | implemented; falls back to `board_hand` with `hand_note` when hero is unread |
| Hand category + tie-break code | `hand`, `hand_code`, `hand_from` | implemented |
| Winners vs losers at showdown | presence of the gold `+amount` badge at a seat | verified visually (bright/dim render) |
| Bright winners / dim losers image | `hand_report.render()` | verified on `report_p1_showdown.jpg.png` |
| Won amount per winner | badge amount OCR | **broken**: badge amount still decodes as `None` |
| Street pot vs bet totals | read pot line; bet chips are separate grids | partial: no arithmetic reconciliation between them yet |
| Per-hand ledger | `runs/table_state/hands.jsonl` -> `_hand_report.py`, `view_state.py` | implemented |
| Hero-read correction across a hand | `hand_vote.py` temporal vote (hero cannot change within a hand) | measured against audited frames |
| Remaining action time | from frame timestamp, not pixels | by design |

## 4. Measured accuracy right now (the honest number)

* Reference photos, seat stacks: **12/12 exact = 100%**.
* Reference photos, hero stack: **0/3** - but the digits are physically cut off at row 1130
  of those photos, so those three labels are invalid, not a model failure.
* Full-desktop frames, every field checked against the digits by eye on
  `runs/full_audit/wide_Screenshot_*.png`:

  | frame | seat_tl | seat_tr | seat_ml | seat_mr | hero | score |
  |---|---|---|---|---|---|---|
  | 091244 | `555.6K` | abstain (no seat) | `3.53M` | `942,440` | `966K` | 5/5 |
  | 091326 | `525,554` | `5.51M` | abstain ("Empty") | abstain ("Empty") | `1.03M` | 5/5 |
  | 091351 | abstain ("Empty") | `5.36M` | `1M` | `998K` | `929,878` | 5/5 |

  **15/15 fields: 11 correct readings, 4 correct abstains, zero wrong numbers.**

  That is a small sample - three frames, five fields each - so "zero wrong" is not yet a
  99.99% claim. It is the first measured desktop baseline, and the two failures that were
  in it (truncation, and `1M` rejected by the grammar) are now fixed at the stage that
  caused them rather than papered over.

Two fixes this baseline depends on, both measured first (tools/trunc_diag.py):

1. **Polarity.** On the raw crop RapidOCR split `942,440` into `942,` + `,440`; on the
   yellow-ink mask it returns `942,440` as one line at conf 1.0 at every scale. Removing
   the seat panel and chip art is what stops the line segmenter cutting the number.
2. **Grid boxes cut their own numbers.** `seat_tl_stack` ended at x=112 while the digits
   ran to x=122, so the trailing `K` was outside the crop. All five stack boxes were refit
   to the union of measured spans (tools/fit_stack_grids.py), which also removed the
   +5..+10 px systematic offset.

## 5. Known defects and open gaps

1. **Pot line on desktop frames is unverified** - `252K` is plausible, `1176K` is not
   (conf 0.41). The pot band reader has never been checked against labels on these frames.
2. **Winner amounts (`+1.19M`) do not decode yet**, so the ledger knows who won but not how much.
3. **`showdown_win2_cards` is an empty box** - a second winner's row has never been measured.
4. **Seat presence varies by layout**: `seat_tr` in 091244 sits on bare felt because no
   player is there. The abstain handles it, but there is no positive "seat is empty" state
   in the output yet - empty and unread are currently the same record.
5. **Nicknames / flags / avatars / timer are not captured**, by choice so far.
6. **Sample size**: three desktop frames. The accuracy table above is 15 observations; the
   99.99% target needs orders of magnitude more labelled frames, from the video or live.
7. **OCR confidence is not a trust signal** - `555` came back at 0.9988. Trust comes from
   the ink gate and the amount grammar, and any future threshold must be set on measured
   exact-match, never on conf.
