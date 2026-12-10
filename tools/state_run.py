"""End-to-end run: video -> changed frames -> dataset/raw -> table_state -> per-frame hand readout.

This is the piece that connects the detector to something usable. Everything before it (sample_preview,
scan_changes) produced previews for humans; everything after it (table_state, audit_cmp) expects frames that
are already sitting in dataset/raw with names it can pass around. This script is the seam between the two:
it decodes the video in order (seeks are unreliable, so it walks the stream), keeps only frames whose
difference from the previous kept frame passes a threshold -- a hand is dealt, the turn comes, a result
banner appears -- writes those as the .jpg names table_state expects, and then calls table_state in batches
so the output is one record per frame with board, hero and the PLO hand.

Usage:
    py -3 tools/state_run.py [video]                    # 60 s steps over the whole clip
    STEP_S=10 MAX_FRAMES=40 py -3 tools/state_run.py    # denser, capped
    py -3 tools/state_run.py --dry-run f00123s_003690.jpg   # skip the video, just read existing frames
"""
import json
import os
import subprocess
import sys
from collections import Counter
from itertools import combinations, product

import av
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs", "table_state")
DEFAULT_VIDEO = r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"

STEP_S = float(os.environ.get("STEP_S", "60"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "0"))         # 0 = no cap
DIFF_THRESH = float(os.environ.get("DIFF_THRESH", "0.012"))
BATCH = int(os.environ.get("BATCH", "16"))                  # frames per table_state call


def crop_box(shape):
    """The app window in config/window.json is measured at the video's native size; scale it to this frame.

    dataset/raw frames are the portrait client window (744x1130), and table_state's --board/--hero fractions
    and config/slots.json are all calibrated in that frame. A raw 1280x720 desktop screenshot has no such
    band at all, so an uncropped video frame makes the band slice empty and table_state dies inside np.percentile.
    """
    h, w = shape
    with open(os.path.join(BASE, "config", "window.json"), encoding="utf-8") as fh:
        win = json.load(fh)
    sx, sy = w / float(win.get("native_w", 2560)), h / float(win.get("native_h", 1440))
    x0, y0 = int(win["x"] * sx), int(win["y"] * sy)
    x1, y1 = int((win["x"] + win["w"]) * sx), int((win["y"] + win["h"]) * sy)
    return x0, y0, x1, y1


def grab(path, step_s, cap):
    """Yield (t_seconds, PIL.Image) at >= step_s spacing, skipping frames that look unchanged."""
    c = av.open(path)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    last = None
    next_t = 0.0
    out = []
    for frame in c.decode(s):
        t = float(frame.pts * s.time_base)
        if t + 1e-6 < next_t:
            continue
        next_t = t + step_s
        img = frame.to_image()
        box = crop_box((img.height, img.width))
        img = img.crop(box)                    # the portrait client window, as dataset/raw stores it
        a = np.asarray(img.convert("L"), dtype=np.float32)
        if last is not None:
            diff = float(np.abs(a - last).mean()) / 255.0
            if diff < DIFF_THRESH:
                continue          # same board, same hero: nothing new to read
        last = a
        out.append((t, img))
        if cap and len(out) >= cap:
            break
    c.close()
    return out


def table_state(names, tag):
    """One table_state call over a batch of frame names; returns its JSON records."""
    jpath = os.path.join(RUNS, f"{tag}_{names[0][:6]}.json")
    cmd = [sys.executable, os.path.join(HERE, "table_state.py"), *names, "--json",
           os.path.relpath(jpath, BASE)]
    # The pot line is only read when a glyph bank exists for this table; it is fitted
    # by _pot_bank.py from frames whose amount was read by eye, so a new table without
    # those labels simply gets no pot field rather than a guessed one.
    if os.path.exists(os.path.join(BASE, "config", "pot_glyphs.json")):
        cmd += ["--pot-bank"]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if not os.path.exists(jpath):
        print(f"  table_state failed: {r.stderr.strip()[:300]}")
        return []
    with open(jpath, encoding="utf-8") as fh:
        recs = json.load(fh)
    os.remove(jpath)
    return recs


def plo_name(hero, board):
    """Best PLO hand name for a hero: the client scores with exactly 2 hole cards + 3 board cards.

    A card whose suit could not be read comes back as a rank with "?" (15 frames in this clip do that). The
    rating must not collapse to None for those: the rank is known, so the hand is scored over every suit the
    card could be, which is what a player would say out loud — "nines full, assuming that heart holds".
    Returns (hand_name, suit_was_guessed).
    """
    if len(hero) != 5 or len(board) < 3:
        return None
    from hand_eval import HAND_NAME, RV, score5      # tools/hand_eval.py

    def parse(cards):
        # stream codes are "10c"/"6c"/"ad"; score5 wants (rank_value, suit). Suit "?" -> rank only.
        out = []
        for c in cards:
            rank, suit = (c[:-1], c[-1])
            if rank not in RV:
                return None
            out.append((RV[rank], suit))
        return out

    hs, bs = parse(hero), parse(board)
    if hs is None or bs is None:
        return None
    loose = [x for x in hs + bs if x[1] not in "cdhs"]
    if len(loose) > 3:
        return None            # too many unknown suits: any rating here is guesswork, not a read

    def fill(cards):
        unknown = [i for i, x in enumerate(cards) if x[1] not in "cdhs"]
        for suits in product("cdhs", repeat=len(unknown)):
            out = list(cards)
            for i, s in zip(unknown, suits):
                out[i] = (out[i][0], s)
            yield out

    best = max((score5(list(hh) + list(bb))
                for hf in fill(hs) for bf in fill(bs)
                for hh in combinations(hf, 2) for bb in combinations(bf, 3)), key=lambda s: s[0])
    return HAND_NAME[best[0]], bool(loose)


def segment(recs):
    """Group consecutive frames into hands: a new hand starts when the board shrinks or hero shares <2 cards."""
    hands, cur = [], []
    for r in recs:
        if cur and (len(r["board"]) < len(cur[-1]["board"])
                    or len(set(r["hero"]) & set(cur[-1]["hero"])) < 2):
            hands.append(cur)
            cur = []
        cur.append(r)
    if cur:
        hands.append(cur)
    return hands


def vote(recs):
    """Add r["hero_v"] / r["board_v"]: the majority read of each hero slot across the frames of one hand.

    Measured on the 20 labelled stream frames (tools/vote_score.py): single frame 91/98 correct, voted 97/98.
    The three guards there are load-bearing -- without them the vote scored 87/98:
      * only frames showing the SAME hero count vote together (pre-flop shows 3 hero cards, later 5, so the
        naive vote invented cards a pre-flop frame never displayed);
      * hands with fewer than 3 frames get no vote (two disagreeing frames give every card support 1, which
        deleted the whole hero list);
      * an exact tie keeps this frame's own read instead of Counter's arbitrary pick.
    """
    for h in segment(recs):
        for r in h:
            if len(h) < 3:
                r["hero_v"], r["board_v"] = list(r["hero"]), list(r["board"])
                continue
            n = len(r["hero"])
            pool = [x for x in h if len(x["hero"]) == n] or h
            slots = []
            for i in range(n):
                vals = [x["hero"][i] for x in pool if len(x["hero"]) > i]
                if not vals:
                    continue
                cnt = Counter(vals)
                top, k = cnt.most_common(1)[0]
                if k * 2 <= len(vals):
                    slots.append(r["hero"][i])
                elif k >= 2 or len(pool) == 1:
                    slots.append(top)
            r["hero_v"] = slots
            # Board is voted as a whole readout, not per slot. Slot voting produced duplicated cards
            # (vid_t03431 -> 6s,2d,6s,7s,4s): when frames disagree about how many board cards are visible,
            # slot i of one frame is a different street position than slot i of another. Voting the complete
            # board of the fullest frames keeps a board that was actually seen on the table.
            nb = max(len(x["board"]) for x in pool)
            cands = [tuple(x["board"]) for x in pool if len(x["board"]) == nb]
            top, k = Counter(cands).most_common(1)[0]
            r["board_v"] = list(r["board"]) if (k * 2 <= len(cands) and len(r["board"]) == nb) else list(top)
    return recs


def pot_actions(h):
    """The pot line as a betting-action series for one hand.

    The client redraws the centre pot line every time any player puts money in, so
    successive frames carry successive amounts: 78,000 -> 410K -> 720K is three
    contributions, not three readings of one number. Walk the hand's frames in time
    order, drop the ones whose pot line did not parse, and collapse a run of equal
    amounts to a single action -- that run is the same pot re-read, not a call and a
    raise that happened to cost the same.

    'delta' is the size of the contribution that action represents. A negative delta
    is recorded, not hidden: it is either the hand ending (the client resets the line
    for the next hand) or a misread glyph, and both are worth seeing in the record.

    This is only as fine-grained as the frame sampler. Frames are grabbed every
    STEP_S seconds, so two bets landing between one sample and the next arrive as a
    single combined jump -- the delta is real, but it is the sum of those bets.
    """
    tsec = lambda r: int(os.path.splitext(r["frame"])[0].split("_t")[-1]) if "_t" in r["frame"] else -1
    out = []
    prev = None
    for r in h:
        p = r.get("pot")
        if not p or p.get("amount") is None:
            continue
        amt = p["amount"]
        if amt == prev:
            continue
        out.append({"t": tsec(r), "frame": r["frame"], "text": p["text"],
                    "amount": amt, "delta": None if prev is None else amt - prev,
                    "conf": p.get("conf")})
        prev = amt
    return out


def main():
    argv = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)

    names = []
    if dry:
        names = argv
    else:
        video = argv[0] if argv else DEFAULT_VIDEO
        print(f"scanning {video} every {STEP_S:g}s (diff >= {DIFF_THRESH:g})")
        stamps = grab(video, STEP_S, MAX_FRAMES)
        print(f"  {len(stamps)} frames changed enough to read")
        for t, img in stamps:
            fn = f"vid_t{int(t):05d}.jpg"
            img.save(os.path.join(RAW, fn), quality=90)
            names.append(fn)

    recs = []
    for i in range(0, len(names), BATCH):
        for rec in table_state(names[i:i + BATCH], "stream"):
            rec["hand"] = rec.get("hand") or rec.get("board_hand") or None
            recs.append(rec)
    vote(recs)

    out_path = os.path.join(RUNS, "stream.jsonl")
    n_hand = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in recs:
            # the hand is re-derived from the voted cards, so a corrected card changes the hand too
            rated = plo_name(rec["hero_v"], rec["board_v"]) if len(rec["hero_v"]) == 5 else None
            rec["hand_v"], rec["hand_v_suit_guess"] = rated if rated else (rec["hand"], False)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("hand_v"):
                n_hand += 1
            mark = "" if rec["hero_v"] == rec["hero"] else "  (vote)"
            print(f"{rec['frame']}: board={','.join(rec['board_v']) or '-'} "
                  f"hero={','.join(rec['hero_v']) or '-'} hand={rec.get('hand_v') or '-'} "
                  f"backs={rec['backs']} junk={rec['junk']}{mark}")
    print(f"-> {out_path}   ({len(recs)} frames, {n_hand} with a readable hand)")

    # One record per HAND, not per frame. stream.jsonl is the audit trail; hands.jsonl is the product.
    # "disagree" counts distinct single-frame hero reads inside the hand: 0 means the frames all agreed, so
    # the hand is self-confirming and needs no human look; >0 is exactly where review effort should go.
    hpath = os.path.join(RUNS, "hands.jsonl")
    n_rated = 0
    with open(hpath, "w", encoding="utf-8") as fh:
        for i, h in enumerate(segment(recs)):
            rep = max(h, key=lambda r: (len(r["board_v"]), len(r["hero_v"])))
            rated = rep["hand_v"] if len(rep["hero_v"]) == 5 and len(rep["board_v"]) >= 3 else None
            if rated:
                n_rated += 1
            tsec = lambda r: int(os.path.splitext(r["frame"])[0].split("_t")[-1]) if "_t" in r["frame"] else -1
            acts = pot_actions(h)
            lastpot = acts[-1] if acts else None
            fh.write(json.dumps({"hand": i, "t0": tsec(h[0]), "t1": tsec(h[-1]),
                                 "frames": len(h), "hero": rep["hero_v"], "board": rep["board_v"],
                                 "hand_name": rated,
                                 "pot": lastpot["amount"] if lastpot else None,
                                 "pot_text": lastpot["text"] if lastpot else None,
                                 "pot_reads": sum(1 for r in h if r.get("pot")),
                                 "pot_actions": acts,
                                 "suit_guess": rep.get("hand_v_suit_guess", False),
                                 "disagree": len({tuple(r["hero"]) for r in h}) - 1,
                                 "backs": sum(r["backs"] for r in h),
                                 "junk": sum(r["junk"] for r in h),
                                 "frames_seen": [r["frame"] for r in h]}, ensure_ascii=False) + "\n")
    print(f"-> {hpath}   ({len(segment(recs))} hands, {n_rated} rated)")


if __name__ == "__main__":
    main()
