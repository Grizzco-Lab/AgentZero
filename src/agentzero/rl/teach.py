"""A short supervised pass on a person's positions (``python -m agentzero.rl.teach``): new tokens
and gates only, the old weights as they are, on what the person did over the first frames of the
chunk: the 5 buttons and the push, the plan nearest what they did, its score and its numbers.
The result is the teacher (``train2 --teacher``), the whole model, which the KL's frozen copy
becomes; ``--frozen`` then writes its outputs into a replay's frozen columns, in its place."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.data.controller import BUTTON_NAMES
from agentzero.policy.events import split_direct
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS, FRAMES_PER_POSITION, PLAN_FRAMES
from agentzero.rl.policy2 import StatePolicy
from agentzero.rl.replay2 import CONTEXT, Replay2
from agentzero.rl.sac2 import Sac2, Sac2Config

PUSHED_FROM = 0.1
"""The emulator's deadzone: under it, the stick has not moved the player."""
HELD_OUT = 0.1
"""The last jobs' share of the positions, measured and never learned from."""


def loss_of(sac: Sac2, read: dict, numbers: torch.Tensor, pressed: torch.Tensor) -> dict:
    """The outputs' first frames against what the person did, in the numbers the critic reads."""
    d = sac.distribution(read)
    parts = split_direct(read["direct"].float()[:, :FRAMES_PER_POSITION], totals=True, plans=True)
    button = F.binary_cross_entropy_with_logits(parts["buttons"][..., sac.indices].mean(1), pressed.float())
    moved = numbers[:, :2].norm(dim=-1) > PUSHED_FROM
    push = F.binary_cross_entropy_with_logits(parts["pushed"][..., 0].mean(1), moved.float())
    # A plan's numbers as a push would use them, the camera's alone without one; the camera's error counts
    # double, its numbers running smaller, as in the small actor's cloning
    action = d["action"][torch.arange(len(numbers)), :, moved.long()]
    distance = (((action - numbers[:, None]) ** 2) * action.new_tensor((1.0, 1.0, 2.0, 2.0))).sum(-1)
    nearest = distance.detach().argmin(1)
    vector = distance.gather(1, nearest[:, None]).mean()
    score = F.cross_entropy(read["scores"].float(), nearest)
    return {"button": button, "push": push, "vector": vector, "score": score, "total": button + push + vector + score}


def job_numbers(replay: Replay2) -> np.ndarray:
    """Each place's job, counted from the start of the replay."""
    return np.cumsum(np.array(replay.columns["seen"][: replay.size]) == 0)


@torch.no_grad()
def write_frozen(replay: Replay2, policy: StatePolicy, tok, device: str, indices: list[int], batch: int = 64) -> int:
    """The frozen copy's outputs at each place with a full window; how many."""
    c = replay.columns
    places = np.flatnonzero(np.array(c["seen"][: replay.size]) >= CONTEXT - 1)
    for start in range(0, len(places), batch):
        at = places[start : start + batch]
        o = replay.state(at, device)
        with torch.autocast("cuda", torch.bfloat16):
            read = policy.frozen_read(replay.windows(at, device), tok(o["vision"]), o, o["weapon"])
        parts = split_direct(read["direct"].float()[:, :FRAMES_PER_POSITION], totals=True, plans=True)
        c["scores"][at] = read["scores"].float().cpu().numpy()
        c["plans"][at] = read["plans"].float()[:, :, list(PLAN_FRAMES)].cpu().numpy()
        c["ev13_buttons"][at] = torch.sigmoid(parts["buttons"][..., indices]).float().cpu().numpy()
        c["pushed"][at] = torch.sigmoid(parts["pushed"][..., 0]).float().cpu().numpy()
    replay.save()
    return len(places)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", type=Path, required=True, help="the person's positions")
    parser.add_argument("--capacity", type=int, default=30_000)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--start", type=Path, help="a run's resume.pt: its model, not the prior alone")
    parser.add_argument("--out", type=Path, required=True, help="the teacher")
    parser.add_argument("--frozen", type=Path, nargs="*", default=[], help="replay:capacity folders to write")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    pca_saved = torch.load(args.pca, weights_only=True)
    pca = V.Pca(pca_saved, device)
    policy = StatePolicy(args.prior, device)
    if args.start:
        policy.load_state_dict(
            torch.load(args.start, map_location=device, weights_only=False)["sac"]["policy"], strict=False
        )
    sac = Sac2(policy, Sac2Config(), device)
    sac.indices = [BUTTON_NAMES.index(b) for b in BUTTONS]
    old, new = policy.trainable()
    for p in old:
        p.requires_grad_(False)
    opt = torch.optim.Adam(new, args.lr)
    vision = (V.TOKENS, pca_saved["basis"].shape[1])
    replay = Replay2(args.replay, args.capacity, 512, vision)
    tok = lambda z: ((z * pca.pca_scale) @ pca.pca_basis.T + pca.pca_mean)[:, 1:]

    jobs = job_numbers(replay)
    every = np.flatnonzero(replay._good(np.arange(replay.size), 1))
    # The last jobs aside, whole
    held_from = jobs[every[int(len(every) * (1 - HELD_OUT))]]
    train, held = every[jobs[every] < held_from], every[jobs[every] >= held_from]
    print(f"{len(train)} positions to learn from, {len(held)} held out, of {jobs[-1]} jobs", flush=True)
    rng = np.random.default_rng(0)

    def batch_of(places):
        places = np.sort(places)
        o = replay.state(places, device)
        numbers, pressed = replay.action(places, device)
        return replay.windows(places, device), tok(o["vision"]), o, numbers, pressed

    def measure(places) -> dict:
        totals: dict = {}
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for start in range(0, len(places), args.batch):
                windows, newest, o, numbers, pressed = batch_of(places[start : start + args.batch])
                read = policy.read(windows, newest, o, o["weapon"])
                for k, v in loss_of(sac, read, numbers, pressed).items():
                    totals[k] = totals.get(k, 0.0) + float(v) * len(numbers)
        return {k: round(v / len(places), 4) for k, v in totals.items()}

    print("held out, before", measure(held), flush=True)
    for step in range(1, args.steps + 1):
        windows, newest, o, numbers, pressed = batch_of(rng.choice(train, args.batch))
        with torch.autocast("cuda", torch.bfloat16):
            read = policy.read(windows, newest, o, o["weapon"], again=True)
            loss = loss_of(sac, read, numbers, pressed)
        opt.zero_grad(set_to_none=True)
        loss["total"].backward()
        opt.step()
        if step % 200 == 0:
            gate = float(policy.state_gates.abs().mean())
            print(step, {k: round(float(v), 3) for k, v in loss.items()}, "gate", round(gate, 4), flush=True)
    print("held out, after", measure(held), flush=True)
    for p in old:
        p.requires_grad_(True)
    saved = policy.state_for_save()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, args.out)
    print("saved", args.out, flush=True)
    policy.teach(saved)
    print("the person's frozen columns", write_frozen(replay, policy, tok, device, sac.indices), flush=True)
    for spec in args.frozen:
        folder, capacity = str(spec).rsplit(":", 1)
        other = Replay2(Path(folder), int(capacity), 512, vision)
        print(folder, write_frozen(other, policy, tok, device, sac.indices), flush=True)


if __name__ == "__main__":
    main()
