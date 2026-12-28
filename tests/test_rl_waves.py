"""Whole waves: the net and its file, the pay of a move, the seed's draw, and the learner against a stand-in
for the bot's gym."""

import json
import struct
import sys

import numpy as np
import pytest
import torch

from agentzero.rl.reset import high_tide_seed, tides_of, waves_of
from agentzero.rl.waves import games, learn
from agentzero.rl.waves import gym as G
from agentzero.rl.waves.sets import OWN, Sets, chance


def told(**columns) -> np.ndarray:
    """A job's rows with the columns given, the rest zero, alive at full HP, a move every 12 frames."""
    n = len(next(iter(columns.values())))
    rows = np.zeros((n, len(G.TOLD)), np.float32)
    rows[:, G.COLUMN["hp"]], rows[:, G.COLUMN["alive"]] = 1000, 1
    rows[:, G.COLUMN["t"]] = 12 * np.arange(n)
    for name, values in columns.items():
        rows[:, G.COLUMN[name]] = values
    return rows


def pages(n: int, sees: int = G.SEES) -> torch.Tensor:
    """Pages with two lessers and one boss."""
    x = torch.zeros(n, sees)
    x[:, :OWN] = torch.randn(n, OWN)
    x[:, OWN : OWN + 2 * G.LESSER] = torch.randn(n, 2 * G.LESSER)
    boss = OWN + G.LESSERS * G.LESSER
    x[:, boss : boss + G.BOSS] = torch.randn(n, G.BOSS)
    return x


@pytest.mark.parametrize("sees", [G.SEES, G.SEES + G.GOAL])
def test_a_net_comes_back_from_its_file(tmp_path, sees):
    for value in (False, True):
        net = Sets(32, value=value, sees=sees)
        again = Sets(32, value=value, sees=sees)
        net.write(tmp_path / "net")
        again.read(tmp_path / "net")
        x = pages(3, sees)
        assert torch.equal(net(x), again(x))
        with pytest.raises(ValueError):
            Sets(32, value=not value, sees=sees).read(tmp_path / "net")


def test_a_nets_file_begins_as_the_bot_reads_it(tmp_path):
    net = Sets(32)
    net.write(tmp_path / "net")
    data = (tmp_path / "net").read_bytes()
    assert data[:4] == b"SETS"
    assert struct.unpack_from("<3I", data, 4) == (1, G.LESSER, 64)
    # By input: the first input's weights to all outputs first
    first = np.frombuffer(data, "<f4", 64, 16)
    assert np.array_equal(first, net.kinds[0][0].weight[:, 0].detach().numpy())
    numbers = sum(p.numel() for p in net.parameters())
    assert len(data) == 8 + 8 * len(net.layers()) + 4 * numbers


def test_a_net_that_learns_of_goals_plays_as_before_without_one(tmp_path):
    before = Sets(32)
    before.write(tmp_path / "net")
    after = Sets(32, sees=G.SEES + G.GOAL)
    after.read(tmp_path / "net")
    x = pages(4, G.SEES + G.GOAL)
    assert torch.allclose(before(x[:, : G.SEES]), after(x), atol=1e-6)
    x[:, G.SEES + 8] = 1.0  # a stay is the goal's advice
    assert (after(x)[:, 0] > before(x[:, : G.SEES])[:, 0] + 0.5).all()


def test_scores_have_their_places_and_nothing_impossible_is_drawn():
    x = pages(5)
    scores = Sets(32)(x)
    assert scores.shape == (5, G.ACTS + G.GUNS + G.LONGS)
    odds = scores.split([G.ACTS, G.GUNS, G.LONGS], 1)[1].softmax(1)
    assert (odds[:, 4:] == 0).all()  # one boss is there: the gun goes to no other
    assert (scores[:, -1] < -1e8).all()  # no special in hand
    x[:, G.SEES - 1] = 1.0
    assert (Sets(32)(x)[:, -1] > -10).all()


def test_the_order_of_a_kind_says_nothing():
    net, x = Sets(32), pages(2)
    turned = x.clone()
    a, b = slice(OWN, OWN + G.LESSER), slice(OWN + G.LESSER, OWN + 2 * G.LESSER)
    turned[:, a], turned[:, b] = x[:, b], x[:, a]
    assert torch.allclose(net(x), net(turned), atol=1e-5)


def test_a_move_is_paid_for_what_it_changed():
    s = learn.Settings(gamma=1.0, alive=0.0)
    # An egg taken, then banked; then the wave goes on and is over
    paid, discount = learn.rewards(told(held=[0, 1, 0, 0], banked=[0, 0, 1, 1]), s)
    assert np.allclose(discount, 1)
    assert paid[0] == pytest.approx(0.8)
    assert paid[1] == pytest.approx(1 - 0.8)
    # All of it: one egg, less the worth of the state it began in, which ends with the wave
    assert paid.sum() == pytest.approx(1 - s.hp)
    dead, _ = learn.rewards(told(hp=[1000, 0], alive=[1, 0]), s)
    assert dead[0] == pytest.approx(-s.hp - s.death)


def test_a_longer_move_leaves_less_of_what_comes():
    _, discount = learn.rewards(told(t=[0, 12, 60]), learn.Settings(gamma=0.9))
    assert np.allclose(discount, [0.9, 0.9**4])


def test_advantages_of_a_made_up_job():
    paid, discount = np.array([1.0, 0.0, 2.0]), np.array([0.5, 0.5, 0.5])
    values = np.array([0.5, 1.0, 1.0, 9.0])  # the last state's counts for nothing
    # With lam 1 they are the returns less the values: 1 + (0 + 2 / 2) / 2, ...
    assert np.allclose(learn.advantages(paid, discount, values, 1.0), [1.0, 0.0, 1.0])
    # With lam 0 a step's own error
    assert np.allclose(learn.advantages(paid, discount, values, 0.0), [1.0, -0.5, 1.0])


def test_of_two_tries_that_begin_alike_the_better_is_kept():
    moves = torch.tensor([[[1, 0, 0], [2, 0, 0], [1, 0, 0]]])
    there = torch.ones(1, 3, dtype=torch.bool)
    out = learn.repeated(moves, there, torch.tensor([[0.0, 1.0, 2.0]]))
    assert out.tolist() == [[True, False, False]]
    assert learn.repeated(moves, there, torch.zeros(1, 3)).tolist() == [
        [False, False, True]
    ]


def test_a_look_teaches_the_move_that_came_out_best():
    torch.manual_seed(0)
    settings = learn.Settings(lookn=64)
    net = Sets(32)
    lessons = learn.Lessons(net, settings, "cpu")
    seen = pages(8).numpy().astype(np.float16)
    tries = np.full((7, 4, G.TRY), -1, np.float32)
    tries[:, 0], tries[:, 1] = (0, 0, 0, 8, 0.0), (5, 1, 0, 8, 1.0)
    said = lessons.take([{"seen": seen, "tries": tries}], net)
    assert said["looks"] == len(lessons) == 7 and said["best_new"] == 1.0
    _, _, should, there = lessons.kept
    assert there.tolist() == [[True, True, False, False]] * 7
    assert (should[:, 1] > 10 * should[:, 0]).all()
    adam = torch.optim.Adam(net.parameters(), 1e-3)
    x, move = (
        torch.from_numpy(seen[:-1]).float(),
        torch.tensor([[[5, 1, 0]]]).expand(7, -1, -1),
    )
    before = chance(net(x), move).mean()
    for _ in range(20):
        adam.zero_grad()
        lessons.loss().backward()
        adam.step()
    assert chance(net(x), move).mean() > before


def test_known_seeds_draw_the_waves_their_games_had():
    # Hazard 100, each game's first wave: its water and its night event
    at_100 = {
        (552830877, 3437062130, 2926707225, 3386846615): (1, 3),
        (3390742117, 1342234658, 792120332, 730621735): (2, 0),
        (1380425678, 3128007347, 3635064153, 322767912): (1, 1),
        (2206442147, 414564686, 3430180390, 209740950): (1, 2),
        (3330537575, 2430374890, 4166497942, 2204749484): (2, 7),
    }
    for seed, first in at_100.items():
        assert waves_of(list(seed), 100)[0] == first
        assert waves_of(list(seed))[0] == (2, 0)
    # The lowest hazard: procon-rs's new_job.py has these three waves of the same draw
    assert tides_of([0x1ABEF0A4, 0xB3F3CA06, 0xCC9A6261, 0x3D9A4D62]) == [2, 1, 0]
    assert tides_of([0xDBB54F6B, 0x95E5EFF3, 0xA18ED0DE, 0x25D978E7]) == [1, 2, 0]
    seed = high_tide_seed(np.random.default_rng(1), hazard=100)
    assert waves_of(seed, 100) == [(2, 0)] * 3


def test_a_job_is_read_as_the_bot_writes_it():
    rows, seen = told(t=[0, 12, 24]), np.ones((3, 5), np.float16)
    head = struct.pack("<II", 3, 77) + rows.tobytes() + seen.tobytes()
    job = G.read_job(head, 5)
    assert (
        job["at"] == 77
        and np.array_equal(job["told"], rows)
        and job["seen"].shape == (3, 5)
    )
    tries = np.arange(2 * 4 * G.TRY, dtype=np.float32)
    assert G.read_job(head + tries.tobytes(), 5)["tries"].shape == (2, 4, G.TRY)
    eye = bytes(3 * (G.WAYS * G.EYE_MAP + 2 * G.EYE_OWN))
    job = G.read_job(head + eye, 5)
    assert job["map"].shape == (3, G.WAYS * G.EYE_MAP) and job["own"].shape == (
        3,
        G.EYE_OWN,
    )


def test_a_round_in_sums():
    jobs = [
        {
            "told": told(t=[0, 1800], killed=[0, 1], bosses=[2, 1], banked=[0, 3]),
            "by": {"Chum": 500},
        },
        {
            "told": told(t=[0, 1800], alive=[1, 0], hp=[1000, 0]),
            "by": {"Chum": 500, "us see": 9},
        },
    ]
    said = G.summary(jobs)
    assert (said["sec"], said["lived"], said["deaths_min"], said["kills_min"]) == (
        30,
        0.5,
        1,
        1,
    )
    assert (said["eggs_min"], said["boss_life_s"], said["bosses"]) == (3, 60, 1)
    assert G.hurt_by(jobs) == {"Chum": 1000}
    assert G.goal_summary(jobs) == {}


def test_real_games_in_sums(tmp_path):
    row = {
        "seconds_alive": 60.0,
        "cleared_wave1": True,
        "boss_kills": 2,
        "eggs": 3,
        "hurt": 1500,
    }
    log = tmp_path / "log"
    log.write_text(
        f"a seed 1 {json.dumps(row)}\nno job\nb seed 2 {json.dumps({**row, 'eggs': 1})}\n"
    )
    said = games.totals(games.read_results(log))
    assert (
        said["games"],
        said["eggs"],
        said["bosses_min"],
        said["lives_lost_min"],
    ) == (2, 2, 2, 1.5)


STAND_IN = """
import json, sys
import numpy as np
SEES, ACTS, GUNS, LONGS, TOLD = map(int, sys.argv[1].split(","))
print(f"ready 1 moments, {SEES} seen, {ACTS} acts, {GUNS} guns, 3 longs, {TOLD} told", flush=True)
for line in sys.stdin:
    weights, out, jobs, seed, how, level = line.split()
    assert open(weights, "rb").read(4) == b"SETS"
    rng = np.random.default_rng(int(seed))
    for k in range(int(jobs)):
        n = int(rng.integers(3, 9))
        told = np.zeros((n, TOLD), "<f4")
        told[:, 0] = rng.integers(0, ACTS, n)
        told[:, 1], told[:, 2] = rng.integers(0, 3, n), rng.integers(0, 3, n)
        told[:, 3], told[:, 4], told[:, 14] = -5.0, 1000, 1
        told[:, 15] = 12 * np.arange(n)
        told[-1, 14] = k % 2
        data = np.uint32([n, 0]).tobytes() + told.tobytes()
        data += rng.normal(size=(n, SEES)).astype("<f2").tobytes()
        if how == "teach":
            tries = np.concatenate([told[:-1, None, :3].repeat(4, 1), rng.random((n - 1, 4, 2))], 2)
            tries[:, :, 0] = np.arange(4)
            data += tries.astype("<f4").tobytes()
        open(f"{out}.{k}", "wb").write(data)
        if how == "greedy":
            json.dump({"Chum": 100}, open(f"{out}.{k}.json", "w"))
    print("done", jobs, flush=True)
"""


def test_the_learner_runs_goes_on_and_stops(tmp_path):
    """Against a stand-in for the bot, whose jobs are noise: the round, its steps, the looks, the exam, the
    files, a setting changed while it runs, and going on from the save."""
    stand_in = tmp_path / "bot.py"
    stand_in.write_text(STAND_IN)
    layout = f"{G.SEES},{G.ACTS},{G.GUNS},{G.LONGS},{len(G.TOLD)}"
    run = tmp_path / "run"
    bot = f"{sys.executable} {stand_in} {layout}"
    args = [str(run), "--bot", bot, "--starts", "a", "--exam", "b", "--device", "cpu"]
    small = [
        "trunk=32",
        "vtrunk=32",
        "jobs=32",
        "batch=64",
        "epochs=2",
        "warm=1",
        "examjobs=64",
        "exams=h100",
        "threads=1",
    ]
    small += ["looks=4x2x24", "lookbatch=8", "lookmin=1", "lookn=8"]
    learn.main([*args, *small, "rounds=3"])
    lines = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    rounds = [line for line in lines if "moves" in line]
    assert [line["round"] for line in rounds] == [0, 1, 2]
    assert all(line["steps"] > 0 and np.isfinite(line["ent"]) for line in rounds)
    exam = next(line for line in lines if "eval" in line)
    assert exam["jobs"] == 64 and exam["lived"] == 0.5 and exam["hurt"]
    Sets(32).read(run / "latest.net")
    Sets(32, value=True).read(run / "latest.net.v")

    (run / "ctl.json").write_text(
        json.dumps({"lr": 1e-4, "levels": "h40-100", "rounds": 4})
    )
    learn.main([*args, *small])
    lines = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert {"set": "levels", "to": "h40-100", "round": 3} in lines
    assert [line["round"] for line in lines if "moves" in line] == [0, 1, 2, 3]
    (run / "STOP").touch()
    learn.main([*args, *small])
    assert (run / "log.jsonl").read_text().count('"moves"') == 4


def test_a_gym_of_another_layout_is_refused(tmp_path):
    stand_in = tmp_path / "bot.py"
    stand_in.write_text(STAND_IN)
    with pytest.raises(ValueError):
        G.Gym([sys.executable, str(stand_in), "10,28,8,4,18"], "a")
