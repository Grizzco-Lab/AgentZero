"""What a net did in real games (``python -m agentzero.rl.waves.games <log> ...``): the sums of a round.

``grizzco-bot play`` ends every job with a line of JSON of what the game's own rows say came of it; a log
holds one a line, whatever stands before it.
"""

import json
import sys
from pathlib import Path


def read_results(path: str | Path) -> list[dict]:
    """The jobs of a log."""
    lines = Path(path).read_text().splitlines()
    return [
        json.loads(line[line.index("{") :])
        for line in lines
        if line.rstrip().endswith("}")
    ]


def totals(games: list[dict]) -> dict:
    """Seconds alive with their standard error, first waves cleared, and bosses killed, eggs home and lives'
    worth of HP lost, by the game and the minute."""
    n, seconds = len(games), [game["seconds_alive"] for game in games]
    mean = sum(seconds) / n
    error = (sum((s - mean) ** 2 for s in seconds) / max(n - 1, 1) / n) ** 0.5
    bosses, eggs, hurt = (
        sum(g[name] for g in games) for name in ("boss_kills", "eggs", "hurt")
    )
    minutes = sum(seconds) / 60
    return {
        "games": n,
        "alive_s": round(mean, 1),
        "alive_error_s": round(error, 1),
        "cleared": sum(bool(game["cleared_wave1"]) for game in games),
        "bosses": round(bosses / n, 2),
        "bosses_min": round(bosses / minutes, 2),
        "eggs": round(eggs / n, 2),
        "eggs_min": round(eggs / minutes, 2),
        "lives_lost_min": round(hurt / 1000 / minutes, 2),
    }


def main() -> None:
    for path in sys.argv[1:]:
        games = read_results(path)
        print(path, json.dumps(totals(games)) if games else "no game")


if __name__ == "__main__":
    main()
