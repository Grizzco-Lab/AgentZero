"""Every step after the other: the finders, the places, the bot's file, the tables and the page."""

import subprocess
import sys

for step in ("run", "spots", "bot", "put"):
    subprocess.run([sys.executable, "-s", "-m", f"agentzero.catalog.moves.{step}"], check=True)
