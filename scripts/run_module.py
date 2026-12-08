"""Runs a module's ``main()`` with a code folder first on the path, in as little
memory as can be: ``run_module.py CODE_DIR MODULE ARGS...``. The queue's
``agentzero-queue stop`` finds the program's source by those two words."""

import importlib
import sys
from pathlib import Path

if __name__ == "__main__":
    code, target, rest = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    sys.path.insert(0, str(code))
    sys.argv = [target, *rest]
    importlib.import_module(target).main()
