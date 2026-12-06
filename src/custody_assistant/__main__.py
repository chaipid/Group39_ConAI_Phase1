"""Allow `python -m custody_assistant`."""

import sys

from .cli import main

# Exit with main()'s return code so a script or test harness can tell success (0) from a start-up failure (2).
sys.exit(main())
