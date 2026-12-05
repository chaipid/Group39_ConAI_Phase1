"""Allow `python -m custody_assistant`."""

import sys

from .cli import main

sys.exit(main())
