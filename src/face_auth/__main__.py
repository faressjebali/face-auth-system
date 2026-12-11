"""Allow ``python -m face_auth`` to run the CLI."""

import sys

from .main import main

sys.exit(main())
