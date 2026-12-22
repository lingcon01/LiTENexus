import sys
from pathlib import Path

# Uni-Core adds models/ to sys.path when loading this package via --user-dir.
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import litenclip.tasks
import litenclip.data
import litenclip.models
import litenclip.losses
import litenclip.utils
