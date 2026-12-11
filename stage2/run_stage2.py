"""Run the Stage 2 checkout directly with an existing Python environment."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from qlf_stage2.cli import main

    main()
