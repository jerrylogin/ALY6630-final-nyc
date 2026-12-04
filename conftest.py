"""Make `import src...` work when pytest runs from final_nyc/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
