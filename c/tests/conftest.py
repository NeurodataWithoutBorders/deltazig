import pathlib
import sys

# The tests compare the library with the reference decoder in reference/.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "reference"))
