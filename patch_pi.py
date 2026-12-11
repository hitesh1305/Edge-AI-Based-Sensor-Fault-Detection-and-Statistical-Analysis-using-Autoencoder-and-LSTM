
from pathlib import Path
import shutil

p = Path("src/run_inference.py")
s = p.read_text()

old = """    for sensor_index, sensor in enumerate(SENSOR_COLUMNS):

        signal = np.asarray(
            window[:, sensor_index],
            dtype=np.float64
        )"""

new = """    for sensor in SENSOR_COLUMNS:

        sensor_index = FEATURE_COLUMNS.index(sensor)

        signal = np.asarray(
            window[:, sensor_index],
            dtype=np.float64
        )"""

if old not in s:
    raise SystemExit("STOP: Expected original wavelet loop not found. No changes made.")

compile(s.replace(old, new, 1), str(p), "exec")
shutil.copy2(p, str(p) + ".backup")
p.write_text(s.replace(old, new, 1))

print("SUCCESS: Pi wavelet sensor mapping corrected.")
