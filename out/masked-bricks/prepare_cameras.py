"""Export three original Blender camera frames as native CPU benchmark inputs."""
import json
import math
import sys
from pathlib import Path

transforms = json.loads(Path(sys.argv[1]).read_text())
angle_y = math.degrees(transforms["camera_angle_x"])  # Square benchmark image.
for frame_id in (0, 37, 79):
    matrix = transforms["frames"][frame_id]["transform_matrix"]
    origin = [row[3] for row in matrix[:3]]
    target = [row[3] - row[2] for row in matrix[:3]]
    up = [row[1] for row in matrix[:3]]
    print(*origin, *target, *up, angle_y)
