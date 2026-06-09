import mujoco
import mujoco.viewer
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
xml_path = PROJECT_ROOT / "ping_pong_mujoco" / "models" / "ping_pong.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))
data  = mujoco.MjData(model)

# Carica la home pose dal keyframe
mujoco.mj_resetDataKeyframe(model, data, 0)
# Applica la FK per aggiornare xpos/xmat prima di aprire il viewer
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.azimuth   = 135
    viewer.cam.elevation = -20
    viewer.cam.distance  = 4.0
    viewer.cam.lookat[:] = [0, 0, 0.8]

    # Stampa diagnostica orientamento racchetta
    gid  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "racket_geom")
    gmat = data.geom_xmat[gid].reshape(3, 3)
    print(f"Racket face normal (world): {gmat[:,2].round(3)}  → atteso [-1, 0, 0]")
    print(f"Racket face up     (world): {gmat[:,1].round(3)}  → atteso [ 0, 0, 1]")

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
