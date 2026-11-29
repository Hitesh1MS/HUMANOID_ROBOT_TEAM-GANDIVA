
import mujoco
import mujoco.viewer
import time
from pathlib import Path

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mujoco_menagerie"
    / "robotis_op3"
    / "scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)


body_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "body_link"
)

if body_id == -1:
    raise ValueError("body_link not found!")
print("\n--- JOINT INFORMATION ---")

for i in range(model.njnt):
    print(
        model.joint(i).name,
        "Type:", int(model.jnt_type[i])
    )

print("Torso mass:", model.body(body_id).mass)
print("Starting OP3 push test...")
print("A small force will be applied to the torso.")

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        
        if 2.0 <= data.time < 2.3:
            data.xfrc_applied[body_id, 0] = 10.0
        else:
            data.xfrc_applied[body_id, :] = 0
        print("force applied to torso:", data.xfrc_applied[body_id, :])
        mujoco.mj_step(model, data)
        viewer.sync()

        time.sleep(model.opt.timestep)
