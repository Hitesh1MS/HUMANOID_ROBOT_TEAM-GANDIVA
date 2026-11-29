
import mujoco
from pathlib import Path
import numpy as np
import time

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

print("Monitoring OP3 torso orientation...")

for step in range(1000):

    # Apply forward torque briefly
    

    mujoco.mj_step(model, data)

    rotation = data.xmat[body_id].reshape(3, 3)
    pitch = np.arctan2(
        -rotation[2, 0],
        np.sqrt(rotation[0, 0]**2 + rotation[1, 0]**2)
    )

    roll = np.arctan2(
        rotation[2, 1],
        rotation[2, 2]
    )
    angular_velocity = data.cvel[body_id][0:3]

    pitch_velocity = angular_velocity[1]
    roll_velocity = angular_velocity[0]
    if step % 100 == 0:
        print(
            f"Time: {data.time:.3f}s | "
            f"Pitch: {np.degrees(pitch):.2f}° | "
            f"Roll: {np.degrees(roll):.2f}°"
            f"Pitch velocity: {pitch_velocity:.3f} | "
            f"Roll velocity: {roll_velocity:.3f}"
        )

    time.sleep(model.opt.timestep)
