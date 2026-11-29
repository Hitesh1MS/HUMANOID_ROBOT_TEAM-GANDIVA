
import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path

# Load Robotis OP3
MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mujoco_menagerie"
    / "robotis_op3"
    / "scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# Find left knee actuator
knee_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "l_knee_act"
)

if knee_id == -1:
    raise ValueError("Left knee actuator not found!")

# Initialize the simulation
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

# Hold every actuator at its initial joint position
initial_targets = np.zeros(model.nu)

for i in range(model.nu):
    joint_id = int(model.actuator_trnid[i, 0])
    qpos_id = int(model.jnt_qposadr[joint_id])
    initial_targets[i] = data.qpos[qpos_id]

data.ctrl[:] = initial_targets

# Find initial left knee angle
knee_joint_id = int(model.actuator_trnid[knee_id, 0])
knee_qpos_id = int(model.jnt_qposadr[knee_joint_id])

initial_knee = float(data.qpos[knee_qpos_id])

# Small test movement: approximately 8.6 degrees
bend_angle = initial_knee + 0.20


# Respect actuator control limits
low, high = model.actuator_ctrlrange[knee_id]
bend_angle = np.clip(bend_angle, low, high)

print("Left knee actuator found!")
print("Initial angle:", initial_knee)
print("Test angle:", bend_angle)

start_time = data.time

# Open interactive simulation
with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        elapsed = data.time - start_time

        # First 2 seconds: hold initial position
        if elapsed < 2:
            data.ctrl[:] = initial_targets

        # Next 2 seconds: bend left knee
        elif elapsed < 4:
            data.ctrl[:] = initial_targets
            data.ctrl[knee_id] = bend_angle

        # Next 2 seconds: return to initial position
        elif elapsed < 6:
            data.ctrl[:] = initial_targets

        else:
            break

        # Advance physics
        mujoco.mj_step(model, data)

        # Update graphical viewer
        viewer.sync()

print("Actuator test completed!")


