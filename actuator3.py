
import mujoco
import mujoco.viewer
import numpy as np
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


actuator_name = "r_el_act"

actuator_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    actuator_name
)

if actuator_id == -1:
    raise ValueError("Actuator not found!")


mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

targets = np.zeros(model.nu)

for i in range(model.nu):
    joint_id = int(model.actuator_trnid[i, 0])
    qpos_id = int(model.jnt_qposadr[joint_id])
    targets[i] = data.qpos[qpos_id]

data.ctrl[:] = targets

joint_id = int(model.actuator_trnid[actuator_id, 0])
qpos_id = int(model.jnt_qposadr[joint_id])

initial_angle = float(data.qpos[qpos_id])


test_angle = initial_angle - 0.50

low, high = model.actuator_ctrlrange[actuator_id]
test_angle = np.clip(test_angle, low, high)

print("Testing:", actuator_name)
print("Initial angle:", initial_angle)
print("Target angle:", test_angle)

start_time = data.time

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        elapsed = data.time - start_time

        if elapsed < 2:
            data.ctrl[:] = targets

        elif elapsed < 4:
            data.ctrl[:] = targets
            data.ctrl[actuator_id] = test_angle

        elif elapsed < 6:
            data.ctrl[:] = targets

        else:
            break

        mujoco.mj_step(model, data)
        viewer.sync()


