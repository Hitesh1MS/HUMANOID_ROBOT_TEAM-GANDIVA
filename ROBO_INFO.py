
import mujoco
from pathlib import Path

# OP3 model location
MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mujoco_menagerie"
    / "robotis_op3"
    / "scene.xml"
)

# Load model
model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

print("\n========== ROBOT INFORMATION ==========")

print("Total bodies:", model.nbody)
print("Total joints:", model.njnt)
print("Total actuators:", model.nu)
print("Total sensors:", model.nsensor)

# Joint type definitions
joint_types = {
    0: "Free",
    1: "Ball",
    2: "Slide",
    3: "Hinge"
}

print("\n========== JOINT DETAILS ==========")

for i in range(model.njnt):

    joint = model.joint(i)

    joint_type = int(model.jnt_type[i])

    print(
        f"Joint {i}: {joint.name} | "
        f"Type: {joint_types.get(joint_type, 'Unknown')} | "
        f"Qpos address: {model.jnt_qposadr[i]} | "
        f"DOF address: {model.jnt_dofadr[i]}"
    )

print("\n========== ACTUATOR DETAILS ==========")

for i in range(model.nu):

    actuator = model.actuator(i)

    joint_id = int(model.actuator_trnid[i, 0])

    if joint_id >= 0:
        joint_name = model.joint(joint_id).name
    else:
        joint_name = "Non-joint transmission"

    print(
        f"Actuator {i}: {actuator.name} | "
        f"Controls: {joint_name}"
    )

print("\n========== SENSOR DETAILS ==========")

if model.nsensor == 0:
    print("No sensors explicitly defined in this model.")

for i in range(model.nsensor):

    sensor = model.sensor(i)

    print(
        f"Sensor {i}: {sensor.name} | "
        f"Dimension: {model.sensor_dim[i]}"
    )

print("\n========== INSPECTION COMPLETE ==========")
