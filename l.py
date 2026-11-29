
import time
import math
import mujoco
import mujoco.viewer
import glfw
import numpy as np

MODEL_PATH = "models/mujoco_menagerie/robotis_op3/scene.xml"

# Simulation settings
DT = 0.002
WALK_DISTANCE = 3.0
WALK_FREQUENCY = 1.0

# Walking motion (radians)
HIP_SWING = 0.18
KNEE_BEND = 0.35
ANKLE_COMPENSATION = 0.15

# Balance gains: starting values for testing, not validated gains
PITCH_KP = 0.25
PITCH_KD = 0.035
ROLL_KP = 0.20
ROLL_KD = 0.030

# Change these to -1.0 if the correction moves the robot
# further away from its upright position.
PITCH_DIRECTION = 1.0
ROLL_DIRECTION = 1.0

mode = "stand"
start_x = 0.0
walk_start_time = 0.0
walk_finished = False

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
model.opt.timestep = DT
data = mujoco.MjData(model)

ACTUATOR_NAMES = [
    "head_pan_act", "head_tilt_act",
    "l_sho_pitch_act", "l_sho_roll_act", "l_el_act",
    "r_sho_pitch_act", "r_sho_roll_act", "r_el_act",
    "l_hip_yaw_act", "l_hip_roll_act", "l_hip_pitch_act",
    "l_knee_act", "l_ank_pitch_act", "l_ank_roll_act",
    "r_hip_yaw_act", "r_hip_roll_act", "r_hip_pitch_act",
    "r_knee_act", "r_ank_pitch_act", "r_ank_roll_act"
]

act = {}
for name in ACTUATOR_NAMES:
    actuator_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )
    if actuator_id == -1:
        raise ValueError("Actuator not found: " + name)
    act[name] = actuator_id

torso_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "body_link"
)

if torso_id == -1:
    raise ValueError("Could not find body_link in the OP3 model")


def set_joint(name, angle):
    actuator_id = act[name]
    low, high = model.actuator_ctrlrange[actuator_id]
    data.ctrl[actuator_id] = np.clip(angle, low, high)


def standing_pose():
    for name in ACTUATOR_NAMES:
        set_joint(name, 0.0)


def reset_robot():
    global mode, start_x, walk_start_time, walk_finished

    mujoco.mj_resetData(model, data)
    standing_pose()
    mujoco.mj_forward(model, data)

    mode = "stand"
    start_x = data.xpos[torso_id][0]
    walk_start_time = 0.0
    walk_finished = False


def get_torso_angles():
    rotation = data.xmat[torso_id].reshape(3, 3)

    pitch = math.atan2(
        -rotation[2, 0],
        math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    )

    roll = math.atan2(rotation[2, 1], rotation[2, 2])

    angular_velocity = data.cvel[torso_id][:3]

    pitch_rate = angular_velocity[1]
    roll_rate = angular_velocity[0]

    return pitch, roll, pitch_rate, roll_rate


def balance_correction():
    pitch, roll, pitch_rate, roll_rate = get_torso_angles()

    pitch_correction = PITCH_DIRECTION * (
        PITCH_KP * pitch + PITCH_KD * pitch_rate
    )

    roll_correction = ROLL_DIRECTION * (
        ROLL_KP * roll + ROLL_KD * roll_rate
    )

    return pitch_correction, roll_correction


def apply_balance():
    pitch_correction, roll_correction = balance_correction()

    # Apply small corrections through the leg joints.
    set_joint("l_hip_pitch_act", pitch_correction)
    set_joint("r_hip_pitch_act", pitch_correction)

    set_joint("l_ank_pitch_act", -pitch_correction)
    set_joint("r_ank_pitch_act", -pitch_correction)

    set_joint("l_hip_roll_act", roll_correction)
    set_joint("r_hip_roll_act", roll_correction)

    set_joint("l_ank_roll_act", -roll_correction)
    set_joint("r_ank_roll_act", -roll_correction)


def stand_controller():
    standing_pose()
    apply_balance()


def walk_controller():
    global mode, walk_finished

    current_x = data.xpos[torso_id][0]
    distance = current_x - start_x

    if distance >= WALK_DISTANCE:
        walk_finished = True

    if walk_finished:
        standing_pose()
        apply_balance()
        return

    elapsed = data.time - walk_start_time
    phase = 2.0 * math.pi * WALK_FREQUENCY * elapsed

    # Left and right legs move in opposite phases.
    left_swing = math.sin(phase)
    right_swing = math.sin(phase + math.pi)

    left_knee = max(0.0, math.sin(phase)) * KNEE_BEND
    right_knee = max(0.0, math.sin(phase + math.pi)) * KNEE_BEND

    pitch_correction, roll_correction = balance_correction()

    # Hip motion creates the alternating leg movement.
    set_joint(
        "l_hip_pitch_act",
        HIP_SWING * left_swing + pitch_correction
    )
    set_joint(
        "r_hip_pitch_act",
        HIP_SWING * right_swing + pitch_correction
    )

    set_joint("l_knee_act", left_knee)
    set_joint("r_knee_act", right_knee)

    set_joint(
        "l_ank_pitch_act",
        -ANKLE_COMPENSATION * left_swing - pitch_correction
    )
    set_joint(
        "r_ank_pitch_act",
        -ANKLE_COMPENSATION * right_swing - pitch_correction
    )

    set_joint("l_hip_roll_act", roll_correction)
    set_joint("r_hip_roll_act", roll_correction)
    set_joint("l_ank_roll_act", -roll_correction)
    set_joint("r_ank_roll_act", -roll_correction)

    # Small opposite arm swing for counterbalance.
    set_joint("l_sho_pitch_act", -0.25 * left_swing)
    set_joint("r_sho_pitch_act", -0.25 * right_swing)


def key_callback(keycode):
    global mode, start_x, walk_start_time, walk_finished

    if keycode == glfw.KEY_1:
        mode = "stand"
        walk_finished = False
        print("L1: Standing and balance mode")

    elif keycode == glfw.KEY_2:
        mode = "walk"
        start_x = data.xpos[torso_id][0]
        walk_start_time = data.time
        walk_finished = False
        print("L2: Walking toward 3 metre target")

    elif keycode == glfw.KEY_R:
        reset_robot()
        print("Robot reset")

    elif keycode == glfw.KEY_ESCAPE:
        print("Close the viewer window to exit")


reset_robot()

print("Robotis OP3 L1 and L2 controller")
print("1 = L1 standing balance")
print("2 = L2 walk 3 metres and stop")
print("R = Reset")
print("ESC = Close viewer")

with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback
) as viewer:

    while viewer.is_running():
        step_start = time.time()

        if mode == "stand":
            stand_controller()

        elif mode == "walk":
            walk_controller()

        mujoco.mj_step(model, data)
        viewer.sync()

        remaining = DT - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
