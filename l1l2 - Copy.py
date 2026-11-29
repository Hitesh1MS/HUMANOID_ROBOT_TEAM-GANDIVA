
import time
import math
import mujoco
import mujoco.viewer
import glfw
import numpy as np

# --------------------------------------------------
# MODEL
# --------------------------------------------------

MODEL_PATH = (
    r"C:\humanoid_hackathon\Humanoid_Robot"
    r"\models\mujoco_menagerie\robotis_op3\scene.xml"
)

DT = 0.002

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
model.opt.timestep = DT
data = mujoco.MjData(model)
ik_data = mujoco.MjData(model)

# --------------------------------------------------
# L1 PARAMETERS
# --------------------------------------------------

ROBOT_MASS = np.sum(model.body_mass)
ROBOT_WEIGHT = ROBOT_MASS * 9.81

PUSH_FORCE = 0.4 * ROBOT_WEIGHT

FORWARD_PUSH_TIME = 4.0
BACKWARD_PUSH_TIME = 8.0

# Starting feedback gains. These need tuning.
PITCH_KP = 0.20
PITCH_KD = 0.015

ROLL_KP = 0.20
ROLL_KD = 0.015

# --------------------------------------------------
# L2 PARAMETERS
# --------------------------------------------------

WALK_SPEED = 0.10
WALK_DISTANCE = 3.0
WALK_TIME_LIMIT = 40.0

MAX_SIDE_DRIFT = 0.30

STEP_FREQUENCY = 1.0
STEP_LENGTH = WALK_SPEED / STEP_FREQUENCY

FOOT_LIFT = 0.025
STAND_TIME = 5.0

# Two leg link lengths from the OP3 XML
UPPER_LEG = 0.11015
LOWER_LEG = 0.11000

# --------------------------------------------------
# ACTUATORS AND BODIES
# --------------------------------------------------

ACTUATOR_NAMES = [
    "head_pan_act",
    "head_tilt_act",
    "l_sho_pitch_act",
    "l_sho_roll_act",
    "l_el_act",
    "r_sho_pitch_act",
    "r_sho_roll_act",
    "r_el_act",
    "l_hip_yaw_act",
    "l_hip_roll_act",
    "l_hip_pitch_act",
    "l_knee_act",
    "l_ank_pitch_act",
    "l_ank_roll_act",
    "r_hip_yaw_act",
    "r_hip_roll_act",
    "r_hip_pitch_act",
    "r_knee_act",
    "r_ank_pitch_act",
    "r_ank_roll_act"
]

act = {}

for name in ACTUATOR_NAMES:
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    if aid == -1:
        raise ValueError("Missing actuator: " + name)

    act[name] = aid

torso_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "body_link"
)

left_foot_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "l_ank_roll_link"
)

right_foot_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "r_ank_roll_link"
)

if min(torso_id, left_foot_id, right_foot_id) < 0:
    raise ValueError("Could not find required OP3 bodies")

# Joint names used by the leg IK
LEFT_JOINTS = [
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee",
    "l_ank_pitch"
]

RIGHT_JOINTS = [
    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee",
    "r_ank_pitch"
]

joint_info = {}

for name in LEFT_JOINTS + RIGHT_JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    joint_info[name] = {
        "id": jid,
        "qpos": model.jnt_qposadr[jid],
        "dof": model.jnt_dofadr[jid]
    }

# --------------------------------------------------
# CONTROLLER STATE
# --------------------------------------------------

mode = "stand"

start_x = 0.0
start_y = 0.0

walk_start_time = 0.0
settle_start_time = 0.0

walk_finished = False
walk_timed_out = False
lateral_limit_hit = False

push_direction = 0
push_end_time = 0.0

previous_pitch = 0.0
previous_roll = 0.0

left_base = np.zeros(3)
right_base = np.zeros(3)

left_steps = 0
right_steps = 0

# --------------------------------------------------
# BASIC FUNCTIONS
# --------------------------------------------------

def set_joint(name, angle):
    aid = act[name]

    low, high = model.actuator_ctrlrange[aid]

    data.ctrl[aid] = np.clip(angle, low, high)


def set_all_standing():
    for name in ACTUATOR_NAMES:
        set_joint(name, 0.0)


def get_torso_angles():
    R = data.xmat[torso_id].reshape(3, 3)

    pitch = math.atan2(
        -R[2, 0],
        math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    )

    roll = math.atan2(R[2, 1], R[2, 2])

    return pitch, roll


def get_balance_corrections():
    global previous_pitch, previous_roll

    pitch, roll = get_torso_angles()

    pitch_rate = (pitch - previous_pitch) / DT
    roll_rate = (roll - previous_roll) / DT

    previous_pitch = pitch
    previous_roll = roll

    pitch_correction = (
        PITCH_KP * pitch + PITCH_KD * pitch_rate
    )

    roll_correction = (
        ROLL_KP * roll + ROLL_KD * roll_rate
    )

    return pitch_correction, roll_correction


# --------------------------------------------------
# RESET
# --------------------------------------------------

def reset_robot():
    global mode, start_x, start_y
    global walk_start_time, settle_start_time
    global walk_finished, walk_timed_out
    global lateral_limit_hit
    global push_direction, push_end_time
    global previous_pitch, previous_roll
    global left_base, right_base
    global left_steps, right_steps

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    set_all_standing()

    mujoco.mj_forward(model, data)

    torso_pos = data.xpos[torso_id].copy()
    R = data.xmat[torso_id].reshape(3, 3).copy()

    left_base = R.T @ (
        data.xpos[left_foot_id] - torso_pos
    )

    right_base = R.T @ (
        data.xpos[right_foot_id] - torso_pos
    )

    start_x = torso_pos[0]
    start_y = torso_pos[1]

    mode = "stand"

    walk_start_time = 0.0
    settle_start_time = 0.0

    walk_finished = False
    walk_timed_out = False
    lateral_limit_hit = False

    push_direction = 0
    push_end_time = 0.0

    previous_pitch = 0.0
    previous_roll = 0.0

    left_steps = 0
    right_steps = 0


# --------------------------------------------------
# FOOT TRAJECTORY
# --------------------------------------------------

def foot_trajectory(phase):
    phase = phase % 1.0

    half_step = STEP_LENGTH / 2.0

    if phase < 0.5:
        # Stance: foot remains on the ground
        u = phase / 0.5

        x = half_step - STEP_LENGTH * u
        z = 0.0

    else:
        # Swing: lift and move foot forward
        u = (phase - 0.5) / 0.5

        x = -half_step + STEP_LENGTH * u
        z = FOOT_LIFT * math.sin(math.pi * u)

    return x, z


# --------------------------------------------------
# NUMERICAL LEG IK USING MUJOCO JACOBIANS
# --------------------------------------------------

def solve_one_foot(body_id, target, joint_names):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for iteration in range(12):

        mujoco.mj_forward(model, ik_data)

        current = ik_data.xpos[body_id].copy()
        error = target - current

        if np.linalg.norm(error) < 0.001:
            break

        mujoco.mj_jacBody(
            model, ik_data, jacp, jacr, body_id
        )

        dofs = [
            joint_info[name]["dof"]
            for name in joint_names
        ]

        J = jacp[:, dofs]

        damping = 0.015

        dq = J.T @ np.linalg.solve(
            J @ J.T + damping ** 2 * np.eye(3),
            error
        )

        for i, name in enumerate(joint_names):

            qadr = joint_info[name]["qpos"]
            jid = joint_info[name]["id"]

            value = ik_data.qpos[qadr] + dq[i]

            if model.jnt_limited[jid]:
                low, high = model.jnt_range[jid]
                value = np.clip(value, low, high)

            ik_data.qpos[qadr] = value

    mujoco.mj_forward(model, ik_data)


def solve_both_feet(left_target, right_target):
    ik_data.qpos[:] = data.qpos
    ik_data.qvel[:] = data.qvel

    mujoco.mj_forward(model, ik_data)

    solve_one_foot(
        left_foot_id, left_target, LEFT_JOINTS
    )

    solve_one_foot(
        right_foot_id, right_target, RIGHT_JOINTS
    )

    # Send calculated joint positions to the servos
    for name in LEFT_JOINTS + RIGHT_JOINTS:

        qadr = joint_info[name]["qpos"]

        if name == "l_ank_roll":
            continue

        actuator_name = name + "_act"

        set_joint(
            actuator_name,
            ik_data.qpos[qadr]
        )


# --------------------------------------------------
# BALANCE CORRECTIONS
# --------------------------------------------------

def apply_balance_corrections():
    pitch, roll = get_balance_corrections()

    # Left and right OP3 pitch axes are mirrored.
    set_joint(
        "l_hip_pitch_act",
        data.ctrl[act["l_hip_pitch_act"]] - pitch
    )

    set_joint(
        "r_hip_pitch_act",
        data.ctrl[act["r_hip_pitch_act"]] + pitch
    )

    set_joint(
        "l_ank_pitch_act",
        data.ctrl[act["l_ank_pitch_act"]] + pitch
    )

    set_joint(
        "r_ank_pitch_act",
        data.ctrl[act["r_ank_pitch_act"]] - pitch
    )

    # Roll correction
    set_joint(
        "l_hip_roll_act",
        data.ctrl[act["l_hip_roll_act"]] + roll
    )

    set_joint(
        "r_hip_roll_act",
        data.ctrl[act["r_hip_roll_act"]] + roll
    )

    set_joint(
        "l_ank_roll_act",
        -roll
    )

    set_joint(
        "r_ank_roll_act",
        -roll
    )


# --------------------------------------------------
# STANDING CONTROLLER
# --------------------------------------------------

def stand_controller():
    left_target = (
        data.xpos[torso_id]
        + data.xmat[torso_id].reshape(3, 3) @ left_base
    )

    right_target = (
        data.xpos[torso_id]
        + data.xmat[torso_id].reshape(3, 3) @ right_base
    )

    solve_both_feet(left_target, right_target)
    apply_balance_corrections()


# --------------------------------------------------
# WALKING CONTROLLER
# --------------------------------------------------

def walk_controller():
    global mode, settle_start_time
    global walk_finished, walk_timed_out
    global lateral_limit_hit
    global left_steps, right_steps

    elapsed = data.time - walk_start_time

    torso_pos = data.xpos[torso_id].copy()

    distance = torso_pos[0] - start_x
    side_drift = abs(torso_pos[1] - start_y)

    if distance >= WALK_DISTANCE:
        walk_finished = True

    if elapsed >= WALK_TIME_LIMIT and not walk_finished:
        walk_timed_out = True
        walk_finished = True

    if side_drift > MAX_SIDE_DRIFT:
        lateral_limit_hit = True
        walk_finished = True

    if walk_finished:
        mode = "settle"
        settle_start_time = data.time

        if walk_timed_out:
            print("L2 TIME LIMIT reached before 3 metres")

        elif lateral_limit_hit:
            print("L2 SIDE DRIFT limit exceeded")

        else:
            print("L2 distance target reached")

        return

    # Smoothly increase walking amplitude at startup
    ramp = min(elapsed / 1.0, 1.0)

    phase = elapsed * STEP_FREQUENCY

    left_phase = phase % 1.0
    right_phase = (phase + 0.5) % 1.0

    # Count completed steps for each foot
    left_steps = int(phase)
    right_steps = int(phase + 0.5)

    left_x, left_z = foot_trajectory(left_phase)
    right_x, right_z = foot_trajectory(right_phase)

    R = data.xmat[torso_id].reshape(3, 3)
    torso_position = data.xpos[torso_id].copy()

    left_offset = np.array([
        left_x * ramp,
        0.0,
        left_z * ramp
    ])

    right_offset = np.array([
        right_x * ramp,
        0.0,
        right_z * ramp
    ])

    left_target = torso_position + R @ (
        left_base + left_offset
    )

    right_target = torso_position + R @ (
        right_base + right_offset
    )

    solve_both_feet(left_target, right_target)

    apply_balance_corrections()

    # Opposite arm swing
    set_joint(
        "l_sho_pitch_act",
        -0.15 * math.sin(2 * math.pi * phase)
    )

    set_joint(
        "r_sho_pitch_act",
        0.15 * math.sin(2 * math.pi * phase)
    )


# --------------------------------------------------
# FINAL STANDING
# --------------------------------------------------

def settle_controller():
    global mode

    stand_controller()

    if data.time - settle_start_time >= STAND_TIME:

        mode = "stand"

        distance = data.xpos[torso_id][0] - start_x
        drift = abs(data.xpos[torso_id][1] - start_y)

        print("\nL2 TEST RESULTS")
        print("---------------------------")
        print("Distance:", round(distance, 3), "m")
        print("Side drift:", round(drift, 3), "m")
        print("Time:", round(data.time - walk_start_time, 2), "s")
        print("Left steps:", left_steps)
        print("Right steps:", right_steps)
        print("Final standing: 5 seconds completed")
        print("---------------------------")

        if (
            distance >= WALK_DISTANCE
            and drift <= MAX_SIDE_DRIFT
            and data.time - walk_start_time <= WALK_TIME_LIMIT + STAND_TIME
            and left_steps >= 5
            and right_steps >= 5
        ):
            print("L2 DISTANCE, TIME AND STEP COUNTS: PASSED")
        else:
            print("L2 REQUIREMENTS NOT ALL MET")


# --------------------------------------------------
# KEYBOARD
# --------------------------------------------------

def key_callback(keycode):

    global mode, start_x, start_y
    global walk_start_time, walk_finished
    global push_direction, push_end_time
    global left_steps, right_steps
    global lateral_limit_hit, walk_timed_out

    if keycode == glfw.KEY_1:

        mode = "stand"
        push_direction = 0

        print("L1: Standing balance mode")

    elif keycode == glfw.KEY_2:

        start_x = data.xpos[torso_id][0]
        start_y = data.xpos[torso_id][1]

        walk_start_time = data.time

        mode = "walk"

        walk_finished = False
        walk_timed_out = False
        lateral_limit_hit = False

        left_steps = 0
        right_steps = 0

        print("L2: Walking test started")
        print("Target speed:", WALK_SPEED, "m/s")
        print("Target distance:", WALK_DISTANCE, "m")

    elif keycode == glfw.KEY_F:

        push_direction = 1
        push_end_time = data.time + FORWARD_PUSH_TIME

        print(
            "Forward push:",
            round(PUSH_FORCE, 2),
            "N for 4 seconds"
        )

    elif keycode == glfw.KEY_B:

        push_direction = -1
        push_end_time = data.time + BACKWARD_PUSH_TIME

        print(
            "Backward push:",
            round(PUSH_FORCE, 2),
            "N for 8 seconds"
        )

    elif keycode == glfw.KEY_R:

        reset_robot()
        print("Robot reset")

    elif keycode == glfw.KEY_ESCAPE:
        print("Close the viewer window to exit")


# --------------------------------------------------
# SIMULATION
# --------------------------------------------------

reset_robot()

print("\nROBOTIS OP3 L1 / L2 CONTROLLER")
print("--------------------------------")
print("1 = L1 standing balance")
print("2 = L2 walking test")
print("F = Forward push")
print("B = Backward push")
print("R = Reset")
print("ESC = Close viewer")
print("--------------------------------")

print("Robot mass:", round(ROBOT_MASS, 3), "kg")
print("Robot weight:", round(ROBOT_WEIGHT, 3), "N")
print("Push force:", round(PUSH_FORCE, 3), "N")

with mujoco.viewer.launch_passive(
    model,
    data,
    key_callback=key_callback
) as viewer:

    while viewer.is_running():

        step_start = time.time()

        if mode == "stand":
            stand_controller()

        elif mode == "walk":
            walk_controller()

        elif mode == "settle":
            settle_controller()

        # Clear the previous external force
        data.xfrc_applied[torso_id, :] = 0

        # L1 and L2 disturbance input
        if data.time < push_end_time:

            if push_direction == 1:
                data.xfrc_applied[torso_id, 0] = PUSH_FORCE

            elif push_direction == -1:
                data.xfrc_applied[torso_id, 0] = -PUSH_FORCE

        else:
            push_direction = 0

        mujoco.mj_step(model, data)

        viewer.sync()

        remaining = DT - (time.time() - step_start)

        if remaining > 0:
            time.sleep(remaining)
