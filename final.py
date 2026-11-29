
import mujoco
import glfw
import time
import numpy as np

# Load robot
model = mujoco.MjModel.from_xml_path(
    "models/mujoco_menagerie/robotis_op3/scene.xml"
)
data = mujoco.MjData(model)

dt = model.opt.timestep

# Find torso
torso_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "body_link"
)

# Find actuators
names = [
    "l_hip_pitch_act",
    "l_hip_roll_act",
    "l_knee_act",
    "l_ank_pitch_act",
    "l_ank_roll_act",
    "r_hip_pitch_act",
    "r_hip_roll_act",
    "r_knee_act",
    "r_ank_pitch_act",
    "r_ank_roll_act"
]

actuators = {}

for name in names:
    actuator_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    if actuator_id == -1:
        raise ValueError("Actuator not found: " + name)

    actuators[name] = actuator_id


# Push settings
PUSH_FORCE = 2

push_direction = 0
push_end_time = 0


# Leg lift settings
lift_active = False
lift_start_time = 0
lift_end_time = 0


# Balance settings
PITCH_KP = 0.35
PITCH_KD = 0.08

ROLL_KP = 0.35
ROLL_KD = 0.08

PITCH_SIGN = 1
ROLL_SIGN = -1

MAX_CORRECTION = 0.25


def apply_balance():

    # Read torso orientation
    rotation = data.xmat[torso_id].reshape(3, 3)

    pitch = np.arctan2(
        -rotation[2, 0],
        np.sqrt(
            rotation[0, 0]**2 + rotation[1, 0]**2
        )
    )

    roll = np.arctan2(
        rotation[2, 1],
        rotation[2, 2]
    )

    # Read torso angular velocity
    velocity = np.zeros(6)

    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_BODY,
        torso_id,
        velocity,
        0
    )

    roll_rate = velocity[0]
    pitch_rate = velocity[1]

    # Calculate balance corrections
    pitch_correction = PITCH_SIGN * (
        PITCH_KP * pitch + PITCH_KD * pitch_rate
    )

    roll_correction = ROLL_SIGN * (
        ROLL_KP * roll + ROLL_KD * roll_rate
    )

    pitch_correction = np.clip(
        pitch_correction,
        -MAX_CORRECTION,
        MAX_CORRECTION
    )

    roll_correction = np.clip(
        roll_correction,
        -MAX_CORRECTION,
        MAX_CORRECTION
    )

    # Apply corrections to hip and ankle targets
    data.ctrl[actuators["l_ank_pitch_act"]] += pitch_correction
    data.ctrl[actuators["r_ank_pitch_act"]] += pitch_correction

    data.ctrl[actuators["l_hip_pitch_act"]] += (
        pitch_correction * 0.3
    )
    data.ctrl[actuators["r_hip_pitch_act"]] += (
        pitch_correction * 0.3
    )

    data.ctrl[actuators["l_ank_roll_act"]] += roll_correction
    data.ctrl[actuators["r_ank_roll_act"]] += roll_correction

    data.ctrl[actuators["l_hip_roll_act"]] += (
        roll_correction * 0.3
    )
    data.ctrl[actuators["r_hip_roll_act"]] += (
        roll_correction * 0.3
    )
    print(
    "Pitch:", round(np.degrees(pitch), 2),
    "Pitch rate:", round(pitch_rate, 2),
    "Correction:", round(pitch_correction, 3)
)


def stop_lift():
    global lift_active
    lift_active = False


# Keyboard controls
def key_callback(window, key, scancode, action, mods):

    global push_direction
    global push_end_time
    global lift_active
    global lift_start_time
    global lift_end_time

    if action != glfw.PRESS:
        return

    if key == glfw.KEY_F:

        push_direction = 1
        push_end_time = data.time + 4

        print("Forward push started")

    elif key == glfw.KEY_B:

        push_direction = -1
        push_end_time = data.time + 8

        print("Backward push started")

    elif key == glfw.KEY_L:

        push_direction = 0
        lift_active = True

        lift_start_time = data.time
        lift_end_time = data.time + 5

        print("Alternating leg lift started")

    elif key == glfw.KEY_SPACE:

        push_direction = 0
        stop_lift()

        print("Test stopped")

    elif key == glfw.KEY_ESCAPE:

        glfw.set_window_should_close(window, True)


# Start GLFW
if not glfw.init():
    raise RuntimeError("GLFW initialization failed")

window = glfw.create_window(
    1200,
    900,
    "OP3 Balance and Push Test",
    None,
    None
)

if not window:
    glfw.terminate()
    raise RuntimeError("Could not create window")

glfw.make_context_current(window)
glfw.set_key_callback(window, key_callback)
glfw.swap_interval(1)


# Camera
camera = mujoco.MjvCamera()
option = mujoco.MjvOption()

mujoco.mjv_defaultCamera(camera)
mujoco.mjv_defaultOption(option)

camera.lookat[:] = [0, 0, 0.3]
camera.distance = 2.5
camera.azimuth = 90
camera.elevation = -15

scene = mujoco.MjvScene(model, maxgeom=10000)

context = mujoco.MjrContext(
    model,
    mujoco.mjtFontScale.mjFONTSCALE_150
)


print("OP3 simulation ready")
print("F     - Forward push")
print("B     - Backward push")
print("L     - Alternating leg lift")
print("SPACE - Stop test")
print("ESC   - Exit")


# Main simulation loop
last_time = time.time()
accumulator = 0

try:

    while not glfw.window_should_close(window):

        current_time = time.time()
        elapsed = current_time - last_time
        last_time = current_time

        accumulator += min(elapsed, 0.05)

        glfw.poll_events()

        while accumulator >= dt:

            # Start with neutral joint targets
            data.ctrl[:] = 0

            # Clear previous external force
            data.xfrc_applied[torso_id, :] = 0

            # Forward and backward push
            if push_direction != 0:

                if data.time < push_end_time:

                    data.xfrc_applied[torso_id, 0] = (
                        push_direction * PUSH_FORCE
                    )

                else:

                    push_direction = 0
                    print("Push completed")

            # Alternating leg lift
            if lift_active:

                if data.time >= lift_end_time:

                    stop_lift()
                    print("Leg lift completed")

                else:

                    lift_time = data.time - lift_start_time

                    # First 2.5 seconds: left leg
                    if lift_time < 2.5:

                        data.ctrl[
                            actuators["l_hip_pitch_act"]
                        ] = 0.25

                        data.ctrl[
                            actuators["l_knee_act"]
                        ] = 0.5

                        data.ctrl[
                            actuators["l_ank_pitch_act"]
                        ] = -0.25

                    # Next 2.5 seconds: right leg
                    else:

                        data.ctrl[
                            actuators["r_hip_pitch_act"]
                        ] = 0.25

                        data.ctrl[
                            actuators["r_knee_act"]
                        ] = 0.5

                        data.ctrl[
                            actuators["r_ank_pitch_act"]
                        ] = -0.25

            # Apply balance corrections
            #apply_balance()

            # Keep targets within actuator limits
            for i in range(model.nu):

                data.ctrl[i] = np.clip(
                    data.ctrl[i],
                    model.actuator_ctrlrange[i, 0],
                    model.actuator_ctrlrange[i, 1]
                )

            # Advance simulation
            mujoco.mj_step(model, data)

            accumulator -= dt

        # Render
        width, height = glfw.get_framebuffer_size(window)

        viewport = mujoco.MjrRect(
            0, 0, width, height
        )

        mujoco.mjv_updateScene(
            model,
            data,
            option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            scene
        )

        mujoco.mjr_render(
            viewport,
            scene,
            context
        )

        glfw.swap_buffers(window)

finally:

    glfw.terminate()
