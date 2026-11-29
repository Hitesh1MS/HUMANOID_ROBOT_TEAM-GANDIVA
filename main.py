import os
import sys
import time
import random
import numpy as np
import mujoco
import mujoco.viewer

# settings
CROUCH = 0.02
STEP_TIME = 0.6
SWING = 0.36
LIFT = 0.025
SWAY = 0.028
ANKLE_P = 0.5
ANKLE_D = 0.05
COM_P = 2.0
PUSH_LIMIT = 0.15
COM_FRONT = 0.01
STEP_LIMIT = 0.05

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "models", "mujoco_menagerie", "robotis_op3")
slope = np.radians(5)
names = {1: "L1", 2: "L2", 3: "L3a", 4: "L3b", 5: "L3c", 6: "L4a", 7: "L4b", 8: "L4c"}
max_time = {1: 36, 2: 50, 3: 90, 4: 60, 5: 20, 6: 60, 7: 60, 8: 14}


# ---------- world ----------
def box(pos, size, color, extra=""):
    return f'<geom type="box" pos="{pos}" size="{size}" rgba="{color}" {extra}/>'

def make_world():
    random.seed(1)
    g = '<geom name="my_floor" type="plane" size="0 0 0.05" rgba="0.4 0.5 0.6 1"/>'
    # rough ground
    for i in range(34):
        for j in range(5):
            h = random.uniform(0.002, 0.015)
            g += box(f"{0.45+0.1*i} {1.6+0.2*j} {h/2}", f"0.05 0.1 {h/2}", "0.7 0.6 0.3 1")
    # slope
    cx = 0.3 + 1.5*np.cos(slope) + 0.01*np.sin(slope)
    cz = 1.5*np.sin(slope) - 0.01*np.cos(slope)
    g += box(f"{cx} -2 {cz}", "1.5 0.6 0.01", "0.3 0.5 0.8 1",
             f'quat="{np.cos(slope/2)} 0 {-np.sin(slope/2)} 0"')
    # goal marks
    mark = 'contype="0" conaffinity="0"'
    g += box("3 0 0.001", "0.01 0.5 0.001", "0 1 0 1", mark)
    g += box("3 2 0.018", "0.01 0.5 0.001", "0 1 0 1", mark)
    g += box(f"2.3 -2 {2*np.tan(slope)+0.003}", "0.01 0.5 0.001", "0 1 0 1", mark)
    g += box("2 1 0.001", "0.08 0.08 0.001", "1 0 0 1", mark)
    text = ('<mujoco><include file="op3.xml"/><worldbody>'
            '<light pos="0 0 3" dir="0 0 -1" directional="true"/>' + g +
            '</worldbody></mujoco>')
    path = os.path.join(folder, "my_scene.xml")
    with open(path, "w") as f:
        f.write(text)
    return mujoco.MjModel.from_xml_path(path)


m = make_world()
d = mujoco.MjData(m)
s = mujoco.MjData(m)        # copy of robot for leg calculation

free = [j for j in range(m.njnt) if m.jnt_type[j] == 0][0]    # 0 = free joint
torso = m.jnt_bodyid[free]
qb = m.jnt_qposadr[free]
vb = m.jnt_dofadr[free]

parts = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ank_pitch", "ank_roll"]
ids, qid, vid, motor, foot = {}, {}, {}, {}, {}
for leg in "lr":
    ids[leg] = [m.joint(leg + "_" + p).id for p in parts]
    qid[leg] = [m.jnt_qposadr[j] for j in ids[leg]]
    vid[leg] = [m.jnt_dofadr[j] for j in ids[leg]]
    motor[leg] = [np.where(m.actuator_trnid[:, 0] == j)[0][0] for j in ids[leg]]
    foot[leg] = m.jnt_bodyid[ids[leg][5]]


# ---------- maths ----------
def rx(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

def ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

def rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

def update_copy():
    mujoco.mj_kinematics(m, s)
    mujoco.mj_comPos(m, s)

def foot_position(leg):
    return s.xpos[foot[leg]] - s.xpos[torso]


s.qpos[:] = m.qpos0
s.qpos[qb:qb+7] = [0, 0, 1, 1, 0, 0, 0]
update_copy()
home, flat, stand = {}, {}, {}
for leg in "lr":
    home[leg] = foot_position(leg) + np.array([0, 0, CROUCH])
    flat[leg] = s.xmat[foot[leg]].reshape(3, 3).copy()


# inverse kinematics: foot position -> 6 joint angles
def solve_leg(leg, target, rotation, angles, tries):
    angles = angles.copy()
    wanted = rotation @ flat[leg]
    for i in range(tries):
        s.qpos[qid[leg]] = angles
        update_copy()
        now = s.xmat[foot[leg]].reshape(3, 3)
        turn_error = 0.5 * sum(np.cross(now[:, k], wanted[:, k]) for k in range(3))
        error = np.concatenate([target - foot_position(leg), turn_error])
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, s, jp, jr, foot[leg])
        J = np.vstack([jp[:, vid[leg]], jr[:, vid[leg]]])
        angles += J.T @ np.linalg.solve(J @ J.T + 0.0001*np.eye(6), error)
        for k, j in enumerate(ids[leg]):
            if m.jnt_limited[j]:
                angles[k] = np.clip(angles[k], m.jnt_range[j][0], m.jnt_range[j][1])
    return angles


# standing pose (knees forward, feet under centre of mass)
for attempt in range(2):
    for leg in "lr":
        best = -100
        for guess in [0.6, -0.6]:
            a = np.zeros(6)
            a[3] = guess
            a = solve_leg(leg, home[leg], np.eye(3), a, 100)
            s.qpos[qid[leg]] = a
            update_copy()
            knee_x = s.xpos[m.jnt_bodyid[ids[leg][3]]][0]
            hip_x = s.xpos[m.jnt_bodyid[ids[leg][0]]][0]
            forward = knee_x - 0.5*(hip_x + s.xpos[foot[leg]][0])
            if forward > best:
                best = forward
                stand[leg] = a
        s.qpos[qid[leg]] = stand[leg]
    update_copy()
    if attempt == 0:
        for leg in "lr":
                        home[leg][0] = s.subtree_com[torso][0] - s.xpos[torso][0] - COM_FRONT

# ---------- robot ----------
st = {}              # all changing values
balance = [True]

def get_angles():
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, d.qpos[qb+3:qb+7])
    roll = np.arctan2(mat[7], mat[8])
    pitch = np.arcsin(np.clip(-mat[6], -1, 1))
    yaw = np.arctan2(mat[3], mat[0])
    return roll, pitch, yaw

def reset(lane):
    mujoco.mj_resetData(m, d)
    d.qpos[qb:qb+7] = [0, lane, 0.4, 1, 0, 0, 0]
    for leg in "lr":
        d.qpos[qid[leg]] = stand[leg]
        d.ctrl[motor[leg]] = stand[leg]
    # bring robot down to the ground
    for i in range(400):
        mujoco.mj_forward(m, d)
        if any(m.geom_bodyid[c.geom1] == 0 or m.geom_bodyid[c.geom2] == 0
               for c in d.contact[:d.ncon]):
            break
        d.qpos[qb+2] -= 0.001
    st.clear()
    st.update(t=0, phase=0, amount=0, still=0, recover=0, vfast=np.zeros(2),
              vslow=np.zeros(2), shift=0, up=0, side=None, pitch_sum=0,
              yaw=get_angles()[2], vx=0, turn=0, lift=None, pushes=[],
              fallen=False, test=0,
              angles={"l": stand["l"].copy(), "r": stand["r"].copy()})

def ground_height():
    x, y = d.xpos[torso][0], d.xpos[torso][1]
    if y < -1.4:
        return max(0, x - 0.3) * np.tan(slope)
    return 0

def push(key, speed):
    extra = {"F": 0, "G": np.pi/2, "B": np.pi, "H": -np.pi/2}[key]
    a = get_angles()[2] + extra
    mass = sum(m.body_mass)
    force = mass * speed / 0.1 * np.array([np.cos(a), np.sin(a), 0])
    st["pushes"].append((d.time + 0.1, force))
    h = d.subtree_com[torso][2] - ground_height()
    distance = speed * np.sqrt(max(h, 0) / 9.81)
    print(f"push {key}: force {mass*speed/0.1:.1f} N, capture distance {distance*100:.1f} cm")

def control():
    dt = m.opt.timestep
    st["t"] += dt
    roll, pitch, yaw = get_angles()
    gyro = d.qvel[vb+3:vb+6]
    front = np.array([np.cos(yaw), np.sin(yaw), 0])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0])
    vel = d.qvel[vb:vb+3]
    v = np.array([front @ vel, side @ vel])
    st["vfast"] += 0.1 * (v - st["vfast"])
    st["vslow"] += dt/0.3 * (v - st["vslow"])

    # stand, walk or recover
    moving = st["vx"] != 0 or st["turn"] != 0
    if st["amount"] == 0:
        st["still"] += dt
    else:
        st["still"] = 0
    if (balance[0] and not moving and st["lift"] is None and st["side"] is None
            and st["t"] > 1 and st["still"] > 0.5
            and np.linalg.norm(st["vfast"]) > PUSH_LIMIT):
        st["recover"] = st["t"] + 1.2
    recovering = st["t"] < st["recover"]
    walking = (moving or recovering) and st["side"] is None
    if walking:
        st["amount"] = min(1, st["amount"] + 2*dt)
    else:
        st["amount"] = max(0, st["amount"] - 2*dt)
    amount = st["amount"]
    if amount > 0:
        st["phase"] = (st["phase"] + dt/STEP_TIME) % 1
    else:
        st["phase"] = 0

    # keep heading
    turn = 0
    if walking:
        st["yaw"] += st["turn"] * dt
        diff = np.arctan2(np.sin(st["yaw"] - yaw), np.cos(st["yaw"] - yaw))
        diff = np.clip(diff, -0.2, 0.2)
        st["yaw"] = yaw + diff
        turn = np.clip(st["turn"] + 1.5*diff, -0.8, 0.8)
    else:
        st["yaw"] = yaw

    # one leg standing: shift body first, then lift
    com = d.subtree_com[torso]
    if st["lift"] and amount == 0 and st["side"] is None:
        st["side"] = st["lift"]
    if st["side"]:
        other = "r" if st["side"] == "l" else "l"
        wanted = st["lift"] == st["side"]
        error = side @ (d.xpos[foot[other]] - com)
        if wanted or st["up"] > 0:
            move = np.clip(2*error, -0.04, 0.04) * dt
            st["shift"] = np.clip(st["shift"] + move, -0.06, 0.06)
            if wanted and abs(error) < 0.012:
                st["up"] = min(0.045, st["up"] + 0.03*dt)
            elif not wanted:
                st["up"] = max(0, st["up"] - 0.04*dt)
        else:
            st["shift"] -= np.clip(st["shift"], -0.03*dt, 0.03*dt)
            if abs(st["shift"]) < 0.001:
                st["shift"] = 0
                st["side"] = None

    # ankle balance
    st["pitch_sum"] = np.clip(st["pitch_sum"] + 0.8*pitch*dt, -0.12, 0.12)
    ankle_pitch = ANKLE_P*pitch + ANKLE_D*gyro[1] + st["pitch_sum"]
    ankle_roll = ANKLE_P*roll + ANKLE_D*gyro[0]
    if amount == 0 and st["side"] is None:
        middle = 0.5 * (d.xpos[foot["l"]] + d.xpos[foot["r"]])
        ankle_pitch += COM_P * (front @ (com - middle) - COM_FRONT)
    else:
        ankle_roll *= 0.5
    if not balance[0]:
        ankle_pitch, ankle_roll, st["pitch_sum"] = 0, 0, 0
    ankle_pitch = np.clip(ankle_pitch, -0.3, 0.3)
    ankle_roll = np.clip(ankle_roll, -0.25, 0.25)

    # walking pattern
    half = (1 - SWING) * STEP_TIME / 2
    if recovering:
        catch = np.sqrt(0.23/9.81) * (st["vfast"] - np.array([st["vx"], 0]))
    else:
        catch = 0.2 * np.sqrt(0.23/9.81) * (st["vslow"] - np.array([st["vx"], 0]))
    if not balance[0]:
        catch = np.zeros(2)
    catch_x = np.clip(catch[0], -STEP_LIMIT, STEP_LIMIT)
    catch_y = np.clip(catch[1], -0.03, 0.03)
    stride = np.clip(st["vx"] * half, -0.06, 0.06)
    sway = amount * SWAY * np.cos(2*np.pi * (st["phase"] - SWING/2))

    for leg in "rl":
        p = st["phase"]
        if leg == "l":
            p = (p + 0.5) % 1
        if p < SWING:       # foot in air
            u = p / SWING
            smooth = u*u*(3 - 2*u)
            k = -1 + 2*smooth
            w = smooth
            height = np.sin(np.pi * u)
        else:               # foot on ground
            u = (p - SWING) / (1 - SWING)
            k = 1 - 2*u
            w = 1 - u
            height = 0
        foot_turn = amount * k * turn * half
        x = amount * (k*stride + w*catch_x) - foot_turn*home[leg][1]
        y = amount * w * catch_y
        if leg == "l":
            y = max(y, -0.01)
        else:
            y = min(y, 0.01)
        z = amount * LIFT * height
        lifted = st["side"] == leg
        if lifted:
            z += st["up"]
        target = home[leg] + np.array([x, y - sway - st["shift"], z])
        if (height > 0 and amount > 0) or (lifted and st["up"] > 0):
            tilt = np.eye(3)
        else:
            tilt = ry(ankle_pitch) @ rx(ankle_roll)
        st["angles"][leg] = solve_leg(leg, target, rz(foot_turn) @ tilt,
                                      st["angles"][leg], 2)
        d.ctrl[motor[leg]] = st["angles"][leg]


# ---------- tests ----------
def start_test(n, seed):
    lane = 0
    if n == 6:
        lane = 2
    if n == 7:
        lane = -2
    reset(lane)
    random.seed(seed)
    plan = []
    if n == 1:
        plan = [(4 + random.uniform(-0.3, 0.3), "F", 0.4),
                (8 + random.uniform(-0.3, 0.3), "B", 0.4)]
    if n == 4:
        for i in range(1, 15):
            plan.append((4*i + random.uniform(-0.3, 0.3), random.choice("GH"), 0.2))
    if n == 8:
        plan = [(4 + random.uniform(-0.3, 0.3), "F", 0.7),
                (9 + random.uniform(-0.3, 0.3), "B", 0.7)]
    st.update(test=n, seed=seed, time=0, plan=plan, stage=0, stage_time=0,
              start=d.xpos[torso].copy(), reach=None,
              foot_z={leg: d.xpos[foot[leg]][2] for leg in "lr"},
              hold={"l": 0, "r": 0}, best={"l": 0, "r": 0},
              air={"l": 0, "r": 0}, steps={"l": 0, "r": 0})
    print("START", names[n], "seed", seed)

def test_command():
    n = st["test"]
    st["time"] += m.opt.timestep
    t = st["time"] - 1          # wait 1 second at start
    moved = d.xpos[torso] - st["start"]
    st["vx"], st["turn"], st["lift"] = 0, 0, None
    if st["plan"] and t >= st["plan"][0][0]:
        when, key, speed = st["plan"].pop(0)
        push(key, speed)
    if t < 0:
        return
    if n == 1:
        if 12 <= t < 22:
            st["lift"] = "l"
        if 24 <= t < 34:
            st["lift"] = "r"
    if n == 3:
        if int(t) != int(t - m.opt.timestep) and int(t) % 2 == 0:
            print(f"t={t:.0f} stage={st['stage']} x={moved[0]:.2f} "
                  f"y={moved[1]:.2f} yaw={np.degrees(get_angles()[2]):.0f}")
        old = st["stage"]
        if old == 0:            # 2 m forward
            st["vx"] = 0.1
            if moved[0] >= 2:
                st["stage"] = 1
        elif old == 1:          # turn left 90
            st["turn"] = 0.3
            if get_angles()[2] >= np.radians(87):
                st["stage"] = 2
        elif old == 2:          # 1 m forward
            st["vx"] = 0.1
            if moved[1] >= 1:
                st["stage"] = 3
        if st["stage"] != old:
            st["stage_time"] = st["time"]
    if n in [2, 4, 5, 6, 7] and st["reach"] is None:
        st["vx"] = 0.25 if n == 5 else 0.1
        goal = 2.3 if n == 7 else 3
        if moved[0] >= goal:
            st["reach"] = t
def test_check(feet):
    n = st["test"]
    t = st["time"] - 1
    dt = m.opt.timestep
    for leg in "lr":
        other = "r" if leg == "l" else "l"
        high = d.xpos[foot[leg]][2] - st["foot_z"][leg]
        if high >= 0.03 and leg not in feet and other in feet:
            st["hold"][leg] += dt
            st["best"][leg] = max(st["best"][leg], st["hold"][leg])
        else:
            st["hold"][leg] = 0
        if leg not in feet:
            st["air"][leg] += dt
        else:
            if st["air"][leg] > 0.1 and st["reach"] is None:
                st["steps"][leg] += 1
            st["air"][leg] = 0

    reach = st["reach"]
    done = st["fallen"] or t >= max_time[n]
    if n == 2 and reach is not None and t >= reach + 6:
        done = True
    if n in [4, 5, 6, 7] and reach is not None:
        done = True
    if n == 3 and st["stage"] == 3 and st["time"] - st["stage_time"] > 3:
        done = True
    if not done:
        return

    moved = d.xpos[torso] - st["start"]
    ok = not st["fallen"]
    info = f"x={moved[0]:.2f} y={moved[1]:.2f} time={t:.1f}"
    if n == 1:
        ok = ok and st["best"]["l"] >= 5 and st["best"]["r"] >= 5
        info = f"left={st['best']['l']:.1f}s right={st['best']['r']:.1f}s"
    if n == 2:
        speed = np.linalg.norm(d.qvel[vb:vb+2])
        ok = (ok and reach is not None and reach <= 40 and abs(moved[1]) <= 0.3
              and min(st["steps"].values()) >= 5 and t >= reach + 6 and speed < 0.03)
        info += f" steps={st['steps']}"
    if n == 3:
        miss = np.hypot(moved[0] - 2, moved[1] - 1)
        ok = ok and st["stage"] == 3 and miss <= 0.3
        info += f" miss={miss:.2f}"
    if n in [4, 5, 6, 7]:
        ok = ok and reach is not None
    result = f"{names[n]} seed={st['seed']} {'PASS' if ok else 'FAIL'} {info}"
    print(result)
    with open("results.txt", "a") as f:
        f.write(result + "\n")
    st.update(test=0, vx=0, turn=0, lift=None)

def one_step():
    st["pushes"] = [p for p in st["pushes"] if d.time < p[0]]
    d.xfrc_applied[:] = 0
    for end, force in st["pushes"]:
        d.xfrc_applied[torso, :3] += force
    if st["test"]:
        test_command()
    control()
    mujoco.mj_step(m, d)

    feet = []
    bad = False
    for c in d.contact[:d.ncon]:
        a = m.geom_bodyid[c.geom1]
        b = m.geom_bodyid[c.geom2]
        if (a == 0) != (b == 0):        # touching ground
            if a + b == foot["l"]:
                feet.append("l")
            elif a + b == foot["r"]:
                feet.append("r")
            else:
                bad = True
    if (bad or d.xpos[torso][2] - ground_height() < 0.196) and not st["fallen"]:
        st["fallen"] = True
        print("ROBOT FELL")
    if st["test"]:
        test_check(feet)


# ---------- keyboard ----------
def key_press(key):
    ch = chr(key) if 32 < key < 127 else " "
    if ch in "12345678":
        start_test(int(ch), random.randint(0, 999))
    elif ch in "R0":
        reset(0)
    elif ch == "T":
        reset(0)
    elif ch == "U":
        reset(2)
    elif ch == "O":
        reset(-2)
    elif ch in "FBGH":
        push(ch, strength[0])
    elif ch == "P":
        strength[0] = {0.2: 0.4, 0.4: 0.7, 0.7: 0.2}[strength[0]]
        print("push strength", strength[0])
    elif ch == "K":
        balance[0] = not balance[0]
        print("balance", balance[0])
    elif st["test"] == 0:
        if key == 265:
            st["vx"] = min(0.25, round(st["vx"] + 0.025, 3))
        elif key == 264:
            st["vx"] = max(-0.1, round(st["vx"] - 0.025, 3))
        elif key == 263:
            st["turn"] = min(0.4, round(st["turn"] + 0.1, 1))
        elif key == 262:
            st["turn"] = max(-0.4, round(st["turn"] - 0.1, 1))
        elif ch == "X":
            st.update(vx=0, turn=0, lift=None)
        elif ch in "QE":
            leg = "l" if ch == "Q" else "r"
            new = None if st["lift"] == leg else leg
            st.update(vx=0, turn=0, lift=new)
        print("speed", st["vx"], "turn", st["turn"], "lift", st["lift"])


strength = [0.4]
reset(0)

if len(sys.argv) > 1:
    for seed in range(3):
        start_test(int(sys.argv[1]), seed)
        while st["test"]:
            one_step()
else:
    print("1-8 tests | F B G H push | P strength | arrows walk | X stop")
    print("Q E lift foot | T flat U rough O slope | K balance | R reset")
    keys = []
    with mujoco.viewer.launch_passive(m, d, key_callback=keys.append) as viewer:
        flags = viewer.opt.flags.copy()
        groups = viewer.opt.geomgroup.copy()
        while viewer.is_running():
            begin = time.time()
            with viewer.lock():
                while keys:
                    key_press(keys.pop(0))
                for i in range(5):
                    one_step()
                viewer.opt.flags[:] = flags
                viewer.opt.geomgroup[:] = groups
                viewer.cam.lookat[:] = d.xpos[torso]
            viewer.sync()
            time.sleep(max(0, 0.01 - (time.time() - begin)))