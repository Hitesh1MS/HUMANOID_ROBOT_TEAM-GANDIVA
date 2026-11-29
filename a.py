
import mujoco
from pathlib import Path

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mujoco_menagerie"
    / "robotis_op3"
    / "scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

print("\n========== OP3 MODEL INSPECTION ==========")

print("Timestep:", model.opt.timestep)
print("Number of joints:", model.njnt)
print("Number of actuators:", model.nu)
print("Number of bodies:", model.nbody)
print("Number of geoms:", model.ngeom)
print("Number of sensors:", model.nsensor)

print("\n========== ACTUATOR LIMITS ==========")

for i in range(model.nu):

    print(
        model.actuator(i).name,
        "Kp:", model.actuator_gainprm[i, 0],
        "Control range:",
        model.actuator_ctrlrange[i],
        "Force range:",
        model.actuator_forcerange[i]
    )

print("\n========== GROUND INFORMATION ==========")

for i in range(model.ngeom):

    name = model.geom(i).name

    if name == "floor":
        print("Ground geom ID:", i)
        print("Friction:", model.geom_friction[i])
        print("Contact dimension:", model.geom_condim[i])

print("\n========== FOOT COLLISION GEOMETRY ==========")

for i in range(model.ngeom):

    name = model.geom(i).name

    if name.startswith(""):
        if "foot" in name.lower():
            print(name, i)

print("\n========== INSPECTION COMPLETE ==========")
