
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
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print("\n========== BODY INSPECTION ==========")

for i in range(model.nbody):

    name = model.body(i).name
    position = data.xpos[i]

    print(
        f"ID: {i:2d} | "
        f"Body: {name:20s} | "
        f"Position: {position}"
    )

print("\n========== GEOMETRY INSPECTION ==========")

for i in range(model.ngeom):

    geom = model.geom(i)
    body_name = model.body(geom.bodyid).name

    print(
        f"Geom ID: {i:2d} | "
        f"Name: {geom.name:20s} | "
        f"Body: {body_name:20s} | "
        f"Type: {geom.type}"
    )

print("\n========== COMPLETE ==========")
