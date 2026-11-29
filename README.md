# Humanoid Robot Walking Simulation (Robotis OP3)

NeuroTech & Robotics Hackathon 2026, Track 2, Theme 1
Team: [Gandiva] | Members: [Karthik N,Hitesh M S ,Jahnavi P,Gurukiran R]

## About
A model-based controller for the Robotis OP3 in MuJoCo. It stands, walks,
turns and tries to recover from pushes.

Method: inverse kinematics, ankle feedback, centre of mass shifting,
a phase-based walking pattern and recovery steps.

## Requirements
- Python 3.11
- MuJoCo 4.0.1
- NumPy

## Setup (Windows PowerShell)
Run from the `Humanoid_Robot` folder:

```powershell
py -3.11 -m pip install mujoco==4.0.1 numpy
```

If the robot model is missing:

```powershell
git clone https://github.com/google-deepmind/mujoco_menagerie models/mujoco_menagerie
```

## Folder structure
```
Humanoid_Robot/
├── main.py                 controller, scenes, tests, keyboard
├── README.md
├── results.txt             created when a test finishes
└── models/
    └── mujoco_menagerie/
        └── robotis_op3/    robot model (not modified)
```
`main.py` also creates `my_scene.xml` inside `robotis_op3` for the test
ground. The robot model itself is not changed.

## Run with the 3D window
```powershell
py -3.11 main.py
```
Click inside the window before pressing keys.

## Run each level's test
Each command runs the test 3 times without a window.

| Level | Command | Pass condition |
|---|---|---|
| L1 Balance | `py -3.11 main.py 1` | Survive 0.4 m/s front and back pushes; each foot 3 cm up for 5 s |
| L2 Walk | `py -3.11 main.py 2` | 3 m in 40 s, drift up to 0.3 m, 5+ steps per foot, stand 5 s |
| L3a Course | `py -3.11 main.py 3` | 2 m, 90° left, 1 m; within 0.3 m in 90 s |
| L3b Side pushes | `py -3.11 main.py 4` | 3 m in 60 s with 0.2 m/s pushes every 4 s |
| L3c Fast walk | `py -3.11 main.py 5` | 3 m in 20 s |
| L4a Rough ground | `py -3.11 main.py 6` | 3 m over bumps up to 1.5 cm in 60 s |
| L4b Slope | `py -3.11 main.py 7` | 2 m up a 5° slope in 60 s |
| L4c Big pushes | `py -3.11 main.py 8` | Survive 0.7 m/s front and back pushes |

A fall means a body part other than the feet touches the ground, or the
torso drops below 0.196 m.

## Keyboard controls
| Key | Action |
|---|---|
| 1 to 8 | Run a test (table above) |
| F | Forward push (from behind) |
| B | Backward push (from front) |
| G / H | Left / right push |
| P | Change push strength: 0.2, 0.4, 0.7 m/s |
| Up / Down | Increase / decrease speed |
| Left / Right | Turn |
| X | Stop |
| Q / E | Lift left / right foot |
| T / U / O | Place robot on flat / rough / slope |
| K | Balance feedback on / off |
| R or 0 | Reset |

## Main parameters (top of `main.py`)
| Name | Meaning |
|---|---|
| CROUCH | Knee bend |
| STEP_TIME, SWING | Step timing |
| LIFT | Foot height |
| SWAY | Side movement of the body |
| ANKLE_P, ANKLE_D, COM_P | Balance gains |
| PUSH_LIMIT, STEP_LIMIT | When to step and how far |

## Current results
| Level | Status |
|---|---|
| L1 | passed |
| L2 | Passed in 1 run (3.01 m, drift 0.09 m) |
| L3a, L3b, L3c | passed l3b passed for one trail |
| L4a, L4b, L4c | Not passed |

## Known problems
- Falls on the backward push in L1.
- Falls early in some walking runs.
- Recovery step may be too small for 0.7 m/s pushes.

## Notes
- The official test kit was not available to us, so the scenes and pass
  checks are our own and may differ from the official ones.
- The controller sends only joint commands. External force is used only
  by the test code to create pushes.
- AI assistance: [google gemini,chat gpt,claude], used for [ explanations,mathematics,Inverse kinematics,Report documentation].