# Grasp Training Simulation

COMP0213 Group 05

This project simulates robotic grasps in PyBullet and trains a classifier to
predict whether a grasp will hold, before it is ever tried. You pick a gripper
and an object, the app samples grasp poses around the object, runs each one in
simulation (approach, close, lift, hold), and labels it as a success or a
failure. Those labelled grasps become a balanced dataset that you can train a
classifier on and then test against grasps it has never seen.

Everything runs from a PyQt6 desktop app with user accounts, so each person's
grasps, datasets, models and activity are kept separate.

**Grippers:** two-finger PR2 gripper, three-finger Schunk SDH hand, and a
Franka Panda arm (moved with inverse kinematics).
**Objects:** cube and cylinder.
**Classifiers:** SVM (default), logistic regression, and a neural network
(multilayer perceptron).

On top of the required pipeline there is a shake test that scores how firmly
an object is held, and a genetic algorithm that uses that score to search for
stronger grasps.

## Requirements

- Python 3.12 or newer (developed and tested on Python 3.14)
- The packages in `requirements.txt`:

| Library | What we use it for |
|---|---|
| PyBullet | Physics simulation of the grippers and objects |
| pandas | Building, saving and loading datasets |
| scikit-learn | Classifiers, feature scaling, train/test splits and metrics |
| Matplotlib | Report plots |
| PyQt6 | The desktop app |
| pytest | Running the tests |

User data is stored with SQLite, which comes with Python.

## Installation

Clone the repository:

```bash
git clone https://github.com/COMP0213/Group-05.git
cd Group-05
```

### Linux / WSL (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyPI only has ready-made PyBullet builds for Linux up to Python 3.11, so on a
newer Python `pip` compiles PyBullet from source. That takes a few minutes and
needs a C compiler (`sudo apt install build-essential`).

### Windows / macOS

`pip install pybullet` usually fails on Windows without the C++ build tools.
The easiest options are:

- use **WSL** and follow the Linux steps above, or
- use **conda**: `conda install -c conda-forge pybullet`, then
  `pip install -r requirements.txt` for everything else.

## Running the app

Always run commands from the repository's top folder.

```bash
python main.py
```

A typical session looks like this:

1. **Register** an account (or log in).
2. Choose a **gripper** and an **object** at the top of the main screen.
3. **Run grasp** tries a single random grasp. Tick *Show Run grasp in simulator* to watch
   it in the PyBullet window.
4. **Generate dataset** runs grasps until it has an equal number of successes
   and failures. The size is set in **Settings** (120 by default). This can
   take a few minutes.
5. Pick a classifier and press **Train model**. The app reports the average
   accuracy over three random 80/20 splits.
6. **Run test** checks the trained model on new grasps it hasn't seen.
7. **Run genetic algorithm** searches for a strong grasp, and **Show best
   grasp** replays the winner in the simulator.
8. **My grasps** and **My models** list your saved data. Select a row and press
   **Delete selected** to remove it (this can't be undone).
9. **Generate PNG reports** saves plots and statistics to `data/reports/`
   (change the folder in Settings).

The FAQ and About pages are available from the start menu and the main screen.

## Other scripts

These run without the GUI and are handy for checking things quickly.

```bash
python run_simulation.py              # one PR2 grasp straight down on the cube -> SUCCESS
python run_simulation.py --miss       # the same grasp shifted 5 cm sideways -> FAILURE
python run_simulation.py --cylinder   # grasp the cylinder instead

python shake_demo.py                  # shake test on five two-finger cube grasps (opens PyBullet)

python classification_analysis.py     # the classifier results and figures used in the report
python classification_analysis.py --gripper three-finger --object cylinder

python -m model.genetic --runs 5      # several genetic-algorithm runs, keeps the best grasp
```

`classification_analysis.py` and `model.genetic` both accept `--help` to list
their options (dataset size, seed, number of splits, population size and so
on).

## Running the tests

```bash
python -m pytest -q
```

The tests cover the database, objects, the Panda gripper, the simulation demo,
reports, training and testing, the controller, and the GUI (using a stub
controller, so no simulation is needed).

## Configuration

Simulation settings live in `config.py`, for example the time step, how far
the gripper backs off before approaching (`APPROACH_DISTANCE`), how high it
lifts (`LIFT_HEIGHT`), how long it holds (`HOLD_SECONDS`), the success
threshold (`SUCCESS_MIN_HEIGHT`) and the sampling ranges. Units are metres,
seconds, radians and newtons. Settings you might change day to day, like the
dataset size and the report folder, are on the app's Settings page instead.

`RANDOM_SEED` (42) is the default seed for scripts, so their results can be
reproduced. The app itself samples randomly each time.

## How it works

The code follows a Model-View-Controller structure:

- **View** (`view/`) – the PyQt6 screens. They never import the model; every
  action goes through the controller (there's a test that checks this).
- **Controller** (`controller/`) – `BaseController` defines what the app can
  do, `AppController` implements it, and `StubController` stands in for it in
  the GUI tests. It also checks that a user is logged in.
- **Model** (`model/`) – everything else:

```
model/
  sampling.py         GraspSampler – random poses on a sphere around the object
  simulation.py       GraspExecutor runs a grasp; GraspPose and GraspResult hold the data
  grippers.py         Gripper (abstract) -> TwoFingerGripper, ThreeFingerGripper, PandaGripper
  objects.py          GraspObject (abstract) -> Cube, Cylinder
  data_collection.py  builds balanced datasets
  classifier.py       GripClassifier (abstract) -> SVM, LogisticRegression, NeuralNetwork
  evaluation.py       Evaluator – tests a model on unseen grasps
  shake_test.py       ProgressiveShakeTest – scores how firmly an object is held
  genetic.py          GeneticAlgorithm – searches for stronger grasps
  database.py         Database – accounts, grasps, models and activity (SQLite)
  reporting.py        PNG plots and statistics
```

Other folders:

```
assets/          URDF files for the three-finger hand and the objects, plus a small sample dataset
data/            created when you run the app: database.db, datasets, trained models, reports
docs/            UML diagrams, the report, and the workload summary
tests/           pytest tests
examples/        the lab demo we started from
src/arm/         an early robot-arm prototype, replaced by PandaGripper
```

### Grasp poses and datasets

A grasp pose is the gripper's position and orientation **relative to the
object**: `x, y, z` in metres and `roll, pitch, yaw` in radians. All three
angles at zero means the fingers point straight down, for every gripper.

The pose is recorded once the gripper has moved in, just before the fingers
close, so the features describe the grasp the classifier is asked about.
A grasp counts as a success if the object is still at least 5 cm above where
it started after a 3.5 s hold.

Dataset columns are `x, y, z, roll, pitch, yaw, success`, with `success`
(1 or 0) last.

## Report, diagrams and team

- The report is in `docs/` (`report.pdf`).
- Simplified UML diagrams used in the report, and the full versions
  (`.drawio`, open with [diagrams.net](https://app.diagrams.net)), are in
  `docs/`.
- `docs/workload_summary.md` describes who worked on what.

## Known limitations

- Long actions (generating a dataset, the genetic algorithm) block the window
  while they run; a "please wait" box is shown instead.
- The Panda arm succeeds much less often than the other grippers, because some
  sampled poses are hard for a fixed arm to reach.
- Results appear as plain text rather than formatted summaries.
