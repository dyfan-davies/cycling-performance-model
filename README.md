# Cycling Performance Modeller

An advanced physics simulation engine designed to model cycling performance and optimise race strategies using Genetic Algorithms.

## 📝 Overview

This project achieves two primary objectives:
1.  **Performance Prediction:** Estimates course completion time from a rider's power profile using a custom physics engine.
2.  **Strategy Optimisation:** Uses a Genetic Algorithm to search for faster pacing strategies at a target average power.

Results are estimates. Check the actual average powers when comparing strategies:
power limits and coasting can prevent an exact match to the target.

**Live Demo:** http://cycling-performance-model.streamlit.app

## ⚙️ Key Features

* **⏱️ Ride Time Calculator:** Predicts finish time given a fixed power output, accounting for mass, aerodynamics, and rolling resistance.
* **⚡ Power Estimator:** Reverse-calculates the required average power (Watts) to achieve a specific target finish time using bisection search.
* **📈 Race Strategy Optimiser:** Uses an evolutionary algorithm to search for an efficient distribution of power across a course. After a successful run, preview and download equal-block and distance-proportional PNG stem stickers, with distances in kilometres. The offline runner saves both versions too.

The pacing guide and stickers use four broad cues: Easy below 75% of FTP,
Tempo from 75% to below 95%, Push from 95% to below 110%, and Hard at 110%
or above. These cues are not precise training zones; target watts provide the
more specific instruction.
Sticker labels are centred on their blocks in both layouts. On the
distance-proportional version, labels for very short blocks may overlap.

The online optimiser allows populations of 4–10 and 2–10 generations. It
retains 10% of the population as elites, rounded to the nearest whole candidate
with halves rounded up and a minimum of one.

Offline stickers are saved in `Stem Stickers` beside `run_app.py`. Their
filenames include the GPX filename, rider weight, FTP, target and actual average
power, GA population and generations, and the creation timestamp. The two versions
have `equal_blocks` and `to_scale` suffixes. Existing stickers are not moved.
Route names are shortened and cleaned for safe filenames; the filename does not
record every simulation setting.

## 🛠️ System Architecture

The application is built on a modular, object-oriented design:

* **Physics Engine (`physics_engine.py`):** A time-stepping solver that integrates mechanical forces (Gravity, Drag, Rolling Resistance) and physiological states (Skiba W' Model) at 1-second intervals. It calculates dynamic variables such as **Apparent Wind Yaw** and **Cornering Limits** rather than relying on static averages.
* **Optimiser (`optimizer.py`):** Implements a Genetic Algorithm with selection, crossover, mutation, and elitism to evolve optimal pacing strategies.
* **GPX Tool (`gpx_tool.py`):** An ETL pipeline that cleans raw GPS data using Haversine distance calculations and Savitzky–Golay signal smoothing to remove GPS jitter.
* **Frontend:** Built with Streamlit and PyDeck for interactive 3D data visualization.

GPX tracks must include elevation at every point. Large files are downsampled to
at most 3,500 points by default, preserving the start and finish; this can still
remove route detail. Gradients used by the simulation are calculated from the
smoothed elevation profile. Short tracks that cannot be smoothed use their raw
elevations.

## 🚀 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/dyfan-davies/cycling-performance-model.git
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    streamlit run Home.py
    ```

The Streamlit demo courses are loaded from the `GPX files` folder relative to
the project working directory. Keep the demo files there when running locally
or deploying the app; uploaded GPX files are unaffected.

For the focused model regression tests, run `python -m unittest discover -s tests`.

### Offline run settings

Run `python run_app.py` from the project directory. Edit the commented
`OFFLINE_SETTINGS` section near the top of `run_app.py`:

* `run_settings.test_mode`: `True` uses the smaller `test_ga_*` population,
  generations and elitism; `False` uses the normal `ga_*` settings. Test mode
  changes only GA settings, not the physics or route detail.
* `ga_elitism_percent` and `test_ga_elitism_percent` set the percentage of each
  population retained unchanged. Counts are rounded to the nearest whole
  candidate, with halves rounded up. For example, 10% of 50 retains 5, and
  test-mode 25% of 4 retains 1. Small percentages may round to zero.
* `run_settings.num_comparative_runs` controls how often the comparison is
  repeated. The final genetic pacing report, comparison and stickers use the
  fastest completed GA run and its corresponding baseline; per-run plots remain
  available. `auto_downsample` controls the 3,500-point GPX limit.
* `chart_settings.show_optional_charts` is the master switch for the five
  optional offline charts. Set it to `False` to hide all five, or to `True`
  to use their individual switches. The pacing guide and both stem stickers
  remain enabled when a GA run completes successfully.
* Set `course_settings.gpx_filename` to the route file. The default points to
  the `GPX files` folder relative to the project working directory; change the
  filename to select another route in that folder, or provide an absolute path.
  `segmentation_mode` can be `manual_segmentation` or `automatic`. With
  `manual_segmentation`, the runner uses the boundaries in
  `manual_segment_boundaries_km` for the matching **filename**, or automatic
  segmentation if there is no match. Graean's boundaries are included.
  To add another manual course, add its filename and a list of distances in km
  to that section. `automatic` ignores all manual boundaries.
  The former name `route_specific` remains supported for older configurations.
* `manual_crr_override` above zero replaces the tyre-plus-surface Crr. Set it
  to zero to use those choices instead. Starting elevation comes from the GPX,
  overriding `starting_elevation_m`.

The terminal shows the active settings and overrides before simulation. For GA
breeding, use a population of at least four and fewer elites than the population.
Keeping every candidate as an elite is allowed but produces no new candidates.
These settings affect the offline runner, not the Streamlit page controls.
The separate batch experiment runners still read `config.json`; changes there
do not update `OFFLINE_SETTINGS`, or vice versa. Their demo routes are also read
from the `GPX files` folder.

### Reading the code

* `Home.py` and `pages/` provide the Streamlit interface; the numbered pages
  gather inputs and call the model helpers.
* `run_app.py` runs the offline comparison using `OFFLINE_SETTINGS` and exposes
  orchestration helpers used by the Streamlit pages.
* `gpx_tool.py` parses and segments routes; `physics_engine.py` simulates a
  power profile; `optimizer.py` searches over segment power profiles.
* `batch_experiment_runner.py` and `batch_experiment_runner_version_1.py` are
  offline GA-configuration experiments with their own fixed assumptions.
  `analytics.py` handles optional Streamlit analytics.

The solver works in metres, seconds, watts and joules internally. Its log uses
kilometres and km/h for distance and speed. Supplying a power-profile list to
the simulator allows the W' depletion logic to modify that list; pass a copy
when the original targets must be preserved.

## 🧠 The Physics Model

The engine balances four primary mechanical forces at every time step ($dt=1s$):

1.  **Gravity:** $F_{grav} = m \cdot g \cdot \sin(\theta)$
2.  **Rolling Resistance:** $F_{roll} = C_{rr} \cdot m \cdot g \cdot \cos(\theta)$
3.  **Aerodynamic Drag:** $F_{drag} = 0.5 \cdot \rho \cdot C_d A \cdot v^2$
4.  **Propulsion:** $F_{prop} = (P \cdot \eta) / v$

### Advanced Logic
* **Cornering Physics:** The model scans the GPX path ahead to calculate the radius of curvature ($r$) and enforces speed limits ($v_{max} = \sqrt{\mu g r}$) to prevent unrealistic cornering speeds.
* **Physiology Engine:** Implements the **Skiba $W'$ Model** to track anaerobic work capacity. It allows the rider to surge above Critical Power on climbs but forces recovery or "bonking" if the energy battery depletes.

## 🧬 Genetic Algorithm Methodology

To solve the pacing problem, the system evolves a population of "riders" over multiple generations:
1.  **Population:** Randomly initialized power strategies (genes).
2.  **Selection:** Strategies are simulated; fastest times are selected as parents.
3.  **Crossover:** Parent strategies are spliced to create new "child" strategies.
4.  **Mutation:** Random variations are introduced to avoid local optima.
5.  **Elitism:** The best strategies are preserved across generations.

## 📄 License

This project is licensed under the [GNU General Public License v3.0] - see the LICENSE file for details.

---

### Author
**Dyfan Davies** *MPhys Physics (Cardiff University) | MSc Sports Engineering (Sheffield Hallam)*
[Connect on LinkedIn](https://www.linkedin.com/in/dyfan-davies/)