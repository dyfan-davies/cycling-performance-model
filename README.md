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
* **📈 Race Strategy Optimiser:** Uses an evolutionary algorithm to search for an efficient distribution of power across a course. After a successful run, preview and download a printable PNG stem sticker showing the pacing guide in miles.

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

For the focused model regression tests, run `python -m unittest discover -s tests`.

### Reading the code

* `Home.py` and `pages/` provide the Streamlit interface; the numbered pages
  gather inputs and call the model helpers.
* `run_app.py` runs the offline comparison from `config.json` and exposes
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