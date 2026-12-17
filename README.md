# Graph-to-Physics: Real-Time Neural Physics & Collision Engine

A real-time, hybrid physics engine combining Graph Neural Networks (`GINEConv`) with classical Position-Based Dynamics (PBD).

This project bypasses naive autoregressive coordinate prediction to eliminate rollout drift and phantom energy bugs. It demonstrates end-to-end ML systems design by coupling a Physics-Informed Neural Network (PINN) trained on Newtonian collision graphs with a vectorized `cKDTree` spatial partitioning solver and an interactive 60 FPS desktop telemetry dashboard.

The goal is not just to imitate bouncing particles, but to demonstrate how unstructured spatial interactions are converted into translation-invariant graphs, evaluated through edge-conditioned message passing, and stabilized in real time.

## Core Architecture

The system is decoupled into two distinct pipelines to separate offline synthetic data generation and GPU training from the low-latency real-time simulation engine:

### 1. The Neural Physics Engine (Backend)
- **Translation-Invariant Data Pipeline (`generate_dataset.py`):** Simulates 100 randomized episodes (50–300 particles each) using exact 2D Newtonian elastic impulse math ($m = r^2$). Global $(x, y)$ positions are stripped from node features `[vx, vy, mass, radius]` so the model generalizes identically anywhere in space.
- **4D Relative Edge Geometry:** Encodes pairwise collision geometry `[rel_x, rel_y, dist, radii_sum]` directly onto bidirectional graph edges, filtering out empty frames and training strictly on velocity deltas ($\Delta v$).
- **`GINEConv` Architecture (`train.py`):** A 2-hop edge-conditioned Graph Isomorphism Network (`4 -> 64 -> 64 -> 2`) that fuses edge geometry into neighbor messages to distinguish head-on hits from glancing blows and propagate multi-body chain collisions.
- **Masked PINN Loss:** Masks MSE loss strictly to active colliding nodes (`torch.unique(edge_index)`) to prevent non-colliding particles from biasing predictions toward zero. Adds conservation penalties for both **linear momentum** ($\sum mv$) and **kinetic energy** ($\sum \frac{1}{2}mv^2$), achieving sub-0.05 masked loss and exporting lightweight `.pth` weights.

### 2. The Hybrid Inference & PBD Pipeline (Frontend)
Purely neural zero-gravity models vibrate endlessly when pressed into static piles under gravity. To bridge the gap between elastic neural impulses and rock-solid resting stability, the Pygame runtime pairs `GINEConv` with classical physics guardrails:
- **Vectorized Broad-Phase (`cKDTree`):** Replaces $O(N^2)$ pairwise collision checks with an $O(N \log N)$ NumPy-indexed spatial tree (`output_type="ndarray"`), dropping CPU solver time from ~30 ms to under 0.5 ms.
- **Support-Gated Neural Routing:** In Zero-G mode, every collision runs through `GINEConv` to conserve kinetic energy indefinitely. Under gravity, `GINEConv` handles mid-air and falling impacts while already-supported stacks are routed to an inelastic PBD solver.
- **Jacobi Relaxation & Sleep Locking:** Runs 5 vectorized `np.add.at` overlap resolution passes with infinite effective mass (`inv_mass = 0`) for sleeping particles, propagates support bottom-up across stacked layers, and syncs velocity to net displacement (`pos - prev_pos`) to eliminate V-groove jitter (`0.00 kJ` residual energy).
- **Non-Overlapping Telemetry UI:** Renders a dedicated top telemetry ribbon (mode pill, FPS, GNN latency, particle scale, live **Kinetic Energy sparkline**, momentum, and window-shake impulse meter) and a bottom keycap control dock so zero particles are ever obscured.

## Installation & Execution

Clone the repository and set up an isolated Python virtual environment:

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/NeuralPhysics.git
cd NeuralPhysics

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install numpy scipy torch torch-geometric pygame
```

### Run the Pipeline
```bash
# (Optional) Regenerate the synthetic collision graph dataset
python src/generate_dataset.py

# (Optional) Train the GINEConv PhysicsGNN model on GPU
python src/train.py

# Launch the interactive neural physics sandbox
python src/simulate.py

# Launch the industrial hopper & chute digital twin
python src/usecase.py
```

## Usage & Controls (`src/simulate.py`)

The sandbox runs as a responsive `960x660` dark-themed dashboard locked at 60 FPS with live thermodynamic telemetry.

- **Window Shake / `[W]` Key:** Drag the OS window across your desktop (or press `[W]`) to apply real inertial acceleration ($-\mathbf{a}_{\text{window}}$) and slosh the particles around.
- **Left Click & Drag (On Particle):** Grab and fling any particle directly with a spring-damped cursor tether.
- **Left Click & Drag (Empty Space):** Slingshot-spawn a new particle with a live launch velocity readout.
- **Right Click (Hold):** Activate a radial gravity vortex field (radius `240 px`).
- **`[V]` Key:** Toggle the right-click vortex between `ATTRACT` and `REPEL`.
- **`[G]` Key:** Toggle between `ZERO-G ELASTIC` (pure `GINEConv` conservation) and `GRAVITY: ON` (hybrid GNN + PBD settling).
- **`[-]` / `[+]` Keys:** Scale all particle radii live (`0.5x` to `1.6x`) with proportional $r^2$ mass updates.
- **`[M]` Key:** Toggle between `VARIABLE` mass and `UNIFORM` mass modes.
- **`[C]` / `[R]` Keys:** Clear the arena or reset to a freshly randomized 140-particle state.

## Future Scope
- **3D Volumetric Generalization:** Extending the 4D relative edge features to 3D `(rel_x, rel_y, rel_z, dist, radii_sum)` with spherical mass scaling ($m = r^3$) and `pyglet` / OpenGL rendering.
- **Learned Static Friction & Restitution:** Incorporating material coefficients (friction, bounciness) directly into the node feature vector so heterogeneous materials (e.g., rubber vs. steel) can interact inside the same graph.
- **End-to-End Hopper Telemetry:** Applying the vectorized NumPy `cKDTree` and non-overlapping top-ribbon/keycap-dock HUD to `src/usecase.py` for 60 FPS granular stress-heatmap visualization under heavy industrial loads.

## Repository Structure

```text
NeuralPhysics/
├── data/
│   └── physics_dataset_v2.pkl   # Serialized collision graphs (x, edge_index, edge_attr, y)
├── models/
│   └── physics_brain.pth        # Trained GINEConv PyTorch state dictionary
├── src/
│   ├── generate_dataset.py      # Newtonian simulation & graph data factory
│   ├── train.py                 # GINEConv architecture, masked MSE & PINN loss training loop
│   ├── simulate.py              # Interactive Zero-G / Gravity sandbox & telemetry HUD
│   └── usecase.py               # Industrial hopper & chute granular digital twin
└── README.md
```
