import numpy as np
import scipy.spatial
import pickle

dataset = []
EPISODES = 100
FRAMES = 100

for episode in range(EPISODES):
    num_balls = np.random.randint(50, 300)

    radius = np.random.uniform(2.0, 12.0, num_balls)
    mass = radius**2
    max_r = np.max(radius)

    pos_x = np.random.rand(num_balls) * (800 - max_r * 2) + max_r
    pos_y = np.random.rand(num_balls) * (600 - max_r * 2) + max_r

    vel_x = (np.random.rand(num_balls) - 0.5) * 6
    vel_y = (np.random.rand(num_balls) - 0.5) * 6

    # HISTORY BUFFERS DELETED. The GNN only needs the immediate kinematic state.

    for frame in range(FRAMES):
        pos_x += vel_x
        pos_y += vel_y

        np.clip(pos_x, radius, 800 - radius, out=pos_x)
        np.clip(pos_y, radius, 600 - radius, out=pos_y)

        hit_left = pos_x == radius
        hit_right = pos_x == 800 - radius
        vel_x[hit_left] = np.abs(vel_x[hit_left])
        vel_x[hit_right] = -np.abs(vel_x[hit_right])

        hit_top = pos_y == radius
        hit_bottom = pos_y == 600 - radius
        vel_y[hit_top] = np.abs(vel_y[hit_top])
        vel_y[hit_bottom] = -np.abs(vel_y[hit_bottom])

        points = np.column_stack((pos_x, pos_y))
        tree = scipy.spatial.cKDTree(points)
        close_pairs = tree.query_pairs(r=max_r * 2)

        # --- 1. NEW NODE FEATURES ---
        # Cache the pre-collision velocities to calculate Delta V later
        old_vel_x = vel_x.copy()
        old_vel_y = vel_y.copy()

        # Notice: pos_x and pos_y are completely removed from the node inputs
        node_features = np.column_stack(
            (old_vel_x, old_vel_y, mass.copy(), radius.copy())
        )

        valid_sources, valid_targets = [], []

        if len(close_pairs) > 0:
            ball_i, ball_j = zip(*close_pairs)
            for i, j in zip(ball_i, ball_j):
                dist_x = pos_x[j] - pos_x[i]
                dist_y = pos_y[j] - pos_y[i]
                dist = np.sqrt(dist_x**2 + dist_y**2)

                if dist == 0:
                    dist = 0.0001

                if dist >= (radius[i] + radius[j]):
                    continue

                nx = dist_x / dist
                ny = dist_y / dist
                dvx = vel_x[j] - vel_x[i]
                dvy = vel_y[j] - vel_y[i]
                impact_speed = dvx * nx + dvy * ny

                if impact_speed > 0:
                    continue

                valid_sources.extend([i, j])
                valid_targets.extend([j, i])

                # Standard Newtonian math (Ground Truth)
                m_total = mass[i] + mass[j]
                impulse_i = (2 * mass[j] / m_total) * impact_speed
                impulse_j = -(2 * mass[i] / m_total) * impact_speed

                vel_x[i] += impulse_i * nx
                vel_y[i] += impulse_i * ny
                vel_x[j] += impulse_j * nx
                vel_y[j] += impulse_j * ny

        # --- 2. NEW EDGE FEATURES ---
        if len(valid_sources) > 0:
            edge_index = np.vstack((valid_sources, valid_targets))
            src = edge_index[0]
            tgt = edge_index[1]

            # Calculate the explicit geometry between the crashing nodes
            rel_x = pos_x[tgt] - pos_x[src]
            rel_y = pos_y[tgt] - pos_y[src]
            dist = np.sqrt(rel_x**2 + rel_y**2) + 1e-5
            radii_sum = radius[src] + radius[tgt]

            edge_attr = np.column_stack((rel_x, rel_y, dist, radii_sum))
        else:
            edge_index = np.empty((2, 0), dtype=int)
            edge_attr = np.empty((0, 4), dtype=np.float32)

        # --- 3. NEW TARGETS (Delta V) ---
        if edge_index.shape[1] > 0:
            # The AI is now graded strictly on how much it changes the velocity
            delta_vx = vel_x - old_vel_x
            delta_vy = vel_y - old_vel_y
            target_delta_v = np.column_stack((delta_vx, delta_vy))

            frame_data = {
                "x": np.array(node_features, dtype=np.float32),
                "edge_index": np.array(edge_index, dtype=np.int64),
                "edge_attr": np.array(edge_attr, dtype=np.float32),
                "y": np.array(target_delta_v, dtype=np.float32),
            }
            dataset.append(frame_data)

# Save the newly structured data
with open("data/physics_dataset_v2.pkl", "wb") as f:
    pickle.dump(dataset, f)
print(f"Saved {len(dataset)} collision frames with Edge Features and Delta V targets.")
