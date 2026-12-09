import time
import pygame
import numpy as np
import scipy.spatial
import torch
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINEConv


class PhysicsGNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.node_encoder = Linear(4, 64)

        mlp1 = Sequential(Linear(64, 64), ReLU(), Linear(64, 64))
        self.conv1 = GINEConv(nn=mlp1, edge_dim=4)

        mlp2 = Sequential(Linear(64, 64), ReLU(), Linear(64, 64))
        self.conv2 = GINEConv(nn=mlp2, edge_dim=4)

        self.decoder = Linear(64, 2)

    def forward(self, x, edge_index, edge_attr):
        x = x.float()
        edge_attr = edge_attr.float()
        x = F.relu(self.node_encoder(x))
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        return self.decoder(x)


def stress_to_color(stress):
    """Map normalized impact stress [0, 1] to Deep Teal -> Amber -> Crimson."""
    s = float(np.clip(stress, 0.0, 1.0))
    if s < 0.5:
        t = s * 2.0
        r = int(34 + t * 216)
        g = int(185 + t * 10)
        b = int(235 - t * 205)
    else:
        t = (s - 0.5) * 2.0
        r = int(250 - t * 10)
        g = int(195 - t * 145)
        b = int(30 + t * 25)
    return (r, g, b)


def _point_in_triangle(px, py, a, b, c):
    """Vectorized half-plane sign check for solid triangle interior."""
    d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1])
    d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1])
    d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_neg & has_pos)


def build_chute_geometry(width, gate_half_width, valve_closed):
    """Construct one-sided signed-distance chute walls, solid wedge, and optional shutoff valve."""
    cx = float(width // 2)
    throat_y = 285.0

    raw_walls = [
        # Upper main hopper walls
        ((130.0, 75.0), (cx - gate_half_width, throat_y), (1.0, -0.3)),
        ((float(width - 130), 75.0), (cx + gate_half_width, throat_y), (-1.0, -0.3)),
        # Lower secondary collection chute
        ((145.0, 392.0), (cx - 64.0, 545.0), (1.0, -0.3)),
        ((float(width - 145), 392.0), (cx + 64.0, 545.0), (-1.0, -0.3)),
    ]

    # When SPACE closes the flow, insert a solid horizontal shutoff plate across the throat
    if valve_closed:
        raw_walls.append(
            (
                (cx - gate_half_width - 4.0, throat_y),
                (cx + gate_half_width + 4.0, throat_y),
                (0.0, -1.0),
            )
        )

    hopper_walls = []
    for (x1, y1), (x2, y2), (hint_x, hint_y) in raw_walls:
        wx, wy = x2 - x1, y2 - y1
        length = float(np.hypot(wx, wy))
        ux, uy = wx / length, wy / length
        nx, ny = -uy, ux
        if nx * hint_x + ny * hint_y < 0:
            nx, ny = -nx, -ny
        hopper_walls.append(((x1, y1), (x2, y2), (ux, uy), (nx, ny), length))

    wedge_tri = (
        (cx, 326.0),
        (cx + 42.0, 376.0),
        (cx - 42.0, 376.0),
    )

    casings = [
        [
            (130, 75),
            (114, 75),
            (cx - gate_half_width - 16, throat_y),
            (cx - gate_half_width, throat_y),
        ],
        [
            (width - 130, 75),
            (width - 114, 75),
            (cx + gate_half_width + 16, throat_y),
            (cx + gate_half_width, throat_y),
        ],
        [(145, 392), (129, 392), (cx - 80, 545), (cx - 64, 545)],
        [(width - 145, 392), (width - 129, 392), (cx + 80, 545), (cx + 64, 545)],
    ]
    return hopper_walls, wedge_tri, casings


def resolve_wall_collisions(
    pos_x,
    pos_y,
    vel_x,
    vel_y,
    radius,
    stress,
    active,
    hopper_walls,
    wedge_tri,
    wall_thickness=3.0,
    capture_depth=36.0,
    restitution=0.38,
    friction=0.992,
):
    """Enforce one-sided chute walls and solid wedge; return boolean array of flat-supported particles."""
    supported = np.zeros(len(pos_x), dtype=bool)
    if not np.any(active):
        return supported

    act_idx = np.where(active)[0]
    px = pos_x[act_idx]
    py = pos_y[act_idx]
    vx = vel_x[act_idx]
    vy = vel_y[act_idx]
    rad = radius[act_idx]
    st = stress[act_idx]
    sup = np.zeros(len(act_idx), dtype=bool)

    a, b, c = wedge_tri
    wedge_edges = [(a, b), (b, c), (c, a)]

    # 1. Eject any particle inside the solid wedge interior
    inside_wedge = _point_in_triangle(px, py, a, b, c)
    if np.any(inside_wedge):
        idx_in = np.where(inside_wedge)[0]
        best_dist = np.full(len(idx_in), np.inf)
        best_px = px[idx_in].copy()
        best_py = py[idx_in].copy()

        for (x1, y1), (x2, y2) in wedge_edges:
            wx, wy = x2 - x1, y2 - y1
            seg_len = np.hypot(wx, wy)
            out_nx, out_ny = wy / seg_len, -wx / seg_len

            t = np.clip(
                ((px[idx_in] - x1) * wx + (py[idx_in] - y1) * wy) / (seg_len**2),
                0.0,
                1.0,
            )
            cx_seg = x1 + t * wx
            cy_seg = y1 + t * wy
            dist_to_edge = np.hypot(px[idx_in] - cx_seg, py[idx_in] - cy_seg)

            closer = dist_to_edge < best_dist
            best_dist[closer] = dist_to_edge[closer]
            target_r = rad[idx_in][closer] + wall_thickness
            best_px[closer] = cx_seg[closer] + out_nx * target_r
            best_py[closer] = cy_seg[closer] + out_ny * target_r

        px[idx_in] = best_px
        py[idx_in] = best_py
        vy[idx_in] = np.minimum(vy[idx_in], 0.0)
        sup[idx_in] = True

    # 2. Resolve solid wedge outer edges
    effective_r = rad + wall_thickness
    for (x1, y1), (x2, y2) in wedge_edges:
        wx, wy = x2 - x1, y2 - y1
        seg_len_sq = wx * wx + wy * wy
        t = np.clip(((px - x1) * wx + (py - y1) * wy) / seg_len_sq, 0.0, 1.0)
        dx = px - (x1 + t * wx)
        dy = py - (y1 + t * wy)
        dist = np.sqrt(dx * dx + dy * dy)

        hit = dist < effective_r
        if np.any(hit):
            safe_dist = np.where(dist[hit] < 1e-5, 1e-5, dist[hit])
            nx, ny = dx[hit] / safe_dist, dy[hit] / safe_dist
            overlap = effective_r[hit] - dist[hit]
            px[hit] += nx * overlap
            py[hit] += ny * overlap
            if ny.size > 0:
                sup[np.where(hit)[0][ny < -0.85]] = True

            vn = vx[hit] * nx + vy[hit] * ny
            approaching = vn < 0
            if np.any(approaching):
                idx = np.where(hit)[0][approaching]
                vn_app = vn[approaching]
                eff_rest = np.where(np.abs(vn_app) < 1.4, 0.0, restitution)
                eff_fric = np.where(np.abs(vn_app) < 1.4, 0.985, friction)
                vn_x, vn_y = vn_app * nx[approaching], vn_app * ny[approaching]
                vx[idx] = (vx[idx] - vn_x) * eff_fric - vn_x * eff_rest
                vy[idx] = (vy[idx] - vn_y) * eff_fric - vn_y * eff_rest
                st[idx] = np.clip(
                    st[idx] + np.maximum(0.0, np.abs(vn_app) - 1.4) * 0.12, 0.0, 1.0
                )

    # 3. One-sided signed-distance barrier for hopper, chute, and shutoff valve walls
    for (x1, y1), (x2, y2), (ux, uy), (nx, ny), seg_len in hopper_walls:
        rx = px - x1
        ry = py - y1

        along = rx * ux + ry * uy
        signed_dist = rx * nx + ry * ny

        within_span = (along >= -rad) & (along <= seg_len + rad)
        penetrating = (
            within_span & (signed_dist > -capture_depth) & (signed_dist < effective_r)
        )
        if not np.any(penetrating):
            continue

        penetration = effective_r[penetrating] - signed_dist[penetrating]
        px[penetrating] += nx * penetration
        py[penetrating] += ny * penetration
        if ny < -0.85:
            sup[penetrating] = True

        vn = vx[penetrating] * nx + vy[penetrating] * ny
        approaching = vn < 0
        if np.any(approaching):
            idx = np.where(penetrating)[0][approaching]
            vn_app = vn[approaching]
            eff_rest = np.where(np.abs(vn_app) < 1.4, 0.0, restitution)
            eff_fric = np.where(np.abs(vn_app) < 1.4, 0.985, friction)
            vn_x, vn_y = vn_app * nx, vn_app * ny
            vx[idx] = (vx[idx] - vn_x) * eff_fric - vn_x * eff_rest
            vy[idx] = (vy[idx] - vn_y) * eff_fric - vn_y * eff_rest
            st[idx] = np.clip(
                st[idx] + np.maximum(0.0, np.abs(vn_app) - 1.4) * 0.12, 0.0, 1.0
            )

    pos_x[act_idx] = px
    pos_y[act_idx] = py
    vel_x[act_idx] = vx
    vel_y[act_idx] = vy
    stress[act_idx] = st
    supported[act_idx] = sup
    return supported


def draw_engineering_grid(surface, width, height):
    """Render a subtle dark CAD grid and central symmetry axis."""
    surface.fill((11, 14, 20))
    grid_color = (19, 24, 34)
    for x in range(0, width, 40):
        pygame.draw.line(surface, grid_color, (x, 0), (x, height), 1)
    for y in range(0, height, 40):
        pygame.draw.line(surface, grid_color, (0, y), (width, y), 1)
    cx = width // 2
    for y in range(60, height - 20, 16):
        pygame.draw.line(surface, (28, 36, 50), (cx, y), (cx, y + 8), 1)


def main():
    pygame.init()
    WIDTH, HEIGHT = 900, 620
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(
        "Graph-to-Physics: Granular Hopper & Chute Digital Twin (GINEConv)"
    )
    clock = pygame.time.Clock()

    font_sm = pygame.font.SysFont("monospace", 12)
    font_md = pygame.font.SysFont("monospace", 13)
    font_bold = pygame.font.SysFont("monospace", 13, bold=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhysicsGNN().to(device)
    model.load_state_dict(
        torch.load("models/physics_brain.pth", map_location=device, weights_only=True)
    )
    model.eval()

    # Simulation parameters
    max_balls = 320
    particle_radius = 6.5
    gravity = 0.32
    contact_damping = 0.96
    gate_half_width = 48.0
    flow_rate = 38.0
    flow_active = True

    radius = np.full(max_balls, particle_radius, dtype=np.float32)
    mass = radius**2
    pos_x = np.zeros(max_balls, dtype=np.float32)
    pos_y = np.full(max_balls, -100.0, dtype=np.float32)
    vel_x = np.zeros(max_balls, dtype=np.float32)
    vel_y = np.zeros(max_balls, dtype=np.float32)
    stress = np.zeros(max_balls, dtype=np.float32)
    sleep_frames = np.zeros(max_balls, dtype=np.int32)
    active = np.zeros(max_balls, dtype=bool)

    initial_count = 110
    active[:initial_count] = True
    pos_x[:initial_count] = np.random.uniform(250, WIDTH - 250, initial_count)
    pos_y[:initial_count] = np.random.uniform(75, 230, initial_count)
    vel_x[:initial_count] = np.random.uniform(-0.5, 0.5, initial_count)
    vel_y[:initial_count] = np.random.uniform(0.5, 2.0, initial_count)

    spawn_accumulator = 0.0
    discharge_timestamps = []
    total_discharged = 0
    gnn_ms = 0.0
    running = True

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        now = time.perf_counter()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    flow_active = not flow_active
                    sleep_frames.fill(0)
                elif event.key == pygame.K_UP:
                    gate_half_width = min(110.0, gate_half_width + 6.0)
                    sleep_frames.fill(0)
                elif event.key == pygame.K_DOWN:
                    gate_half_width = max(24.0, gate_half_width - 6.0)
                    sleep_frames.fill(0)
                elif event.key == pygame.K_RIGHT:
                    flow_rate = min(90.0, flow_rate + 5.0)
                elif event.key == pygame.K_LEFT:
                    flow_rate = max(5.0, flow_rate - 5.0)
                elif event.key in (
                    pygame.K_EQUALS,
                    pygame.K_PLUS,
                    pygame.K_RIGHTBRACKET,
                ):
                    particle_radius = min(10.5, round(particle_radius + 0.5, 1))
                    radius.fill(particle_radius)
                    mass.fill(particle_radius**2)
                    sleep_frames.fill(0)
                elif event.key in (pygame.K_MINUS, pygame.K_LEFTBRACKET):
                    particle_radius = max(4.5, round(particle_radius - 0.5, 1))
                    radius.fill(particle_radius)
                    mass.fill(particle_radius**2)
                    sleep_frames.fill(0)
                elif event.key == pygame.K_r:
                    active.fill(False)
                    active[:initial_count] = True
                    pos_x[:initial_count] = np.random.uniform(
                        250, WIDTH - 250, initial_count
                    )
                    pos_y[:initial_count] = np.random.uniform(75, 230, initial_count)
                    vel_x[:initial_count] = np.random.uniform(-0.5, 0.5, initial_count)
                    vel_y[:initial_count] = np.random.uniform(0.5, 2.0, initial_count)
                    stress.fill(0.0)
                    sleep_frames.fill(0)
                    total_discharged = 0
                    discharge_timestamps.clear()
                    flow_active = True

        hopper_walls, wedge_tri, casings = build_chute_geometry(
            WIDTH, gate_half_width, not flow_active
        )

        # 1. Spawn new particles from overhead feeder
        if flow_active:
            spawn_accumulator += flow_rate * dt
            to_spawn = int(spawn_accumulator)
            if to_spawn > 0:
                inactive_indices = np.where(~active)[0]
                actual_spawn = min(to_spawn, len(inactive_indices))
                if actual_spawn > 0:
                    chosen = inactive_indices[:actual_spawn]
                    active[chosen] = True
                    offsets = (
                        np.linspace(-110, 110, actual_spawn)
                        if actual_spawn > 1
                        else np.array([0.0])
                    )
                    np.random.shuffle(offsets)
                    pos_x[chosen] = (
                        (WIDTH / 2.0)
                        + offsets
                        + np.random.uniform(-12, 12, actual_spawn)
                    )
                    pos_y[chosen] = np.random.uniform(42.0, 62.0, actual_spawn)
                    vel_x[chosen] = np.random.uniform(-0.4, 0.4, actual_spawn)
                    vel_y[chosen] = np.random.uniform(1.2, 2.4, actual_spawn)
                    stress[chosen] = 0.0
                    sleep_frames[chosen] = 0
                spawn_accumulator -= to_spawn
        else:
            spawn_accumulator = 0.0

        # 2. Pure ballistic gravity integration on awake active particles
        awake = active & (sleep_frames < 6)
        vel_y[awake] += gravity
        pos_x[awake] += vel_x[awake]
        pos_y[awake] += vel_y[awake]
        stress[active] *= 0.92

        # 3. Deactivate particles exiting bottom discharge chute
        exited = active & (pos_y > HEIGHT + 12)
        exit_count = int(np.sum(exited))
        if exit_count > 0:
            active[exited] = False
            sleep_frames[exited] = 0
            pos_y[exited] = -100.0
            vel_x[exited] = 0.0
            vel_y[exited] = 0.0
            total_discharged += exit_count
            discharge_timestamps.extend([now] * exit_count)

        pos_x[active] = np.clip(pos_x[active], particle_radius, WIDTH - particle_radius)

        # 4. Broad-phase cKDTree + mass-proportional penetration resolution
        act_indices = np.where(active)[0]
        valid_sources, valid_targets = [], []
        max_closing_speed = np.zeros(max_balls, dtype=np.float32)
        contact_count = np.zeros(max_balls, dtype=np.int32)

        if len(act_indices) > 1:
            points = np.column_stack((pos_x[act_indices], pos_y[act_indices]))
            tree = scipy.spatial.cKDTree(points)
            close_pairs = tree.query_pairs(r=particle_radius * 2.05)

            for local_i, local_j in close_pairs:
                i = act_indices[local_i]
                j = act_indices[local_j]

                dist_x = pos_x[j] - pos_x[i]
                dist_y = pos_y[j] - pos_y[i]
                dist = np.sqrt(dist_x * dist_x + dist_y * dist_y)
                if dist < 1e-5:
                    dist = 1e-5

                min_dist = radius[i] + radius[j]
                if dist >= min_dist:
                    continue

                overlap = min_dist - dist
                nx = dist_x / dist
                ny = dist_y / dist
                total_mass = mass[i] + mass[j]

                # Only displace awake particles so settled stacks stay locked
                w_i = 0.0 if sleep_frames[i] >= 6 else (mass[j] / total_mass)
                w_j = 0.0 if sleep_frames[j] >= 6 else (mass[i] / total_mass)
                w_sum = w_i + w_j
                if w_sum > 0:
                    pos_x[i] -= overlap * (w_i / w_sum) * nx
                    pos_y[i] -= overlap * (w_i / w_sum) * ny
                    pos_x[j] += overlap * (w_j / w_sum) * nx
                    pos_y[j] += overlap * (w_j / w_sum) * ny

                dvx = vel_x[j] - vel_x[i]
                dvy = vel_y[j] - vel_y[i]
                rel_vn = dvx * nx + dvy * ny

                closing_spd = max(0.0, -rel_vn)
                if closing_spd > max_closing_speed[i]:
                    max_closing_speed[i] = closing_spd
                if closing_spd > max_closing_speed[j]:
                    max_closing_speed[j] = closing_spd
                contact_count[i] += 1
                contact_count[j] += 1

                if rel_vn > 0:
                    continue

                # Wake sleeping particles if struck by a fast-moving impactor
                if abs(rel_vn) > 1.2:
                    sleep_frames[i] = 0
                    sleep_frames[j] = 0

                valid_sources.extend([i, j])
                valid_targets.extend([j, i])

        # 5. GINEConv Neural Impulse Inference with closing-speed attenuation
        t0 = time.perf_counter()
        if len(valid_sources) > 0:
            edge_index_np = np.array([valid_sources, valid_targets], dtype=np.int64)
            src = edge_index_np[0]
            tgt = edge_index_np[1]

            rel_x = pos_x[tgt] - pos_x[src]
            rel_y = pos_y[tgt] - pos_y[src]
            dist_edge = np.sqrt(rel_x * rel_x + rel_y * rel_y) + 1e-5
            radii_sum = radius[src] + radius[tgt]

            edge_attr_np = np.column_stack((rel_x, rel_y, dist_edge, radii_sum))
            input_features = np.column_stack((vel_x, vel_y, mass, radius))

            x_tensor = torch.tensor(input_features, dtype=torch.float32, device=device)
            edge_tensor = torch.tensor(edge_index_np, dtype=torch.long, device=device)
            edge_attr_tensor = torch.tensor(
                edge_attr_np, dtype=torch.float32, device=device
            )

            with torch.no_grad():
                pred_delta_v = model(x_tensor, edge_tensor, edge_attr_tensor)
                numpy_delta_v = pred_delta_v.cpu().numpy()

            active_nodes = np.unique(valid_sources)
            awake_nodes = active_nodes[sleep_frames[active_nodes] < 6]
            if len(awake_nodes) > 0:
                dvx_pred = numpy_delta_v[awake_nodes, 0]
                dvy_pred = numpy_delta_v[awake_nodes, 1]

                closing_nodes = max_closing_speed[awake_nodes]
                # Ramp GNN elastic rebound from 0.0 (resting contact) to 0.90 (true collision)
                inelastic_scale = np.clip((closing_nodes - 0.55) / 1.45, 0.0, 0.90)

                vel_x[awake_nodes] = (
                    vel_x[awake_nodes] + dvx_pred * inelastic_scale
                ) * contact_damping
                vel_y[awake_nodes] = (
                    vel_y[awake_nodes] + dvy_pred * inelastic_scale
                ) * contact_damping

                # Extra granular friction when a slow particle is wedged against 2+ neighbors
                wedged = awake_nodes[
                    (contact_count[awake_nodes] >= 2) & (closing_nodes < 0.8)
                ]
                vel_x[wedged] *= 0.78
                vel_y[wedged] *= 0.78

                impulse_mag = np.sqrt(dvx_pred**2 + dvy_pred**2) * inelastic_scale
                stress[awake_nodes] = np.clip(
                    stress[awake_nodes] + np.maximum(0.0, impulse_mag - 0.6) * 0.18,
                    0.0,
                    1.0,
                )
        gnn_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Iterative wall + particle relaxation & downward-only support propagation
        supported = resolve_wall_collisions(
            pos_x, pos_y, vel_x, vel_y, radius, stress, active, hopper_walls, wedge_tri
        )
        for _ in range(3):
            act_indices = np.where(active)[0]
            if len(act_indices) > 1:
                points = np.column_stack((pos_x[act_indices], pos_y[act_indices]))
                tree = scipy.spatial.cKDTree(points)
                for local_i, local_j in tree.query_pairs(r=particle_radius * 2.02):
                    i = act_indices[local_i]
                    j = act_indices[local_j]
                    dx, dy = pos_x[j] - pos_x[i], pos_y[j] - pos_y[i]
                    dist = np.hypot(dx, dy)
                    min_dist = radius[i] + radius[j]
                    if 1e-5 < dist <= min_dist + 0.3:
                        if supported[j] and (pos_y[j] - pos_y[i]) > 0.35 * min_dist:
                            supported[i] = True
                        if supported[i] and (pos_y[i] - pos_y[j]) > 0.35 * min_dist:
                            supported[j] = True

                        if dist < min_dist:
                            overlap = (min_dist - dist) * 0.5
                            nx, ny = dx / dist, dy / dist
                            total_m = mass[i] + mass[j]
                            pos_x[i] -= overlap * (mass[j] / total_m) * nx
                            pos_y[i] -= overlap * (mass[j] / total_m) * ny
                            pos_x[j] += overlap * (mass[i] / total_m) * nx
                            pos_y[j] += overlap * (mass[i] / total_m) * ny
            supported |= resolve_wall_collisions(
                pos_x,
                pos_y,
                vel_x,
                vel_y,
                radius,
                stress,
                active,
                hopper_walls,
                wedge_tri,
            )

        # 7. Put supported, slow-moving particles to sleep (free-fall and slope slides stay active)
        speeds = np.hypot(vel_x, vel_y)
        can_sleep = active & supported & (speeds < 0.55)
        sleep_frames[can_sleep] += 1
        sleep_frames[~can_sleep] = 0

        settled = active & (sleep_frames >= 6)
        vel_x[settled] = 0.0
        vel_y[settled] = 0.0
        stress[settled] *= 0.85

        # 8. Telemetry & Clog Detection
        discharge_timestamps = [ts for ts in discharge_timestamps if now - ts <= 3.0]
        throughput = len(discharge_timestamps) / 3.0

        in_hopper = active & (pos_y > 80) & (pos_y < 285)
        hopper_count = int(np.sum(in_hopper))
        avg_hopper_speed = (
            float(np.mean(np.hypot(vel_x[in_hopper], vel_y[in_hopper])))
            if hopper_count > 0
            else 0.0
        )
        is_clogged = (
            flow_active
            and hopper_count > 40
            and avg_hopper_speed < 0.35
            and throughput < 2.0
        )

        # 9. Render Scene
        draw_engineering_grid(screen, WIDTH, HEIGHT)

        cx = WIDTH // 2
        pygame.draw.rect(screen, (26, 33, 46), (cx - 135, 18, 270, 22), border_radius=3)
        pygame.draw.rect(
            screen, (71, 85, 105), (cx - 135, 18, 270, 22), 2, border_radius=3
        )
        feeder_label = font_sm.render("INTAKE FEEDER", True, (148, 163, 184))
        screen.blit(feeder_label, (cx - feeder_label.get_width() // 2, 22))

        for poly in casings:
            pygame.draw.polygon(screen, (28, 36, 50), poly)
            pygame.draw.polygon(screen, (64, 78, 102), poly, 1)

        for p1, p2, _, _, _ in hopper_walls[:4]:
            pygame.draw.line(screen, (180, 194, 214), p1, p2, 4)

        valve_y = 285
        if not flow_active:
            pygame.draw.rect(
                screen,
                (220, 38, 38),
                (
                    int(cx - gate_half_width - 6),
                    valve_y - 3,
                    int(gate_half_width * 2 + 12),
                    7,
                ),
                border_radius=2,
            )
        else:
            pygame.draw.rect(
                screen,
                (16, 185, 129),
                (int(cx - gate_half_width - 24), valve_y - 3, 18, 7),
                border_radius=2,
            )
            pygame.draw.rect(
                screen,
                (16, 185, 129),
                (int(cx + gate_half_width + 6), valve_y - 3, 18, 7),
                border_radius=2,
            )

        pygame.draw.polygon(screen, (30, 41, 59), wedge_tri)
        pygame.draw.polygon(screen, (180, 194, 214), wedge_tri, 3)

        r_int = max(2, int(round(particle_radius)))
        hl_offset = max(1, r_int // 3)
        hl_radius = max(1, r_int // 3)
        for i in act_indices:
            px_i, py_i = int(pos_x[i]), int(pos_y[i])
            fill_col = stress_to_color(stress[i])
            pygame.draw.circle(screen, fill_col, (px_i, py_i), r_int)
            pygame.draw.circle(screen, (9, 12, 18), (px_i, py_i), r_int, 1)
            if r_int >= 5:
                pygame.draw.circle(
                    screen,
                    (240, 249, 255),
                    (px_i - hl_offset, py_i - hl_offset),
                    hl_radius,
                )

        panel_rect = pygame.Rect(14, 14, 268, 178)
        pygame.draw.rect(screen, (17, 22, 32), panel_rect, border_radius=6)
        pygame.draw.rect(screen, (45, 55, 72), panel_rect, 1, border_radius=6)

        status_color = (16, 185, 129) if flow_active else (239, 68, 68)
        status_text = "FLOW: ACTIVE [SPACE]" if flow_active else "FLOW: STOPPED [SPACE]"
        pygame.draw.circle(screen, status_color, (28, 30), 5)
        screen.blit(font_bold.render(status_text, True, status_color), (40, 23))

        telemetry_lines = [
            f"FPS: {clock.get_fps():4.1f} | GNN: {gnn_ms:4.2f} ms",
            f"Active Particles: {len(act_indices)}/{max_balls}",
            f"Feed Rate:  {flow_rate:4.0f} /s  [L/R]",
            f"Ball Size:  {particle_radius:4.1f} px [-/+]",
            f"Gate Width: {gate_half_width * 2:4.0f} px [U/D]",
            f"Throughput: {throughput:4.1f} /s (Out: {total_discharged})",
        ]
        for idx, line in enumerate(telemetry_lines):
            screen.blit(
                font_md.render(line, True, (203, 213, 225)), (24, 48 + idx * 20)
            )

        legend_rect = pygame.Rect(WIDTH - 224, 14, 210, 62)
        pygame.draw.rect(screen, (17, 22, 32), legend_rect, border_radius=6)
        pygame.draw.rect(screen, (45, 55, 72), legend_rect, 1, border_radius=6)
        screen.blit(
            font_sm.render("CONTACT IMPULSE STRESS", True, (148, 163, 184)),
            (WIDTH - 212, 22),
        )

        bar_x, bar_y, bar_w, bar_h = WIDTH - 212, 42, 186, 10
        for bx in range(bar_w):
            pygame.draw.line(
                screen,
                stress_to_color(bx / bar_w),
                (bar_x + bx, bar_y),
                (bar_x + bx, bar_y + bar_h),
            )
        pygame.draw.rect(screen, (71, 85, 105), (bar_x, bar_y, bar_w, bar_h), 1)
        screen.blit(font_sm.render("LOW", True, (148, 163, 184)), (bar_x, 55))
        screen.blit(
            font_sm.render("HIGH", True, (148, 163, 184)), (bar_x + bar_w - 28, 55)
        )

        if is_clogged:
            banner = pygame.Rect(cx - 255, HEIGHT - 40, 510, 28)
            pygame.draw.rect(screen, (69, 10, 10), banner, border_radius=4)
            pygame.draw.rect(screen, (239, 68, 68), banner, 1, border_radius=4)
            warn = font_bold.render(
                "ARCHING / CLOG DETECTED — PRESS [UP] TO WIDEN GATE",
                True,
                (254, 202, 202),
            )
            screen.blit(warn, (cx - warn.get_width() // 2, HEIGHT - 33))
        else:
            footer = font_sm.render(
                "[SPACE] Stop/Start Flow  |  [LEFT/RIGHT] Flow Rate  |  [-/+] Ball Size  |  [UP/DOWN] Gate  |  [R] Reset",
                True,
                (100, 116, 139),
            )
            screen.blit(footer, (cx - footer.get_width() // 2, HEIGHT - 24))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
