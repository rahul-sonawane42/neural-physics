from collections import deque
import time
import pygame
import numpy as np
import scipy.spatial
import torch
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINEConv

try:
    from pygame._sdl2.video import Window as SDL2Window
except ImportError:
    SDL2Window = None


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


def speed_to_color(speed, impulse_glow):
    """Blend velocity palette (Teal -> Blue -> Violet) with collision flash."""
    s = float(np.clip(speed / 11.0, 0.0, 1.0))
    g_boost = float(np.clip(impulse_glow, 0.0, 1.0))

    r = int(28 + s * 110 + g_boost * 117)
    g = int(195 - s * 85 + g_boost * 55)
    b = int(235 - s * 15)
    return (min(255, r), min(255, g), min(255, b))


def draw_arena(surface, width, arena_top, arena_bottom):
    """Render the simulation grid strictly inside the unobstructed arena bounds."""
    surface.fill((10, 13, 19))
    grid_color = (18, 23, 33)
    for x in range(0, width, 40):
        pygame.draw.line(surface, grid_color, (x, arena_top), (x, arena_bottom), 1)
    for y in range(arena_top, arena_bottom, 40):
        pygame.draw.line(surface, grid_color, (0, y), (width, y), 1)
    pygame.draw.rect(
        surface, (42, 52, 70), (1, arena_top, width - 2, arena_bottom - arena_top), 2
    )


def draw_metric_card(
    surface, rect, label, value, font_label, font_val, value_color=(241, 245, 249)
):
    """Draw a compact top-ribbon telemetry card."""
    pygame.draw.rect(surface, (18, 24, 35), rect, border_radius=6)
    pygame.draw.rect(surface, (40, 50, 68), rect, 1, border_radius=6)
    lbl_surf = font_label.render(label, True, (115, 132, 158))
    val_surf = font_val.render(value, True, value_color)
    surface.blit(lbl_surf, (rect.x + 10, rect.y + 6))
    surface.blit(val_surf, (rect.x + 10, rect.y + 21))


def draw_keycap_bar(surface, width, dock_top, dock_height, items, font_key, font_desc):
    """Render centered keycap badges and action labels in the bottom dock."""
    pygame.draw.rect(surface, (13, 17, 25), (0, dock_top, width, dock_height))
    pygame.draw.line(surface, (36, 45, 62), (0, dock_top), (width, dock_top), 1)

    rendered = []
    total_w = 0
    item_gap = 14
    for key_txt, desc_txt in items:
        k_surf = font_key.render(key_txt, True, (226, 232, 240))
        d_surf = font_desc.render(desc_txt, True, (135, 150, 173))
        cap_w = k_surf.get_width() + 10
        item_w = cap_w + 5 + d_surf.get_width()
        rendered.append((k_surf, d_surf, cap_w, item_w))
        total_w += item_w

    total_w += item_gap * (len(rendered) - 1)
    cur_x = max(10, (width - total_w) // 2)
    cap_h = 20
    cap_y = dock_top + (dock_height - cap_h) // 2

    for k_surf, d_surf, cap_w, item_w in rendered:
        cap_rect = pygame.Rect(cur_x, cap_y, cap_w, cap_h)
        pygame.draw.rect(surface, (25, 33, 47), cap_rect, border_radius=4)
        pygame.draw.rect(surface, (58, 72, 96), cap_rect, 1, border_radius=4)
        surface.blit(k_surf, (cur_x + 5, cap_y + (cap_h - k_surf.get_height()) // 2))
        surface.blit(
            d_surf, (cur_x + cap_w + 5, cap_y + (cap_h - d_surf.get_height()) // 2)
        )
        cur_x += item_w + item_gap


def main():
    pygame.init()
    WIDTH, HEIGHT = 960, 660
    ARENA_TOP = 56
    ARENA_BOTTOM = HEIGHT - 36

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(
        "Graph-to-Physics: Interactive Neural Collision Sandbox (GINEConv)"
    )
    clock = pygame.time.Clock()

    font_micro = pygame.font.SysFont("monospace", 10, bold=True)
    font_key = pygame.font.SysFont("monospace", 11, bold=True)
    font_desc = pygame.font.SysFont("monospace", 11)
    font_val = pygame.font.SysFont("monospace", 13, bold=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhysicsGNN().to(device)
    model.load_state_dict(
        torch.load("models/physics_brain.pth", map_location=device, weights_only=True)
    )
    model.eval()

    sdl_win = SDL2Window.from_display_module() if SDL2Window is not None else None
    last_win_pos = (
        np.array(sdl_win.position, dtype=np.float32)
        if sdl_win is not None
        else np.zeros(2, dtype=np.float32)
    )
    last_win_vel = np.zeros(2, dtype=np.float32)
    shake_intensity = 0.0
    manual_shake_timer = 0.0

    # Simulation state
    max_balls = 260
    num_balls = 140
    size_scale = 1.0
    variable_mass = True
    gravity_on = False
    gravity_g = 0.65
    vortex_repel = False

    def init_particles(count, scale, var_mass):
        if var_mass:
            base_r = np.random.uniform(4.5, 11.5, max_balls).astype(np.float32)
        else:
            base_r = np.full(max_balls, 7.5, dtype=np.float32)
        rad = base_r * scale
        m = rad**2
        px = np.random.uniform(40, WIDTH - 40, max_balls).astype(np.float32)
        py = np.random.uniform(ARENA_TOP + 30, ARENA_BOTTOM - 30, max_balls).astype(
            np.float32
        )
        vx = np.random.uniform(-3.2, 3.2, max_balls).astype(np.float32)
        vy = np.random.uniform(-3.2, 3.2, max_balls).astype(np.float32)
        glow = np.zeros(max_balls, dtype=np.float32)
        sleep = np.zeros(max_balls, dtype=np.int32)
        sup = np.zeros(max_balls, dtype=bool)
        act = np.zeros(max_balls, dtype=bool)
        act[:count] = True
        return base_r, rad, m, px, py, vx, vy, glow, sleep, sup, act

    (
        base_radius,
        radius,
        mass,
        pos_x,
        pos_y,
        vel_x,
        vel_y,
        glow,
        sleep_frames,
        supported_prev,
        active,
    ) = init_particles(num_balls, size_scale, variable_mass)

    ke_history = deque(maxlen=64)
    grabbed_idx = -1
    slingshot_start = None
    gnn_ms = 0.0
    running = True

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        # 1. Detect OS window movement for inertial shake forces
        win_accel = np.zeros(2, dtype=np.float32)
        win_moved_event = False
        new_win_pos = last_win_pos.copy()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.WINDOWMOVED:
                new_win_pos = np.array([event.x, event.y], dtype=np.float32)
                win_moved_event = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_g:
                    gravity_on = not gravity_on
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                    if not gravity_on:
                        act_i = np.where(active)[0]
                        vel_y[act_i] -= np.random.uniform(1.5, 3.5, len(act_i))
                        vel_x[act_i] += np.random.uniform(-1.8, 1.8, len(act_i))
                elif event.key == pygame.K_m:
                    variable_mass = not variable_mass
                    if variable_mass:
                        base_radius = np.random.uniform(4.5, 11.5, max_balls).astype(
                            np.float32
                        )
                    else:
                        base_radius.fill(7.5)
                    radius = base_radius * size_scale
                    mass = radius**2
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                elif event.key in (
                    pygame.K_EQUALS,
                    pygame.K_PLUS,
                    pygame.K_RIGHTBRACKET,
                ):
                    size_scale = min(1.6, round(size_scale + 0.1, 1))
                    radius = base_radius * size_scale
                    mass = radius**2
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                elif event.key in (pygame.K_MINUS, pygame.K_LEFTBRACKET):
                    size_scale = max(0.5, round(size_scale - 0.1, 1))
                    radius = base_radius * size_scale
                    mass = radius**2
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                elif event.key == pygame.K_v:
                    vortex_repel = not vortex_repel
                elif event.key == pygame.K_w:
                    manual_shake_timer = 0.35
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                elif event.key == pygame.K_c:
                    active.fill(False)
                    sleep_frames.fill(0)
                    supported_prev.fill(False)
                    ke_history.clear()
                    grabbed_idx = -1
                elif event.key == pygame.K_r:
                    (
                        base_radius,
                        radius,
                        mass,
                        pos_x,
                        pos_y,
                        vel_x,
                        vel_y,
                        glow,
                        sleep_frames,
                        supported_prev,
                        active,
                    ) = init_particles(num_balls, size_scale, variable_mass)
                    ke_history.clear()
                    grabbed_idx = -1
                    slingshot_start = None
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if event.button == 1 and ARENA_TOP <= my <= ARENA_BOTTOM:
                    act_i = np.where(active)[0]
                    if len(act_i) > 0:
                        dists = np.hypot(pos_x[act_i] - mx, pos_y[act_i] - my)
                        nearest = int(np.argmin(dists))
                        if dists[nearest] <= radius[act_i[nearest]] + 10.0:
                            grabbed_idx = int(act_i[nearest])
                            sleep_frames[grabbed_idx] = 0
                            supported_prev[grabbed_idx] = False
                        else:
                            slingshot_start = (mx, my)
                    else:
                        slingshot_start = (mx, my)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    if grabbed_idx != -1:
                        grabbed_idx = -1
                    elif slingshot_start is not None:
                        mx, my = event.pos
                        inactive_i = np.where(~active)[0]
                        if len(inactive_i) > 0:
                            idx = int(inactive_i[0])
                            r_new = float(radius[idx])
                            active[idx] = True
                            pos_x[idx] = float(
                                np.clip(
                                    slingshot_start[0], r_new + 2, WIDTH - r_new - 2
                                )
                            )
                            pos_y[idx] = float(
                                np.clip(
                                    slingshot_start[1],
                                    ARENA_TOP + r_new + 2,
                                    ARENA_BOTTOM - r_new - 2,
                                )
                            )
                            vel_x[idx] = np.clip(
                                (slingshot_start[0] - mx) * 0.08, -14.0, 14.0
                            )
                            vel_y[idx] = np.clip(
                                (slingshot_start[1] - my) * 0.08, -14.0, 14.0
                            )
                            glow[idx] = 1.0
                            sleep_frames[idx] = 0
                            supported_prev[idx] = False
                        slingshot_start = None

        if sdl_win is not None and not win_moved_event:
            new_win_pos = np.array(sdl_win.position, dtype=np.float32)

        win_vel = new_win_pos - last_win_pos
        win_accel = win_vel - last_win_vel
        last_win_pos = new_win_pos
        last_win_vel = win_vel

        if manual_shake_timer > 0.0:
            manual_shake_timer -= dt
            win_accel += np.array(
                [
                    np.sin(time.perf_counter() * 55.0) * 24.0,
                    np.cos(time.perf_counter() * 48.0) * 18.0,
                ],
                dtype=np.float32,
            )

        accel_mag = float(np.hypot(win_accel[0], win_accel[1]))
        if accel_mag > 1.5:
            shake_intensity = min(1.0, accel_mag / 25.0)
            sleep_frames.fill(0)
            supported_prev.fill(False)
            vel_x[active] -= np.clip(win_accel[0] * 0.26, -8.0, 8.0)
            vel_y[active] -= np.clip(win_accel[1] * 0.26, -8.0, 8.0)
        else:
            shake_intensity *= 0.90

        # 2. Mouse grab & right-click radial vortex
        mouse_buttons = pygame.mouse.get_pressed()
        mx, my = pygame.mouse.get_pos()
        clamped_my = float(np.clip(my, ARENA_TOP + 6, ARENA_BOTTOM - 6))

        if grabbed_idx != -1 and active[grabbed_idx]:
            sleep_frames[grabbed_idx] = 0
            supported_prev[grabbed_idx] = False
            vel_x[grabbed_idx] = (mx - pos_x[grabbed_idx]) * 0.35
            vel_y[grabbed_idx] = (clamped_my - pos_y[grabbed_idx]) * 0.35
            glow[grabbed_idx] = 1.0

        if mouse_buttons[2] and ARENA_TOP <= my <= ARENA_BOTTOM:
            sleep_frames.fill(0)
            supported_prev.fill(False)
            act_i = np.where(active)[0]
            dx = mx - pos_x[act_i]
            dy = my - pos_y[act_i]
            dist = np.hypot(dx, dy) + 1e-4
            in_range = dist < 240.0
            if np.any(in_range):
                sign = -1.0 if vortex_repel else 1.0
                strength = sign * (1.0 - dist[in_range] / 240.0) * 1.15
                vel_x[act_i[in_range]] += (dx[in_range] / dist[in_range]) * strength
                vel_y[act_i[in_range]] += (dy[in_range] / dist[in_range]) * strength

        # 3. Record pre-step positions & integrate motion
        prev_x = pos_x.copy()
        prev_y = pos_y.copy()
        is_sleeping = active & gravity_on & (sleep_frames >= 5)
        awake = active & (~is_sleeping)

        if gravity_on:
            vel_y[awake] += gravity_g
        pos_x[awake] += vel_x[awake]
        pos_y[awake] += vel_y[awake]
        glow[active] *= 0.91

        wall_rest = 0.55 if gravity_on else 1.0
        wall_fric = 0.92 if gravity_on else 1.0
        constrained = np.zeros(max_balls, dtype=bool)

        hit_left = awake & (pos_x < radius)
        pos_x[hit_left] = radius[hit_left]
        vel_x[hit_left] = np.abs(vel_x[hit_left]) * wall_rest
        constrained |= hit_left

        hit_right = awake & (pos_x > WIDTH - radius)
        pos_x[hit_right] = WIDTH - radius[hit_right]
        vel_x[hit_right] = -np.abs(vel_x[hit_right]) * wall_rest
        constrained |= hit_right

        hit_top = awake & (pos_y < ARENA_TOP + radius)
        pos_y[hit_top] = ARENA_TOP + radius[hit_top]
        vel_y[hit_top] = np.abs(vel_y[hit_top]) * wall_rest
        constrained |= hit_top

        hit_bot = awake & (pos_y > ARENA_BOTTOM - radius)
        pos_y[hit_bot] = ARENA_BOTTOM - radius[hit_bot]
        if gravity_on:
            low_bounce = hit_bot & (np.abs(vel_y) < 2.2)
            vel_y[hit_bot] = -np.abs(vel_y[hit_bot]) * wall_rest
            vel_y[low_bounce] = 0.0
            vel_x[hit_bot] *= wall_fric
        else:
            vel_y[hit_bot] = -np.abs(vel_y[hit_bot])
        constrained |= hit_bot

        # 4. Vectorized broad-phase cKDTree + collision graph construction
        act_indices = np.where(active)[0]
        edge_index_np = None

        if len(act_indices) > 1:
            max_r = float(np.max(radius[act_indices]))
            points = np.column_stack((pos_x[act_indices], pos_y[act_indices]))
            tree = scipy.spatial.cKDTree(points)
            pairs = tree.query_pairs(r=max_r * 2.04, output_type="ndarray")

            if len(pairs) > 0:
                pi = act_indices[pairs[:, 0]]
                pj = act_indices[pairs[:, 1]]

                dx = pos_x[pj] - pos_x[pi]
                dy = pos_y[pj] - pos_y[pi]
                dist = np.hypot(dx, dy)
                min_dist = radius[pi] + radius[pj]

                colliding = dist < min_dist
                if np.any(colliding):
                    c_pi = pi[colliding]
                    c_pj = pj[colliding]
                    c_dist = np.maximum(dist[colliding], 1e-5)
                    c_overlap = min_dist[colliding] - dist[colliding]
                    nx = dx[colliding] / c_dist
                    ny = dy[colliding] / c_dist

                    constrained[c_pi] = True
                    constrained[c_pj] = True

                    inv_mi = np.where(is_sleeping[c_pi], 0.0, 1.0 / mass[c_pi])
                    inv_mj = np.where(is_sleeping[c_pj], 0.0, 1.0 / mass[c_pj])
                    inv_sum = inv_mi + inv_mj
                    valid_sep = inv_sum > 0.0
                    if np.any(valid_sep):
                        v_pi = c_pi[valid_sep]
                        v_pj = c_pj[valid_sep]
                        corr_i = (
                            c_overlap[valid_sep]
                            * 0.55
                            * (inv_mi[valid_sep] / inv_sum[valid_sep])
                        )
                        corr_j = (
                            c_overlap[valid_sep]
                            * 0.55
                            * (inv_mj[valid_sep] / inv_sum[valid_sep])
                        )
                        np.add.at(pos_x, v_pi, -corr_i * nx[valid_sep])
                        np.add.at(pos_y, v_pi, -corr_i * ny[valid_sep])
                        np.add.at(pos_x, v_pj, corr_j * nx[valid_sep])
                        np.add.at(pos_y, v_pj, corr_j * ny[valid_sep])

                    rel_vn = (vel_x[c_pj] - vel_x[c_pi]) * nx + (
                        vel_y[c_pj] - vel_y[c_pi]
                    ) * ny
                    approaching = rel_vn < 0.0
                    if np.any(approaching):
                        a_pi = c_pi[approaching]
                        a_pj = c_pj[approaching]
                        closing_spd = -rel_vn[approaching]

                        wake = closing_spd > 2.5
                        if np.any(wake):
                            w_nodes = np.concatenate((a_pi[wake], a_pj[wake]))
                            sleep_frames[w_nodes] = 0
                            is_sleeping[w_nodes] = False
                            supported_prev[w_nodes] = False

                        if gravity_on:
                            gnn_mask = (
                                (~supported_prev[a_pi]) | (~supported_prev[a_pj])
                            ) & (closing_spd > 1.2)
                        else:
                            gnn_mask = np.ones(len(a_pi), dtype=bool)

                        if np.any(gnn_mask):
                            g_pi = a_pi[gnn_mask]
                            g_pj = a_pj[gnn_mask]
                            src_all = np.concatenate((g_pi, g_pj))
                            tgt_all = np.concatenate((g_pj, g_pi))
                            edge_index_np = np.vstack((src_all, tgt_all)).astype(
                                np.int64
                            )

        # 5. GINEConv Neural Impulse Inference
        t0 = time.perf_counter()
        gnn_updated = np.zeros(max_balls, dtype=bool)
        if edge_index_np is not None and edge_index_np.shape[1] > 0:
            src = edge_index_np[0]
            tgt = edge_index_np[1]

            rel_x = pos_x[tgt] - pos_x[src]
            rel_y = pos_y[tgt] - pos_y[src]
            dist_edge = np.hypot(rel_x, rel_y) + 1e-5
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

            active_nodes = np.unique(src)
            dvx_pred = numpy_delta_v[active_nodes, 0]
            dvy_pred = numpy_delta_v[active_nodes, 1]

            if gravity_on:
                scale = 0.72
                vel_x[active_nodes] = (vel_x[active_nodes] + dvx_pred * scale) * 0.94
                vel_y[active_nodes] = (vel_y[active_nodes] + dvy_pred * scale) * 0.94
                gnn_updated[active_nodes] = True
            else:
                vel_x[active_nodes] += dvx_pred
                vel_y[active_nodes] += dvy_pred

            impulse_mag = np.hypot(dvx_pred, dvy_pred)
            glow[active_nodes] = np.clip(
                glow[active_nodes] + impulse_mag * 0.18, 0.0, 1.0
            )
        gnn_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Vectorized PBD constraint relaxation + support-gated velocity sync when Gravity is ON
        if gravity_on:
            pairs = np.empty((0, 2), dtype=np.int64)
            if len(act_indices) > 1:
                max_r = float(np.max(radius[act_indices]))
                points = np.column_stack((pos_x[act_indices], pos_y[act_indices]))
                tree = scipy.spatial.cKDTree(points)
                pairs = tree.query_pairs(r=max_r * 2.08, output_type="ndarray")

                if len(pairs) > 0:
                    pi = act_indices[pairs[:, 0]]
                    pj = act_indices[pairs[:, 1]]
                    min_dist_all = radius[pi] + radius[pj]

                    for _ in range(5):
                        dx = pos_x[pj] - pos_x[pi]
                        dy = pos_y[pj] - pos_y[pi]
                        dist = np.hypot(dx, dy)
                        hit = (dist > 1e-5) & (dist < min_dist_all)
                        if np.any(hit):
                            h_pi = pi[hit]
                            h_pj = pj[hit]
                            h_dist = dist[hit]
                            overlap = (min_dist_all[hit] - h_dist) * 0.55
                            nx = dx[hit] / h_dist
                            ny = dy[hit] / h_dist

                            constrained[h_pi] = True
                            constrained[h_pj] = True

                            inv_mi = np.where(is_sleeping[h_pi], 0.0, 1.0 / mass[h_pi])
                            inv_mj = np.where(is_sleeping[h_pj], 0.0, 1.0 / mass[h_pj])
                            inv_sum = inv_mi + inv_mj
                            valid = inv_sum > 0.0
                            if np.any(valid):
                                v_pi = h_pi[valid]
                                v_pj = h_pj[valid]
                                corr_i = overlap[valid] * (
                                    inv_mi[valid] / inv_sum[valid]
                                )
                                corr_j = overlap[valid] * (
                                    inv_mj[valid] / inv_sum[valid]
                                )
                                np.add.at(pos_x, v_pi, -corr_i * nx[valid])
                                np.add.at(pos_y, v_pi, -corr_i * ny[valid])
                                np.add.at(pos_x, v_pj, corr_j * nx[valid])
                                np.add.at(pos_y, v_pj, corr_j * ny[valid])

                        l_hit = awake & (pos_x < radius)
                        pos_x[l_hit] = radius[l_hit]
                        r_hit = awake & (pos_x > WIDTH - radius)
                        pos_x[r_hit] = WIDTH - radius[r_hit]
                        t_hit = awake & (pos_y < ARENA_TOP + radius)
                        pos_y[t_hit] = ARENA_TOP + radius[t_hit]
                        b_hit = awake & (pos_y > ARENA_BOTTOM - radius)
                        pos_y[b_hit] = ARENA_BOTTOM - radius[b_hit]
                        constrained |= l_hit | r_hit | t_hit | b_hit

            supported = active & (pos_y >= ARENA_BOTTOM - radius - 2.5)
            if len(pairs) > 0:
                pi = act_indices[pairs[:, 0]]
                pj = act_indices[pairs[:, 1]]
                min_dist_all = radius[pi] + radius[pj]
                dist_all = np.hypot(pos_x[pj] - pos_x[pi], pos_y[pj] - pos_y[pi])
                touching = dist_all <= min_dist_all + 0.8
                up_ij = touching & ((pos_y[pj] - pos_y[pi]) > 0.12 * min_dist_all)
                up_ji = touching & ((pos_y[pi] - pos_y[pj]) > 0.12 * min_dist_all)
                for _ in range(8):
                    supported[pi[up_ij & supported[pj]]] = True
                    supported[pj[up_ji & supported[pi]]] = True

            supported_prev = supported.copy()

            net_dx = pos_x - prev_x
            net_dy = pos_y - prev_y
            sync_mask = (
                awake
                & supported
                & constrained
                & (~gnn_updated)
                & (vel_y >= -0.5)
                & (np.arange(max_balls) != grabbed_idx)
            )
            vel_x[sync_mask] = net_dx[sync_mask] * 0.80
            vel_y[sync_mask] = net_dy[sync_mask] * 0.80

            net_step = np.hypot(net_dx, net_dy)
            can_sleep = active & supported & (net_step < 0.35)
            sleep_frames[can_sleep] += 1
            sleep_frames[~can_sleep] = 0

            settled = active & (sleep_frames >= 5)
            vel_x[settled] = 0.0
            vel_y[settled] = 0.0
        else:
            sleep_frames.fill(0)
            supported_prev.fill(False)

        # 7. Compute live thermodynamic telemetry
        if len(act_indices) > 0:
            speeds_act = np.hypot(vel_x[act_indices], vel_y[act_indices])
            kinetic_energy = (
                float(np.sum(0.5 * mass[act_indices] * (speeds_act**2))) / 1000.0
            )
            momentum_mag = (
                float(
                    np.hypot(
                        np.sum(mass[act_indices] * vel_x[act_indices]),
                        np.sum(mass[act_indices] * vel_y[act_indices]),
                    )
                )
                / 100.0
            )
        else:
            kinetic_energy = 0.0
            momentum_mag = 0.0
        ke_history.append(kinetic_energy)

        # 8. Render Unobstructed Arena + Contextual Overlays
        draw_arena(screen, WIDTH, ARENA_TOP, ARENA_BOTTOM)

        # Vortex reticle & badge when holding Right-Click inside arena
        if mouse_buttons[2] and ARENA_TOP <= my <= ARENA_BOTTOM:
            v_col = (248, 113, 113) if vortex_repel else (56, 189, 248)
            for rad_ring in (60, 120, 180, 240):
                pygame.draw.circle(screen, v_col, (mx, my), rad_ring, 1)
            v_tag = font_micro.render(
                "REPEL FIELD" if vortex_repel else "ATTRACT FIELD", True, v_col
            )
            screen.blit(
                v_tag, (mx - v_tag.get_width() // 2, max(ARENA_TOP + 6, my - 24))
            )

        # Spring tether when dragging a ball
        if grabbed_idx != -1 and active[grabbed_idx]:
            pygame.draw.line(
                screen,
                (56, 189, 248),
                (int(pos_x[grabbed_idx]), int(pos_y[grabbed_idx])),
                (int(mx), int(clamped_my)),
                2,
            )

        # Slingshot aim vector & launch speed readout
        if slingshot_start is not None:
            sx, sy = slingshot_start
            pygame.draw.line(screen, (250, 204, 21), (sx, sy), (mx, my), 2)
            pygame.draw.circle(
                screen, (250, 204, 21), (sx, sy), int(7.5 * size_scale), 1
            )
            launch_spd = float(
                np.hypot(
                    np.clip((sx - mx) * 0.08, -14.0, 14.0),
                    np.clip((sy - my) * 0.08, -14.0, 14.0),
                )
            )
            spd_tag = font_micro.render(f"v = {launch_spd:.1f}", True, (250, 204, 21))
            screen.blit(spd_tag, (sx + 10, sy - 14))

        # Render Particles
        for i in act_indices:
            px_i, py_i = int(pos_x[i]), int(pos_y[i])
            r_i = max(2, int(round(radius[i])))
            spd = float(np.hypot(vel_x[i], vel_y[i]))
            col = speed_to_color(spd, glow[i])
            pygame.draw.circle(screen, col, (px_i, py_i), r_i)
            pygame.draw.circle(screen, (9, 12, 18), (px_i, py_i), r_i, 1)
            if r_i >= 5:
                hl = max(1, r_i // 3)
                pygame.draw.circle(screen, (240, 249, 255), (px_i - hl, py_i - hl), hl)

        # 9. Render Top Telemetry Ribbon (y = 0..56)
        pygame.draw.rect(screen, (13, 17, 25), (0, 0, WIDTH, ARENA_TOP))

        # Card 1: Physics Mode Pill
        c1 = pygame.Rect(12, 6, 178, 44)
        mode_col = (245, 158, 11) if gravity_on else (16, 185, 129)
        mode_bg = (36, 28, 18) if gravity_on else (15, 34, 30)
        pygame.draw.rect(screen, mode_bg, c1, border_radius=6)
        pygame.draw.rect(screen, mode_col, c1, 1, border_radius=6)
        pygame.draw.circle(screen, mode_col, (25, 21), 5)
        mode_title = "GRAVITY: ON" if gravity_on else "ZERO-G ELASTIC"
        screen.blit(font_val.render(mode_title, True, mode_col), (36, 13))
        screen.blit(
            font_micro.render("[G] TOGGLE PHYSICS", True, (148, 163, 184)), (36, 32)
        )

        # Card 2: Frame Rate & GNN Inference Latency
        c2 = pygame.Rect(198, 6, 146, 44)
        draw_metric_card(
            screen,
            c2,
            "ENGINE / GNN",
            f"{clock.get_fps():4.1f} FPS · {gnn_ms:3.1f}ms",
            font_micro,
            font_val,
        )

        # Card 3: Particle Count, Scale & Mass Mode
        c3 = pygame.Rect(352, 6, 176, 44)
        mass_tag = "VAR" if variable_mass else "UNI"
        draw_metric_card(
            screen,
            c3,
            "PARTICLES / SCALE",
            f"{len(act_indices)}/{max_balls} · {size_scale:.1f}x {mass_tag}",
            font_micro,
            font_val,
        )

        # Card 4: Kinetic Energy + Live Sparkline
        c4 = pygame.Rect(536, 6, 176, 44)
        draw_metric_card(
            screen,
            c4,
            "KINETIC ENERGY",
            f"{kinetic_energy:5.2f} kJ",
            font_micro,
            font_val,
            (56, 189, 248),
        )
        if len(ke_history) > 1:
            spark_x, spark_y, spark_w, spark_h = c4.x + 98, c4.y + 10, 68, 26
            max_ke = max(max(ke_history), 0.5)
            pts = []
            for idx_k, val_k in enumerate(ke_history):
                px_k = spark_x + int((idx_k / max(1, len(ke_history) - 1)) * spark_w)
                py_k = spark_y + spark_h - int((val_k / max_ke) * spark_h)
                pts.append((px_k, py_k))
            pygame.draw.lines(screen, (56, 189, 248), False, pts, 1)

        # Card 5: Total System Momentum
        c5 = pygame.Rect(720, 6, 112, 44)
        draw_metric_card(
            screen, c5, "MOMENTUM", f"{momentum_mag:4.1f} kN·s", font_micro, font_val
        )

        # Card 6: Shake Impulse Meter
        c6 = pygame.Rect(840, 6, 108, 44)
        shake_col = (250, 204, 21) if shake_intensity > 0.1 else (203, 213, 225)
        draw_metric_card(
            screen,
            c6,
            "SHAKE [W]",
            f"{shake_intensity * 100:3.0f}%",
            font_micro,
            font_val,
            shake_col,
        )
        bar_rect = pygame.Rect(c6.x + 54, c6.y + 25, 44, 6)
        pygame.draw.rect(screen, (30, 41, 59), bar_rect, border_radius=3)
        if shake_intensity > 0.01:
            fill_w = max(2, int(44 * shake_intensity))
            pygame.draw.rect(
                screen,
                (250, 204, 21),
                (bar_rect.x, bar_rect.y, fill_w, 6),
                border_radius=3,
            )

        # 10. Render Bottom Keycap Control Dock (y = 624..660)
        vortex_label = "Vortex(Repel)" if vortex_repel else "Vortex(Attract)"
        dock_items = [
            ("LMB", "Grab / Slingshot"),
            ("RMB", vortex_label),
            ("V", "Flip Field"),
            ("G", "Gravity"),
            ("-/+", "Size"),
            ("M", "Mass"),
            ("W", "Shake"),
            ("C", "Clear"),
            ("R", "Reset"),
        ]
        draw_keycap_bar(
            screen,
            WIDTH,
            ARENA_BOTTOM,
            HEIGHT - ARENA_BOTTOM,
            dock_items,
            font_key,
            font_desc,
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
