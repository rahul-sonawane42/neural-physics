import pygame
import numpy as np
import scipy.spatial
import torch
from torch_geometric.data import Data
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


pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI Newtonian Dynamics (GINEConv)")
clock = pygame.time.Clock()

model = PhysicsGNN().to("cuda")
model.load_state_dict(torch.load("models/physics_brain.pth", weights_only=True))
model.eval()

num_balls = 150
radius = np.random.uniform(3.0, 15.0, num_balls)
mass = radius**2
max_r = np.max(radius)

pos_x = np.random.rand(num_balls) * (WIDTH - max_r * 2) + max_r
pos_y = np.random.rand(num_balls) * (HEIGHT - max_r * 2) + max_r

vel_x = (np.random.rand(num_balls) - 0.5) * 6
vel_y = (np.random.rand(num_balls) - 0.5) * 6

running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    pos_x += vel_x
    pos_y += vel_y

    hit_left = pos_x <= radius
    hit_right = pos_x >= WIDTH - radius
    vel_x[hit_left] = np.abs(vel_x[hit_left])
    vel_x[hit_right] = -np.abs(vel_x[hit_right])

    hit_top = pos_y <= radius
    hit_bottom = pos_y >= HEIGHT - radius
    vel_y[hit_top] = np.abs(vel_y[hit_top])
    vel_y[hit_bottom] = -np.abs(vel_y[hit_bottom])

    np.clip(pos_x, radius, WIDTH - radius, out=pos_x)
    np.clip(pos_y, radius, HEIGHT - radius, out=pos_y)

    points = np.column_stack((pos_x, pos_y))
    tree = scipy.spatial.cKDTree(points)
    close_pairs = tree.query_pairs(r=max_r * 2)

    valid_sources, valid_targets = [], []
    if len(close_pairs) > 0:
        ball_i, ball_j = zip(*close_pairs)
        for i, j in zip(ball_i, ball_j):
            dist_x, dist_y = pos_x[j] - pos_x[i], pos_y[j] - pos_y[i]
            dist = np.sqrt(dist_x**2 + dist_y**2)
            if dist == 0:
                dist = 0.0001

            if dist >= (radius[i] + radius[j]):
                continue

            # --- MASS-PROPORTIONAL PENETRATION RESOLUTION ---
            overlap = (radius[i] + radius[j]) - dist
            nx = dist_x / dist
            ny = dist_y / dist
            total_mass = mass[i] + mass[j]

            pos_x[i] -= overlap * (mass[j] / total_mass) * nx
            pos_y[i] -= overlap * (mass[j] / total_mass) * ny

            pos_x[j] += overlap * (mass[i] / total_mass) * nx
            pos_y[j] += overlap * (mass[i] / total_mass) * ny

            dvx, dvy = vel_x[j] - vel_x[i], vel_y[j] - vel_y[i]
            if (dvx * nx + dvy * ny) > 0:
                continue

            valid_sources.extend([i, j])
            valid_targets.extend([j, i])

    # --- 1. BUILD EDGE ATTRIBUTES ON THE FLY ---
    if len(valid_sources) > 0:
        edge_index_np = np.array([valid_sources, valid_targets], dtype=np.int64)
        src = edge_index_np[0]
        tgt = edge_index_np[1]

        rel_x = pos_x[tgt] - pos_x[src]
        rel_y = pos_y[tgt] - pos_y[src]
        dist_edge = np.sqrt(rel_x**2 + rel_y**2) + 1e-5
        radii_sum = radius[src] + radius[tgt]

        edge_attr_np = np.column_stack((rel_x, rel_y, dist_edge, radii_sum))
    else:
        edge_index_np = np.empty((2, 0), dtype=np.int64)
        edge_attr_np = np.empty((0, 4), dtype=np.float32)

    # --- 2. KINEMATIC NODE FEATURES ---
    input_features = np.column_stack((vel_x, vel_y, mass, radius))

    x_tensor = torch.tensor(input_features, dtype=torch.float32).to("cuda")
    edge_tensor = torch.tensor(edge_index_np, dtype=torch.long).to("cuda")
    edge_attr_tensor = torch.tensor(edge_attr_np, dtype=torch.float32).to("cuda")

    # --- 3. EULER INTEGRATION (DELTA V) ---
    with torch.no_grad():
        pred_delta_v = model(x_tensor, edge_tensor, edge_attr_tensor)
        numpy_delta_v = pred_delta_v.cpu().numpy()

    if len(valid_sources) > 0:
        active_nodes = list(set(valid_sources))
        # Add the impulse to current velocity instead of completely overriding it
        vel_x[active_nodes] += numpy_delta_v[active_nodes, 0]
        vel_y[active_nodes] += numpy_delta_v[active_nodes, 1]

    screen.fill((20, 20, 25))
    for i in range(num_balls):
        pygame.draw.circle(
            screen, (0, 200, 255), (int(pos_x[i]), int(pos_y[i])), int(radius[i])
        )

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
