import pickle
import torch
from torch_geometric.data import Data
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINEConv
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import MultiStepLR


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


with open("data/physics_dataset_v2.pkl", "rb") as f:
    raw_dataset = pickle.load(f)

pyg_dataset = []

for frame in raw_dataset:
    x = torch.tensor(frame["x"], dtype=torch.float32).to("cuda")
    edge_index = torch.tensor(frame["edge_index"], dtype=torch.long).to("cuda")
    edge_attr = torch.tensor(frame["edge_attr"], dtype=torch.float32).to("cuda")
    y = torch.tensor(frame["y"], dtype=torch.float32).to("cuda")

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    pyg_dataset.append(data)

print(
    f"Successfully converted {len(pyg_dataset)} frames. First graph: {pyg_dataset[0]}"
)

model = PhysicsGNN().to("cuda")
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = MultiStepLR(optimizer, milestones=[30, 40], gamma=0.1)
loader = DataLoader(pyg_dataset, batch_size=32, shuffle=True)

for epoch in range(51):
    total_epoch_loss = 0
    batches_with_collisions = 0

    for frame in loader:
        optimizer.zero_grad()

        # New Forward Pass
        prediction = model(frame.x, frame.edge_index, frame.edge_attr)

        if frame.edge_index.numel() > 0:
            active_nodes = torch.unique(frame.edge_index)
            pred_active = prediction[active_nodes]
            target_active = frame.y[active_nodes]

            mse_loss = F.mse_loss(pred_active, target_active)

            src = frame.edge_index[0]
            tgt = frame.edge_index[1]

            # Mass is now at index 2 (vx, vy, mass, radius)
            m_i = frame.x[src, 2].unsqueeze(1)
            m_j = frame.x[tgt, 2].unsqueeze(1)

            v_i = frame.x[src, 0:2]
            v_j = frame.x[tgt, 0:2]

            # The network predicts DELTA V, so out_velocity = v_in + delta_v
            v_i_out = v_i + prediction[src]
            v_j_out = v_j + prediction[tgt]

            momentum_in = m_i * v_i + m_j * v_j
            momentum_out = m_i * v_i_out + m_j * v_j_out
            loss_momentum = F.mse_loss(momentum_in, momentum_out)

            energy_in = 0.5 * m_i * (v_i**2).sum(dim=1, keepdim=True) + 0.5 * m_j * (
                v_j**2
            ).sum(dim=1, keepdim=True)
            energy_out = 0.5 * m_i * (v_i_out**2).sum(
                dim=1, keepdim=True
            ) + 0.5 * m_j * (v_j_out**2).sum(dim=1, keepdim=True)
            loss_energy = F.l1_loss(energy_in, energy_out)

            loss = mse_loss + (0.1 * loss_momentum) + (0.01 * loss_energy)
            loss.backward()
            optimizer.step()
            total_epoch_loss += loss.item()
            batches_with_collisions += 1

    scheduler.step()

    if batches_with_collisions > 0:
        avg_loss = total_epoch_loss / batches_with_collisions
        print(f"Epoch {epoch:>3} | Masked PINN Loss: {avg_loss:.6f}")
    else:
        print(f"Epoch {epoch:>3} | No collisions in epoch.")

torch.save(model.state_dict(), "models/physics_brain.pth")
print("\nTraining complete. Model saved to physics_brain.pth")
