import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class TemporalCNN(nn.Module):
    """
    Branch 1: The Temporal Expert (1D-CNN)
    Input: Raw, high-frequency transient waveforms (batch_size, num_channels, seq_len)
    Output: Embedding vector for late fusion.
    """
    def __init__(self, num_channels, seq_len, embed_dim=32):
        super(TemporalCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=num_channels, out_channels=16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Calculate flattened dimension
        reduced_len = seq_len // 4
        self.fc1 = nn.Linear(32 * reduced_len, 64)
        self.fc2 = nn.Linear(64, embed_dim)

    def forward(self, x):
        # x shape: (batch_size, num_channels, seq_len)
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        
        x = x.view(x.size(0), -1) # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x) # Output embedding
        return x


class SpatialGNN(nn.Module):
    """
    Branch 2: The Spatial Expert (Graph Neural Network)
    Input: Grid physical layout (node features, edge indices)
    Output: Embedding vector based strictly on network topology.
    """
    def __init__(self, num_node_features, hidden_channels=32, embed_dim=32):
        super(SpatialGNN, self).__init__()
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.fc = nn.Linear(hidden_channels, embed_dim)

    def forward(self, x, edge_index, batch):
        # x: Node feature matrix (num_nodes, num_node_features)
        # edge_index: Graph connectivity matrix
        # batch: Batch vector mapping each node to its respective graph
        
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Pool node features into a single graph embedding
        x = global_mean_pool(x, batch) 
        
        x = self.fc(x)
        return x


class MetaLearner(nn.Module):
    """
    Phase 2: The Meta-Learner (Late Fusion)
    Takes the embeddings from CNN, GNN, and the probabilities from CatBoost,
    and fuses them to make the final classification.
    """
    def __init__(self, cnn_embed_dim=32, gnn_embed_dim=32, catboost_out_dim=2, num_classes=2):
        super(MetaLearner, self).__init__()
        
        total_in_dim = cnn_embed_dim + gnn_embed_dim + catboost_out_dim
        
        # Multi-layer perceptron for fusion
        self.fc1 = nn.Linear(total_in_dim, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, cnn_embed, gnn_embed, catboost_probs):
        # Concatenate features from all three branches
        x = torch.cat([cnn_embed, gnn_embed, catboost_probs], dim=1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x) # Raw logits for cross-entropy
        return x


class SpatialTemporalStackedEnsemble(nn.Module):
    """
    The complete overarching system combining CNN, GNN, and the Meta-Learner.
    CatBoost probabilities are passed in during the forward pass.
    """
    def __init__(self, num_cnn_channels, seq_len, num_gnn_node_features, num_classes=2):
        super(SpatialTemporalStackedEnsemble, self).__init__()
        
        self.cnn = TemporalCNN(num_channels=num_cnn_channels, seq_len=seq_len, embed_dim=32)
        self.gnn = SpatialGNN(num_node_features=num_gnn_node_features, hidden_channels=32, embed_dim=32)
        self.meta_learner = MetaLearner(cnn_embed_dim=32, gnn_embed_dim=32, catboost_out_dim=num_classes, num_classes=num_classes)
        
    def forward(self, cnn_x, gnn_x, gnn_edge_index, gnn_batch, catboost_probs):
        # Branch 1: Temporal
        cnn_embed = self.cnn(cnn_x)
        
        # Branch 2: Spatial
        gnn_embed = self.gnn(gnn_x, gnn_edge_index, gnn_batch)
        
        # Phase 2: Late Fusion
        out = self.meta_learner(cnn_embed, gnn_embed, catboost_probs)
        return out
