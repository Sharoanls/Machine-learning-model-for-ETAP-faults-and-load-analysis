import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix
import json

from ensemble_model import SpatialTemporalStackedEnsemble

# Configurations
DATA_FILE = "windmill_dataset.pkl"
SEQ_LEN = 100
NUM_WINDMILLS = 3
BUSES_PER_WINDMILL = 3
NUM_BUSES = NUM_WINDMILLS * BUSES_PER_WINDMILL

def extract_features(v_data, edge_index):
    # CNN Features: (channels, seq) -> (27, 100)
    cnn_x = torch.tensor(v_data.T, dtype=torch.float32)
    
    # GNN Features: node features for 9 nodes
    # Each node has 3 phases. So 3 columns per node.
    # Calculate mean and std for each phase over the 100 timesteps.
    node_features = []
    for bus_idx in range(NUM_BUSES):
        idx_a, idx_b, idx_c = bus_idx*3, bus_idx*3+1, bus_idx*3+2
        phase_data = v_data[:, [idx_a, idx_b, idx_c]]
        mean_v = np.mean(phase_data, axis=0) # [mean_a, mean_b, mean_c]
        std_v = np.std(phase_data, axis=0)   # [std_a, std_b, std_c]
        node_features.append(np.concatenate([mean_v, std_v]))
    
    gnn_x = torch.tensor(np.array(node_features), dtype=torch.float32) # (9, 6)
    
    # CatBoost Features: global statistics
    cb_features = [
        np.mean(v_data), np.std(v_data),
        np.min(v_data), np.max(v_data),
        np.percentile(v_data, 25), np.percentile(v_data, 75)
    ]
    
    return cnn_x, gnn_x, cb_features

def prepare_loaders(data_split, edge_index):
    dataset_gnn = []
    dataset_cnn = []
    dataset_cb = []
    labels = []
    
    for v_data, label in data_split:
        cnn_x, gnn_x, cb_features = extract_features(v_data, edge_index)
        
        dataset_cnn.append(cnn_x)
        dataset_cb.append(cb_features)
        labels.append(label)
        
        # PyTorch Geometric Data object
        data = Data(x=gnn_x, edge_index=edge_index, y=torch.tensor([label], dtype=torch.long))
        dataset_gnn.append(data)
        
    return dataset_cnn, dataset_gnn, np.array(dataset_cb), np.array(labels)

def main():
    print("Loading Dataset...")
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Run generate_windmill_data.py first.")
        return
        
    with open(DATA_FILE, 'rb') as f:
        dataset = pickle.load(f)
        
    train_data = dataset['train']
    test_data = dataset['test']
    edge_index = dataset['edge_index']
    classes = dataset['classes']
    bus_names = dataset['bus_names']
    
    num_classes = len(classes)
    
    print(f"Train samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Extract features
    print("Extracting features for Train Set...")
    train_cnn, train_gnn, train_cb_x, train_cb_y = prepare_loaders(train_data, edge_index)
    
    print("Extracting features for Test Set...")
    test_cnn, test_gnn, test_cb_x, test_cb_y = prepare_loaders(test_data, edge_index)
    
    # Save topology for dashboard
    topo_data = {
        "bus_list": bus_names,
        "edges": edge_index.numpy().tolist(),
        "classes": classes
    }
    with open("graph_topology.json", "w") as f:
        json.dump(topo_data, f)
    
    # 1. Train CatBoost
    print("\nTraining CatBoost Model...")
    cb_model = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1, verbose=20, loss_function='MultiClass')
    cb_model.fit(train_cb_x, train_cb_y)
    cb_model.save_model("catboost_expert.cbm")
    
    # Predict probabilities for train and test to feed MetaLearner
    train_cb_probs = torch.tensor(cb_model.predict_proba(train_cb_x), dtype=torch.float32)
    test_cb_probs = torch.tensor(cb_model.predict_proba(test_cb_x), dtype=torch.float32)
    
    # 2. Train PyTorch Hybrid Ensemble
    print("\nTraining PyTorch Spatial-Temporal Ensemble...")
    num_cnn_channels = 27 # 9 buses * 3 phases
    num_gnn_node_features = 6 # mean and std for 3 phases
    
    model = SpatialTemporalStackedEnsemble(
        num_cnn_channels=num_cnn_channels,
        seq_len=SEQ_LEN,
        num_gnn_node_features=num_gnn_node_features,
        num_classes=num_classes
    )
    
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss()
    
    # Loaders
    train_loader = DataLoader(train_gnn, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_gnn, batch_size=16, shuffle=False)
    
    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        batch_idx = 0
        
        for batch_gnn in train_loader:
            optimizer.zero_grad()
            
            start_idx = batch_idx * 16
            end_idx = min(start_idx + 16, len(train_cnn))
            
            batch_cnn_x = torch.stack(train_cnn[start_idx:end_idx])
            batch_cb_probs = train_cb_probs[start_idx:end_idx]
            
            out = model(
                cnn_x=batch_cnn_x,
                gnn_x=batch_gnn.x,
                gnn_edge_index=batch_gnn.edge_index,
                gnn_batch=batch_gnn.batch,
                catboost_probs=batch_cb_probs
            )
            
            loss = criterion(out, batch_gnn.y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batch_idx += 1
            
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_loader):.4f}")
        
    torch.save(model.state_dict(), "ensemble_weights.pth")
    print("\nTraining complete. Evaluating on Test Set...")
    
    # 3. Evaluation on Test Set
    model.eval()
    all_preds = []
    all_labels = []
    
    import time
    start_time = time.time()
    
    batch_idx = 0
    with torch.no_grad():
        for batch_gnn in test_loader:
            start_idx = batch_idx * 16
            end_idx = min(start_idx + 16, len(test_cnn))
            
            batch_cnn_x = torch.stack(test_cnn[start_idx:end_idx])
            batch_cb_probs = test_cb_probs[start_idx:end_idx]
            
            out = model(
                cnn_x=batch_cnn_x,
                gnn_x=batch_gnn.x,
                gnn_edge_index=batch_gnn.edge_index,
                gnn_batch=batch_gnn.batch,
                catboost_probs=batch_cb_probs
            )
            
            preds = torch.argmax(out, dim=1).numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_gnn.y.numpy())
            batch_idx += 1
            
    end_time = time.time()
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    latency = (end_time - start_time) / len(test_data) * 1000 # ms per sample
    
    cm = confusion_matrix(all_labels, all_preds)
    print(f"\nTest Accuracy: {accuracy*100:.2f}%")
    print(f"Average Latency per sample: {latency:.2f} ms")
    print("Confusion Matrix:")
    print(cm)
    
    # Save metrics for dashboard
    metrics = {
        "accuracy": float(accuracy),
        "latency_ms": float(latency),
        "confusion_matrix": cm.tolist()
    }
    with open("test_metrics.json", "w") as f:
        json.dump(metrics, f)
        
    print("\nModels and metrics saved successfully!")

if __name__ == "__main__":
    main()
