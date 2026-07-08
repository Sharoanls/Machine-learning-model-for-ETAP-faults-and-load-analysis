import os
import numpy as np
import pickle
import random
import torch

NUM_WINDMILLS = 3
BUSES_PER_WINDMILL = 3
NUM_BUSES = NUM_WINDMILLS * BUSES_PER_WINDMILL
SEQ_LEN = 100

# Classes
CLASSES = {0: "Normal", 1: "LG", 2: "LL", 3: "LLG", 4: "LLLG"}

# Generate Graph Topology
# Nodes:
# 0: W1_Gen, 1: W1_Col, 2: W1_PCC
# 3: W2_Gen, 4: W2_Col, 5: W2_PCC
# 6: W3_Gen, 7: W3_Col, 8: W3_PCC
bus_names = [
    "W1_Gen_690V", "W1_Col_33kV", "W1_PCC_132kV",
    "W2_Gen_690V", "W2_Col_33kV", "W2_PCC_132kV",
    "W3_Gen_690V", "W3_Col_33kV", "W3_PCC_132kV"
]

edges_src = [0, 1, 3, 4, 6, 7, 2, 5, 2]
edges_dst = [1, 2, 4, 5, 7, 8, 5, 8, 8]
# Make undirected
full_edges_src = edges_src + edges_dst
full_edges_dst = edges_dst + edges_src
edge_index = torch.tensor([full_edges_src, full_edges_dst], dtype=torch.long)

def generate_scenario(fault_type_idx):
    # Base 3-phase system per bus (Va, Vb, Vc) in PU
    # For simplicity, our "channels" for CNN will be the voltage magnitudes of the 3 phases for the 9 buses.
    # Total channels = 9 buses * 3 phases = 27 channels.
    # We will generate a sequence of SEQ_LEN (e.g. 100 timesteps)
    
    # 27 channels:
    # 0,1,2: W1_Gen Va, Vb, Vc
    # 3,4,5: W1_Col Va, Vb, Vc ... and so on.
    
    # Base voltage magnitude = 1.0 PU
    v_data = np.ones((SEQ_LEN, 27))
    
    # Add some natural noise
    v_data += np.random.normal(0, 0.01, (SEQ_LEN, 27))
    
    if fault_type_idx != 0:
        # It's a fault. Pick a random bus to fault (0 to 8)
        fault_bus = random.randint(0, 8)
        fault_start = random.randint(10, 40)
        
        # Determine voltage drops based on fault type
        drop_a, drop_b, drop_c = 1.0, 1.0, 1.0
        if fault_type_idx == 1: # LG (Phase A to Ground)
            drop_a = random.uniform(0.0, 0.2)
        elif fault_type_idx == 2: # LL (Phase A and B short)
            drop_a = random.uniform(0.3, 0.6)
            drop_b = random.uniform(0.3, 0.6)
        elif fault_type_idx == 3: # LLG (Phase A and B to Ground)
            drop_a = random.uniform(0.0, 0.2)
            drop_b = random.uniform(0.0, 0.2)
        elif fault_type_idx == 4: # LLLG (All phases to Ground)
            drop_a = random.uniform(0.0, 0.2)
            drop_b = random.uniform(0.0, 0.2)
            drop_c = random.uniform(0.0, 0.2)
            
        # Apply fault to the selected bus
        idx_a = fault_bus * 3
        idx_b = fault_bus * 3 + 1
        idx_c = fault_bus * 3 + 2
        
        v_data[fault_start:, idx_a] = drop_a + np.random.normal(0, 0.02, SEQ_LEN - fault_start)
        v_data[fault_start:, idx_b] = drop_b + np.random.normal(0, 0.02, SEQ_LEN - fault_start)
        v_data[fault_start:, idx_c] = drop_c + np.random.normal(0, 0.02, SEQ_LEN - fault_start)
        
        # Propagate fault mildly to adjacent buses (simulate physics)
        for adj in range(9):
            if adj != fault_bus:
                # Mild drop based on distance (simplified)
                v_data[fault_start:, adj*3] = v_data[fault_start:, adj*3] * random.uniform(0.8, 0.95)
                v_data[fault_start:, adj*3+1] = v_data[fault_start:, adj*3+1] * random.uniform(0.8, 0.95)
                v_data[fault_start:, adj*3+2] = v_data[fault_start:, adj*3+2] * random.uniform(0.8, 0.95)
                
    return v_data

def main():
    print("Generating Windmill Dataset...")
    
    # 80% Train, 20% Test
    # Train: Equal distribution (e.g. 200 samples per class)
    # Test: Natural distribution 
    
    train_data = []
    test_data = []
    
    num_train_per_class = 14286
    
    for class_idx in CLASSES.keys():
        for _ in range(num_train_per_class):
            v_data = generate_scenario(class_idx)
            train_data.append((v_data, class_idx))
            
    # Test distribution: Normal 50%, LG 30%, LL 10%, LLG 7%, LLLG 3%
    test_counts = {0: 14285, 1: 8571, 2: 2857, 3: 2000, 4: 857}
    
    for class_idx, count in test_counts.items():
        for _ in range(count):
            v_data = generate_scenario(class_idx)
            test_data.append((v_data, class_idx))
            
    # Shuffle
    random.shuffle(train_data)
    random.shuffle(test_data)
    
    dataset = {
        'train': train_data,
        'test': test_data,
        'bus_names': bus_names,
        'edge_index': edge_index,
        'classes': CLASSES
    }
    
    with open('windmill_dataset.pkl', 'wb') as f:
        pickle.dump(dataset, f)
        
    print(f"Dataset generated! Train: {len(train_data)}, Test: {len(test_data)}")

if __name__ == "__main__":
    main()
