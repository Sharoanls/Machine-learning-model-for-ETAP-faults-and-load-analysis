# Comprehensive Project Report: Vestas V90 Substation Hybrid AI Diagnostics

This report provides a detailed, end-to-end explanation of the Vestas V90 Substation AI diagnostic system. It breaks down the data simulation, the hybrid AI model architecture, the training pipeline, and the interactive dashboard. This documentation is formatted for direct integration into Prism or similar reporting platforms.

---

## 1. Project Overview & Objective

The objective of this project is to develop an advanced AI-driven diagnostic system for monitoring and classifying electrical faults within a simulated 3-windmill farm grid (Vestas V90-1.8/2.0 MW).

The system continuously monitors 3-phase voltage waveforms across 9 distinct electrical buses and classifies the network state into one of five conditions:
1. **Normal** (Healthy operation)
2. **LG** (Single Line to Ground fault)
3. **LL** (Line to Line fault)
4. **LLG** (Double Line to Ground fault)
5. **LLLG** (Three-phase to Ground fault)

---

## 2. Data Simulation & Generation (`generate_windmill_data.py`)

Since real-world fault data is scarce, the project employs a physical simulation engine to generate synthetic voltage data that mimics realistic electrical transients.

### Grid Topology
The simulated network consists of 3 windmills. Each windmill is modeled across three buses with varying voltage levels, resulting in a 9-bus network:
- **Generator Bus (Gen)**: 690V
- **Collector Bus (Col)**: 33kV
- **Point of Common Coupling (PCC)**: 132kV

### Simulation Mechanics
- The script generates sequences of **100 timesteps** representing voltage data.
- For each of the 9 buses, it tracks 3 phases (Va, Vb, Vc), resulting in **27 input channels**.
- Faults are simulated by injecting localized voltage drops and noise. For instance, an `LG` fault on Phase A drops the voltage significantly on that phase, while other phases remain relatively stable.
- The script also simulates physics by mildly propagating the voltage drop to adjacent buses in the network topology.
- **Dataset Size**: Generates a total of **100,000 data points** (71,430 balanced training scenarios, and 28,570 naturally distributed testing scenarios).

---

## 3. Hybrid AI Model Architecture (`ensemble_model.py`)

The core innovation of this project is the **Spatial-Temporal Stacked Ensemble** model. Rather than relying on a single neural network, it utilizes a "Late Fusion" strategy, combining three distinct expert models (a CNN, a GNN, and CatBoost) into a meta-learner.

### Branch 1: The Temporal Expert (1D-CNN)
- **Input**: Raw, high-frequency transient waveforms over a sequence length of 100 timesteps. Input shape: `(batch_size, 27, 100)` where 27 represents the 9 buses × 3 phases.
- **Function**: Uses 1D Convolutional Neural Networks (`Conv1d`) to capture temporal patterns like sudden drops or spikes in voltage waveforms.
- **Detailed Parameters**:
  - **Conv1D Layer 1**: `in_channels=27`, `out_channels=16`, `kernel_size=3`, `padding=1` followed by ReLU activation.
  - **MaxPool1D Layer 1**: `kernel_size=2`.
  - **Conv1D Layer 2**: `in_channels=16`, `out_channels=32`, `kernel_size=3`, `padding=1` followed by ReLU activation.
  - **MaxPool1D Layer 2**: `kernel_size=2`.
  - **Fully Connected Layer 1**: Flattens the output and passes through a Linear layer `(32 * 25, 64)` followed by ReLU activation. (25 is the reduced sequence length after pooling).
  - **Fully Connected Layer 2**: Linear layer `(64, 32)` to produce the embedding.
- **Output**: A condensed "Temporal Embedding" vector of size `32`.

### Branch 2: The Spatial Expert (Graph Neural Network - GNN)
- **Input**: The physical grid layout defined by node features and edge indices. Node features consist of mean and standard deviation for the 3 phases, resulting in `6 node features` per bus. 
- **Function**: Uses Graph Convolutional Networks (`GCNConv`) to understand the spatial relationship between buses. If a fault happens at a generator, the GNN understands how it connects to the collector and PCC by passing messages across edges.
- **Detailed Parameters**:
  - **GCNConv Layer 1**: `in_channels=6`, `out_channels=32` followed by ReLU activation.
  - **GCNConv Layer 2**: `in_channels=32`, `out_channels=32` followed by ReLU activation.
  - **Global Mean Pooling**: Averages node embeddings into a single graph representation vector.
  - **Fully Connected Layer**: Linear layer `(32, 32)` to produce the final topological embedding.
- **Output**: A "Spatial/Topological Embedding" vector of size `32`.

### Branch 3: The Tabular Expert (CatBoost)
- **Input**: Extracted statistical features (mean, min, max, standard deviation) from the raw waveforms. With 27 channels and 4 statistics, this results in `108` tabular features.
- **Function**: CatBoost is a robust gradient-boosting decision tree model that excels at tabular data. It provides an independent baseline probability for each fault class based purely on statistical aggregates, running in parallel to the deep learning branches.
- **Detailed Parameters**:
  - **Iterations**: `100` (Number of trees built).
  - **Depth**: `4` (Maximum depth of the trees, preventing overfitting).
  - **Learning Rate**: `0.1` (Step size during gradient descent optimization).
  - **Loss Function**: `MultiClass` (Used to output probabilities for the 5 distinct fault classes).
- **Output**: A probability distribution vector of size `5` representing confidence scores for each class.

### Phase 2: The Meta-Learner (Late Fusion)
- **Input**: The concatenated outputs of all three branches: Temporal Embedding (32) + Spatial Embedding (32) + CatBoost Probabilities (5). This creates a single fused feature vector of size `69`.
- **Function**: A Multi-Layer Perceptron (MLP) with dense linear layers that learns how to optimally weigh the insights from the CNN, GNN, and CatBoost experts to make the ultimate decision.
- **Detailed Parameters**:
  - **Concatenation Layer**: Combines inputs to dimension `69`.
  - **Fully Connected Layer 1**: Linear layer `(69, 64)` followed by ReLU activation.
  - **Dropout**: `p=0.3` (Randomly zeroes out 30% of elements during training to prevent over-reliance on any single expert model).
  - **Fully Connected Layer 2**: Linear layer `(64, 5)` that directly outputs the final unnormalized logits.
- **Output**: The final classification logits for the 5 classes: Normal, LG, LL, LLG, LLLG.

---

## 4. The Training Pipeline (`train_demo.py`)

The training script orchestrates the data flow and model optimization:
1. **Feature Engineering**: It parses the raw simulated data, extracting the statistical features required for the CatBoost model.
2. **Graph Construction**: It formats the topology data into PyTorch Geometric `Data` objects, defining the nodes and edges for the GNN.
3. **Multi-Stage Training**:
   - First, it independently trains the **CatBoost** model on the extracted statistics.
   - Second, it trains the **PyTorch Stacked Ensemble** (CNN + GNN + Meta-Learner). During this phase, it uses the pre-trained CatBoost model to generate probabilities in real-time, feeding them into the Meta-Learner.
   - Optimization is handled via the **Adam Optimizer** and **CrossEntropyLoss**.
4. **Evaluation**: It calculates the overall accuracy, inference latency (milliseconds per sample), and the Confusion Matrix, saving these metrics to disk.

---

## 5. Operations Dashboard (`app_3d_dashboard.py`)

To make the AI actionable, the project includes an interactive dashboard built with **Streamlit** and **Plotly**.

- **3D Network Topology**: Renders an interactive 3D graph of the 9-bus network, visualizing the physical layout of the windmills.
- **Live Telemetry & Waveforms**: Displays real-time voltage waveforms (Va, Vb, Vc) for selected buses, mimicking an oscilloscope.
- **Real-Time Inference Engine**: Loads the trained PyTorch and CatBoost models. It runs incoming simulated data through the Hybrid AI pipeline to provide instantaneous fault diagnostics.
- **Health Diagnostics Panel**: Displays the predicted state, AI confidence percentages across all classes, and the model's inference latency, providing human operators with a clear, actionable overview of the system's health.

---

