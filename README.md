# Machine-learning-model-faults-and-load-analysis

## Hybrid AI Model Architecture Overview

This repository features a **Spatial-Temporal Stacked Ensemble** AI model for electrical fault diagnostics. It utilizes a "Late Fusion" strategy, combining three distinct expert models (a CNN, a GNN, and CatBoost) into a meta-learner. Below is the detailed breakdown of the model architecture and hyperparameters.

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