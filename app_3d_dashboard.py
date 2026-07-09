import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import torch
from torch_geometric.data import Data, Batch
from catboost import CatBoostClassifier
import json
import joblib
import time
import os

from ensemble_model import SpatialTemporalStackedEnsemble

st.set_page_config(page_title="Vestas V90 Substation AI", layout="wide", page_icon="⚡", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at center, #0B0E14 0%, #000000 100%);
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4 {
        color: #FFFFFF !important;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: -0.5px;
    }
    
    .glow-card {
        background-color: rgba(30, 41, 59, 0.6);
        border: 1px solid #334155;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    .card-title {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
    }
    .card-value {
        color: #FFFFFF;
        font-size: 1.8rem;
        font-weight: 900;
    }
    
    /* Blinking Live Dot */
    @keyframes blink {
        0% { opacity: 1; }
        50% { opacity: 0; box-shadow: 0 0 0px #38BDF8; }
        100% { opacity: 1; box-shadow: 0 0 10px #38BDF8; }
    }
    .live-dot {
        height: 10px;
        width: 10px;
        background-color: #38BDF8;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        animation: blink 1.5s infinite;
    }
    
</style>
""", unsafe_allow_html=True)

st.title("⚡ VESTAS V90 3-WINDMILL FARM AI DIAGNOSTICS")
st.markdown("""
<p style="color: #94A3B8; font-size: 1.1rem; border-left: 2px solid #38BDF8; padding-left: 10px; display: flex; align-items: center;">
<span class="live-dot"></span> HYBRID AI MODEL ACTIVE // <b>READY FOR INFERENCE</b>
</p>
""", unsafe_allow_html=True)


st.markdown("### ⚙️ VESTAS V90-1.8/2.0 MW SPECIFICATIONS")
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.markdown('<div class="glow-card"><div class="card-title">Rated Power</div><div class="card-value">2.0 MW</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="glow-card"><div class="card-title">Cut-in Speed</div><div class="card-value">4 m/s</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="glow-card"><div class="card-title">Rated Speed</div><div class="card-value">12 m/s</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="glow-card"><div class="card-title">Cut-out Speed</div><div class="card-value">25 m/s</div></div>', unsafe_allow_html=True)
with c5:
    st.markdown('<div class="glow-card"><div class="card-title">Rotor Diam</div><div class="card-value">90 m</div></div>', unsafe_allow_html=True)
with c6:
    st.markdown('<div class="glow-card"><div class="card-title">Generator Output</div><div class="card-value">690 V</div></div>', unsafe_allow_html=True)

st.markdown("---")


NUM_BUSES = 9
SEQ_LEN = 100
CLASSES = {0: "Normal", 1: "LG", 2: "LL", 3: "LLG", 4: "LLLG"}
NUM_CLASSES = 5

@st.cache_resource
def load_models():
    cat_model, graph_info, pt_model, metrics = None, None, None, None
    if os.path.exists('catboost_expert.cbm'):
        cat_model = CatBoostClassifier()
        cat_model.load_model('catboost_expert.cbm')
    if os.path.exists('graph_topology.json'):
        with open('graph_topology.json', 'r') as f:
            graph_info = json.load(f)
    if os.path.exists('test_metrics.json'):
        with open('test_metrics.json', 'r') as f:
            metrics = json.load(f)
            
    if graph_info and os.path.exists('ensemble_weights.pth'):
        pt_model = SpatialTemporalStackedEnsemble(
            num_cnn_channels=27, 
            seq_len=SEQ_LEN, 
            num_gnn_node_features=6, 
            num_classes=NUM_CLASSES
        )
        pt_model.load_state_dict(torch.load('ensemble_weights.pth', map_location=torch.device('cpu')))
        pt_model.eval()
    return cat_model, graph_info, pt_model, metrics

cat_model, graph_info, pt_model, test_metrics = load_models()

if not all([cat_model, graph_info, pt_model]):
    st.error("Models not found! Please ensure you have trained the model using train_demo.py.")
    st.stop()


st.sidebar.markdown("### 🎛️ FAULT SIMULATOR")
st.sidebar.markdown("Specify the Voltage Per Unit (PU) drops across the 9 buses to simulate a fault and classify it using the AI models.")

bus_names = graph_info['bus_list']
user_pu_inputs = {}

with st.sidebar.expander("Windmill 1 Inputs", expanded=True):
    user_pu_inputs[0] = st.slider(f"{bus_names[0]} (Gen)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[1] = st.slider(f"{bus_names[1]} (Col)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[2] = st.slider(f"{bus_names[2]} (PCC)", 0.0, 1.2, 1.0, 0.01)

with st.sidebar.expander("Windmill 2 Inputs", expanded=True):
    user_pu_inputs[3] = st.slider(f"{bus_names[3]} (Gen)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[4] = st.slider(f"{bus_names[4]} (Col)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[5] = st.slider(f"{bus_names[5]} (PCC)", 0.0, 1.2, 1.0, 0.01)
    
with st.sidebar.expander("Windmill 3 Inputs", expanded=True):
    user_pu_inputs[6] = st.slider(f"{bus_names[6]} (Gen)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[7] = st.slider(f"{bus_names[7]} (Col)", 0.0, 1.2, 1.0, 0.01)
    user_pu_inputs[8] = st.slider(f"{bus_names[8]} (PCC)", 0.0, 1.2, 1.0, 0.01)

simulate_btn = st.sidebar.button("⚡ CLASSIFY INPUT SIGNAL", use_container_width=True)


def extract_features(v_data, edge_index):
    cnn_x = torch.tensor(v_data.T, dtype=torch.float32).unsqueeze(0)
    
    node_features = []
    for bus_idx in range(NUM_BUSES):
        idx_a, idx_b, idx_c = bus_idx*3, bus_idx*3+1, bus_idx*3+2
        phase_data = v_data[:, [idx_a, idx_b, idx_c]]
        mean_v = np.mean(phase_data, axis=0)
        std_v = np.std(phase_data, axis=0)
        node_features.append(np.concatenate([mean_v, std_v]))
    gnn_x = torch.tensor(np.array(node_features), dtype=torch.float32)
    
    cb_features = np.array([[
        np.mean(v_data), np.std(v_data),
        np.min(v_data), np.max(v_data),
        np.percentile(v_data, 25), np.percentile(v_data, 75)
    ]])
    
    return cnn_x, gnn_x, cb_features

def run_inference(v_data):
    edges = graph_info['edges']
    edge_index = torch.tensor(edges, dtype=torch.long)
    
    cnn_x, gnn_x, cb_features = extract_features(v_data, edge_index)
    
    cat_probs = cat_model.predict_proba(cb_features)
    
    gnn_data = Data(x=gnn_x, edge_index=edge_index)
    gnn_batch_obj = Batch.from_data_list([gnn_data])
    
    with torch.no_grad():
        cat_probs_tensor = torch.tensor(cat_probs, dtype=torch.float32)
        
        # Extract intermediate embeddings
        cnn_embed = pt_model.cnn(cnn_x)
        gnn_embed = pt_model.gnn(gnn_batch_obj.x, gnn_batch_obj.edge_index, gnn_batch_obj.batch)
        
        out = pt_model.meta_learner(cnn_embed, gnn_embed, cat_probs_tensor)
        
        final_probs = torch.softmax(out, dim=1).numpy()[0]
        final_pred_idx = np.argmax(final_probs)
        confidence = final_probs[final_pred_idx] * 100
        
    return CLASSES[final_pred_idx], confidence, cat_probs[0], cnn_embed.numpy()[0], gnn_embed.numpy()[0], final_probs

fault_start = 20
v_data = np.ones((SEQ_LEN, 27))
v_data += np.random.normal(0, 0.01, (SEQ_LEN, 27))
for bus_idx in range(9):
    drop = user_pu_inputs[bus_idx]
    
    drop_a = drop
    drop_b = drop if drop < 0.6 else 1.0
    drop_c = drop if drop < 0.3 else 1.0
    
    idx_a, idx_b, idx_c = bus_idx*3, bus_idx*3+1, bus_idx*3+2
    
    if drop < 0.95:
        v_data[fault_start:, idx_a] = drop_a + np.random.normal(0, 0.02, SEQ_LEN - fault_start)
        v_data[fault_start:, idx_b] = drop_b + np.random.normal(0, 0.02, SEQ_LEN - fault_start)
        v_data[fault_start:, idx_c] = drop_c + np.random.normal(0, 0.02, SEQ_LEN - fault_start)

# ----- Fault location detection (used by the location map + verdict panel) -----
FAULT_PU_THRESHOLD = 0.95
faulted_bus_indices = [i for i in range(NUM_BUSES) if user_pu_inputs[i] < FAULT_PU_THRESHOLD]
primary_fault_idx = None
if faulted_bus_indices:
    primary_fault_idx = min(faulted_bus_indices, key=lambda i: user_pu_inputs[i])

tab1, tab2, tab3, tab4 = st.tabs(["🔴 INFERENCE & WAVEFORMS", "📈 TEST SET METRICS", "🗄️ INPUT DATA", "🤖 AI ARCHITECTURE"])

with tab1:
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        st.markdown("### 🧠 AI VERDICT")
        pred_class, conf, cat_p, cnn_e, gnn_e, meta_p = run_inference(v_data)
        
        status_color = "#38BDF8" if pred_class == "Normal" else "#EF4444"
        st.markdown(f"""
        <div class="glow-card" style="border-left: 5px solid {status_color}; text-align: center;">
            <div class="card-title">CLASSIFICATION RESULT</div>
            <div class="card-value" style="color: {status_color}; font-size: 2.5rem;">{pred_class}</div>
            <div style="font-size: 1rem; color: #94A3B8; margin-top: 5px;">CONFIDENCE: {conf:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        if primary_fault_idx is not None:
            st.markdown(f"""
            <div class="glow-card" style="border-left: 5px solid #EF4444;">
                <div class="card-title">📍 FAULT LOCATION</div>
                <div class="card-value" style="font-size: 1.3rem; color: #EF4444;">{bus_names[primary_fault_idx]}</div>
                <div style="font-size: 0.9rem; color: #94A3B8; margin-top: 5px;">Lowest PU reading: {user_pu_inputs[primary_fault_idx]:.2f} · {len(faulted_bus_indices)} bus(es) affected</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glow-card" style="border-left: 5px solid #38BDF8;">
                <div class="card-title">📍 FAULT LOCATION</div>
                <div class="card-value" style="font-size: 1.3rem; color: #38BDF8;">None — All Buses Nominal</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("#### ℹ️ FAULT INFORMATION")
        if pred_class == "Normal":
            info = "System is operating within normal parameters. Voltages at Generator Terminal (~690V), Collector Bus (~33kV), and PCC (~132kV) are nominal."
        elif pred_class == "LG":
            info = "**Line-to-Ground (LG)** fault detected. This is the most common fault (approx. 70% of occurrences) typically caused by a single line falling to the ground due to lightning, tree contact, or insulation failure."
        elif pred_class == "LL":
            info = "**Line-to-Line (LL)** fault detected. Accounts for approx. 15% of faults. Occurs when two lines come in contact (e.g., due to high winds swinging the cables)."
        elif pred_class == "LLG":
            info = "**Double Line-to-Ground (LLG)** fault detected. Accounts for approx. 10% of faults. Occurs when two lines fall to the ground or are shorted to ground."
        else:
            info = "**Three-Phase-to-Ground (LLLG)** fault detected. The most severe and rarest fault (approx. 5%), affecting all three phases symmetrically. Usually caused by a falling tower or severe equipment failure."
            
        st.info(info)
        
    with col_right:
        st.markdown("### 📊 BUS VOLTAGE WAVEFORMS")
        st.markdown("Dynamic visualization of the 9 buses across the 3 Windmills (Phase A magnitude).")
        
        fig = go.Figure()
        colors = px.colors.qualitative.Plotly
        for i in range(9):
            fig.add_trace(go.Scatter(y=v_data[:, i*3], mode='lines', name=bus_names[i], line=dict(width=2)))
            
        fig.add_vline(x=fault_start, line_width=2, line_dash="dash", line_color="red")
        fig.add_annotation(x=fault_start, y=1.2, text="Fault Inception", showarrow=False, font=dict(color="red"))
            
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(30, 41, 59, 0.3)',
            xaxis=dict(title='Time (ms)', showgrid=True, gridcolor='#334155'), 
            yaxis=dict(title='Voltage (PU)', showgrid=True, gridcolor='#334155', range=[0, 1.3]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="white"))
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📍 FAULT LOCATION MAP")
    st.markdown("Single-line diagram of the 3 windmill feeders (Generator → Collector → PCC). The affected bus and line segment are highlighted in red based on your slider inputs.")

    # Layout: 3 windmills (rows) x 3 stages (Gen, Col, PCC) (columns)
    stage_labels = ["Gen", "Col", "PCC"]
    node_x, node_y, node_color, node_size, node_label, hover_text = [], [], [], [], [], []
    for i in range(NUM_BUSES):
        wm = i // 3
        stage = i % 3
        node_x.append(stage)
        node_y.append(-wm)
        is_faulted = i in faulted_bus_indices
        is_primary = (i == primary_fault_idx)
        node_color.append("#EF4444" if is_faulted else "#38BDF8")
        node_size.append(46 if is_primary else (34 if is_faulted else 22))
        node_label.append(f"WM{wm+1} {stage_labels[stage]}")
        hover_text.append(f"{bus_names[i]}<br>PU: {user_pu_inputs[i]:.2f}<br>Status: {'FAULTED' if is_faulted else 'Normal'}")

    fig_topo = go.Figure()

    # Edges: Gen-Col and Col-PCC within each windmill feeder
    for wm in range(3):
        gen_idx, col_idx, pcc_idx = wm*3, wm*3+1, wm*3+2
        for a, b in [(gen_idx, col_idx), (col_idx, pcc_idx)]:
            edge_faulted = (a in faulted_bus_indices) or (b in faulted_bus_indices)
            fig_topo.add_trace(go.Scatter(
                x=[node_x[a], node_x[b]], y=[node_y[a], node_y[b]],
                mode='lines',
                line=dict(color="#EF4444" if edge_faulted else "#334155", width=5 if edge_faulted else 2),
                hoverinfo='skip', showlegend=False
            ))

    fig_topo.add_trace(go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        marker=dict(size=node_size, color=node_color, line=dict(width=2, color='white')),
        text=node_label, textposition="bottom center", textfont=dict(color="white", size=11),
        hovertext=hover_text, hoverinfo='text', showlegend=False
    ))

    fig_topo.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(30, 41, 59, 0.3)',
        xaxis=dict(visible=False, range=[-0.6, 2.6]),
        yaxis=dict(visible=False, range=[-2.6, 0.6]),
        height=380, margin=dict(l=20, r=20, t=20, b=20)
    )
    st.plotly_chart(fig_topo, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🧩 META-LEARNER FUSION ANALYSIS")
    st.markdown("Visualize how the distinct AI models contribute to the final fault classification.")
    
    fc1, fc2, fc3, fc4 = st.columns(4)
    classes_list = [CLASSES[i] for i in range(5)]
    
    with fc1:
        st.markdown("#### 1. CatBoost")
        st.caption("Tabular Stats Expert Probabilities")
        fig_cb = px.bar(x=classes_list, y=cat_p, color=classes_list, color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_cb.update_layout(showlegend=False, xaxis_title="", yaxis_title="Probability", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), height=250)
        st.plotly_chart(fig_cb, use_container_width=True)
        
    with fc2:
        st.markdown("#### 2. 1D-CNN")
        st.caption("Temporal Expert Embedding (32-dim)")
        fig_cnn = px.imshow([cnn_e], color_continuous_scale='Viridis', aspect='auto')
        fig_cnn.update_layout(coloraxis_showscale=False, xaxis_title="Feature Dimension", yaxis_visible=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), height=250)
        st.plotly_chart(fig_cnn, use_container_width=True)
        
    with fc3:
        st.markdown("#### 3. GNN")
        st.caption("Spatial Expert Embedding (32-dim)")
        fig_gnn = px.imshow([gnn_e], color_continuous_scale='Plasma', aspect='auto')
        fig_gnn.update_layout(coloraxis_showscale=False, xaxis_title="Feature Dimension", yaxis_visible=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), height=250)
        st.plotly_chart(fig_gnn, use_container_width=True)
        
    with fc4:
        st.markdown("#### 4. Meta-Learner")
        st.caption("Final Fusion Probabilities")
        fig_meta = px.bar(x=classes_list, y=meta_p, color=classes_list, color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_meta.update_layout(showlegend=False, xaxis_title="", yaxis_title="Final Probability", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), height=250)
        st.plotly_chart(fig_meta, use_container_width=True)

with tab2:
    st.markdown("### 📊 AI ENSEMBLE PERFORMANCE (20% TEST SET)")
    if test_metrics:
        cm_data = test_metrics['confusion_matrix']
        acc = test_metrics['accuracy'] * 100
        latency = test_metrics['latency_ms']
        
        col_m1, col_m2 = st.columns([1, 2])
        
        with col_m1:
            st.markdown(f'<div class="glow-card"><div class="card-title">Test Accuracy</div><div class="card-value" style="color: #10B981;">{acc:.2f}%</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="glow-card"><div class="card-title">Inference Latency</div><div class="card-value">{latency:.3f} ms</div></div>', unsafe_allow_html=True)
            
            st.markdown("#### Dataset Distribution")
            st.markdown("- **Train (80%)**: Equal distribution for Unsupervised/Supervised learning balance.")
            st.markdown("- **Test (20%)**: Realistic Occurrence Rates:")
            st.markdown("  - LG: 30%<br>  - LL: 10%<br>  - LLG: 7%<br>  - LLLG: 3%<br>  - Normal: 50%", unsafe_allow_html=True)
            
        with col_m2:
            st.markdown("#### CONFUSION MATRIX")
            class_labels = ["Normal", "LG", "LL", "LLG", "LLLG"]
            fig_cm = px.imshow(cm_data, x=class_labels, y=class_labels, color_continuous_scale='Blues', text_auto=True)
            fig_cm.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', 
                plot_bgcolor='rgba(0,0,0,0)', 
                font=dict(color='white'),
                xaxis_title='Predicted Class',
                yaxis_title='Actual Class'
            )
            st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.warning("Test metrics not found. Train the model first.")

with tab3:
    st.markdown("### 🗄️ SIMULATED INPUT DATA (V_DATA)")
    st.markdown("This table represents the raw 27-channel voltage magnitude data (3 phases for 9 buses) over 100 timesteps, generated based on your slider inputs.")
    
    # Create column names
    col_names = []
    for bus in bus_names:
        col_names.extend([f"{bus}_PhaseA", f"{bus}_PhaseB", f"{bus}_PhaseC"])
        
    df_vdata = pd.DataFrame(v_data, columns=col_names)
    df_vdata.index.name = "Timestep (ms)"
    
    st.dataframe(df_vdata, use_container_width=True)
    
    st.markdown("### 📚 TRAINING DATASET SAMPLE")
    st.markdown("Sample from the 80% Training Set (windmill_dataset.pkl).")
    try:
        import pickle
        with open('windmill_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        sample_data, sample_label = dataset['train'][0]
        st.write(f"**Sample Class:** {CLASSES[sample_label]}")
        df_sample = pd.DataFrame(sample_data, columns=col_names)
        df_sample.index.name = "Timestep (ms)"
        st.dataframe(df_sample.head(20), use_container_width=True)
        st.caption("Showing first 20 timesteps of the sample.")
    except Exception as e:
        st.error(f"Could not load dataset: {e}")

with tab4:
    st.markdown("### 🧠 SPATIAL-TEMPORAL STACKED ENSEMBLE")
    st.markdown("This system uses a highly advanced **Spatial-Temporal Stacked Ensemble** architecture. Instead of relying on just one AI model, it uses three distinct 'expert' models that analyze different aspects of the data, and then fuses their knowledge together using a Meta-Learner.")
    
    st.markdown("#### 1. The Temporal Expert: 1D-CNN (PyTorch)")
    st.markdown("* **Model**: 1-Dimensional Convolutional Neural Network (1D-CNN).")
    st.markdown("* **Role**: It acts as the time-series expert. It looks at the raw millisecond-by-millisecond voltage waveforms across all 27 channels (3 phases × 9 buses) over the 100 timesteps.")
    st.markdown("* **Why it's used**: CNNs are excellent at identifying temporal patterns, spikes, and transient dips over time.")
    
    st.markdown("#### 2. The Spatial Expert: GNN (PyTorch Geometric)")
    st.markdown("* **Model**: Graph Neural Network using Graph Convolutional Networks (`GCNConv`).")
    st.markdown("* **Role**: It acts as the topological expert. It maps the physical layout of the 3 windmills (Generator → Collector → PCC). It evaluates the 9 buses as nodes and the power lines as edges.")
    st.markdown("* **Why it's used**: GNNs understand *where* a fault happened and how it propagates through the physical network, analyzing the voltage mean/std at each specific node relative to its neighbors.")
    
    st.markdown("#### 3. The Statistical Expert: CatBoost")
    st.markdown("* **Model**: CatBoost Classifier (Gradient Boosting on Decision Trees).")
    st.markdown("* **Role**: It acts as the tabular data expert. It doesn't look at time or graphs, but rather looks at the global statistics of the entire event (overall mean, standard deviation, minimum, maximum, and percentiles).")
    st.markdown("* **Why it's used**: Decision trees are extremely robust for finding hard statistical thresholds that define different fault severities.")
    
    st.markdown("#### 4. The Fusion Layer: Meta-Learner (PyTorch)")
    st.markdown("* **Model**: Multi-Layer Perceptron (MLP).")
    st.markdown("* **Role**: This is the final layer that combines everything. It takes the vector embedding from the CNN, the vector embedding from the GNN, and the probability outputs from CatBoost, concatenates them together, and makes the final decision.")
    st.markdown("* **Output**: It outputs the final classification into one of the 5 classes: **Normal, LG, LL, LLG, or LLLG**.")
