
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier

# ==========================================
# 1. Dashboard Configuration
# ==========================================
st.set_page_config(page_title="500kV Substation Fault AI", layout="wide", page_icon="⚡", initial_sidebar_state="collapsed")

# Inject Nothing-style CSS
st.markdown("""
<style>
    /* Global Background and Text */
    .stApp {
        background: radial-gradient(circle at center, #111111 0%, #000000 100%);
        color: #FFFFFF;
        font-family: 'Courier New', Courier, monospace;
    }
    
    /* Glitch Effect Headers */
    @keyframes glitch {
        0% { text-shadow: 2px 0 red, -2px 0 blue; }
        5% { text-shadow: -2px 0 red, 2px 0 blue; }
        10% { text-shadow: 2px 0 red, -2px 0 blue; }
        15% { text-shadow: none; }
        100% { text-shadow: none; }
    }
    
    h1 {
        color: #FFFFFF !important;
        font-family: 'Courier New', Courier, monospace;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: -2px;
        animation: glitch 4s infinite;
    }
    
    h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        font-family: 'Courier New', Courier, monospace;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: -1px;
    }
    
    /* Orange Accents */
    b, strong {
        color: #FF5000;
    }
    
    /* Glowing Custom Cards */
    .glow-card {
        background-color: rgba(10, 10, 10, 0.8);
        border: 1px solid #333333;
        padding: 1.5rem;
        border-radius: 4px;
        border-left: 5px solid #FF5000;
        box-shadow: 0 0 15px rgba(255, 80, 0, 0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 1rem;
    }
    .glow-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 25px rgba(255, 80, 0, 0.5);
    }
    .glow-card-title {
        color: #888888;
        font-size: 0.9rem;
        font-weight: bold;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .glow-card-value {
        color: #FFFFFF;
        font-size: 2.2rem;
        font-weight: 900;
    }
    
    /* Blinking Live Dot */
    @keyframes blink {
        0% { opacity: 1; }
        50% { opacity: 0; box-shadow: 0 0 0px #FF5000; }
        100% { opacity: 1; box-shadow: 0 0 10px #FF5000; }
    }
    .live-dot {
        height: 10px;
        width: 10px;
        background-color: #FF5000;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        animation: blink 1.5s infinite;
    }
    
    /* Button styling for Custom Toggles */
    div.stButton > button {
        background-color: #0a0a0a;
        color: #FFFFFF;
        border: 1px solid #333333;
        border-radius: 0;
        font-family: 'Courier New', Courier, monospace;
        font-weight: bold;
        text-transform: uppercase;
        height: 3rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        border-color: #FF5000;
        color: #FF5000;
        background-color: rgba(255, 80, 0, 0.1);
        box-shadow: 0 0 10px rgba(255, 80, 0, 0.3);
    }
    div.stButton > button:active, div.stButton > button:focus {
        background-color: #FF5000;
        color: #000000;
        border-color: #FF5000;
        box-shadow: 0 0 15px rgba(255, 80, 0, 0.6);
    }
    
    /* Hide top padding */
    .block-container {
        padding-top: 2rem;
    }
    
    /* DataFrame styling overrides */
    div[data-testid="stDataFrame"] {
        background-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>⚡ SUBSTATION FAULT AI <span style='font-size: 0.5em; color: #FF5000;'>// V2.0</span></h1>", unsafe_allow_html=True)
st.markdown("""
<p style="color: #888888; font-size: 1.1rem; border-left: 2px solid #FF5000; padding-left: 10px; display: flex; align-items: center;">
<span class="live-dot"></span> SYSTEM DIAGNOSTICS // <b>ACTIVE</b> <br>
AI-DRIVEN FAULT CLASSIFICATION: NORMAL, LG, LL, LLG, <b>LLLG</b>.
</p>
""", unsafe_allow_html=True)

# ==========================================
# 2. Synthetic Data Generation (ETAP Mimic)
# ==========================================
@st.cache_data
def generate_synthetic_data(samples=2000):
    np.random.seed(42)
    data = []
    
    for _ in range(samples):
        # Determine state: 55% Normal, 15% LG, 15% LL, 10% LLG, 5% LLLG
        state_prob = np.random.rand()
        if state_prob < 0.55:
            target = "Normal"
            v_mag = np.random.normal(500, 5) # 500kV nominal
            i_mag = np.random.normal(1000, 50)
            p_flow = np.random.normal(800, 20)
            z1 = np.random.normal(50, 2)
            z0 = np.random.normal(150, 5)
        elif state_prob < 0.70:
            target = "LG"
            v_mag = np.random.normal(280, 20) # Severe voltage dip
            i_mag = np.random.normal(5000, 300) # High fault current
            p_flow = np.random.normal(400, 50)
            z1 = np.random.normal(45, 5)
            z0 = np.random.normal(20, 5) # Zero sequence dominant
        elif state_prob < 0.85:
            target = "LL"
            v_mag = np.random.normal(250, 15)
            i_mag = np.random.normal(7000, 400)
            p_flow = np.random.normal(300, 40)
            z1 = np.random.normal(15, 3) # Low positive sequence
            z0 = np.random.normal(150, 5) 
        elif state_prob < 0.95:
            target = "LLG"
            v_mag = np.random.normal(150, 20) # Worse voltage dip
            i_mag = np.random.normal(8500, 500)
            p_flow = np.random.normal(150, 30)
            z1 = np.random.normal(10, 2)
            z0 = np.random.normal(15, 3)
        else:
            target = "LLLG"
            v_mag = np.random.normal(50, 10) # Critical voltage collapse
            i_mag = np.random.normal(12000, 800) # Catastrophic current spike
            p_flow = np.random.normal(50, 10) # Minimal power transfer
            z1 = np.random.normal(5, 1) # Extreme low impedance
            z0 = np.random.normal(5, 1)

        data.append({
            "Voltage_Magnitude_kV": v_mag,
            "Current_Magnitude_A": i_mag,
            "Active_Power_MW": p_flow,
            "Pos_Seq_Impedance_Z1": z1,
            "Zero_Seq_Impedance_Z0": z0,
            "Target": target
        })
        
    return pd.DataFrame(data)

# ---------------- Sidebar: Upload & Selection ----------------
st.sidebar.markdown("### ⚙️ SYSTEM SETTINGS")
uploaded_file = st.sidebar.file_uploader("UPLOAD TELEMETRY (CSV/XLSX)", type=["csv", "xlsx"])

if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    st.sidebar.success("DATA OVERRIDE ACTIVE")
else:
    df = generate_synthetic_data()

# Sidebar: Live Telemetry Information Column
st.sidebar.markdown("---")
st.sidebar.markdown("### 📡 LIVE TELEMETRY STREAM")
selected_row = st.sidebar.slider("SELECT TIMESTAMP / ROW", 0, len(df)-1, 0)
live_data = df.iloc[selected_row]

# Calculate Power Factor: P / (sqrt(3) * V * I)
S_mva = (np.sqrt(3) * live_data['Voltage_Magnitude_kV'] * live_data['Current_Magnitude_A']) / 1000
pf = live_data['Active_Power_MW'] / S_mva if S_mva > 0 else 0
pf = min(abs(pf), 1.0) # Cap at 1.0

status_color = "#FFFFFF" if live_data['Target'] == "Normal" else "#FF5000"
st.sidebar.markdown(f"""
<div style="background-color: #111; padding: 15px; border-left: 4px solid {status_color}; border-radius: 4px;">
    <p style="margin:0; color:#888; font-size:0.8rem;">FAULT STATUS</p>
    <p style="margin:0; font-size:1.2rem; font-weight:bold; color:{status_color};">{live_data['Target']}</p>
    <hr style="border-color:#333; margin: 10px 0;">
    <p style="margin:0; color:#888; font-size:0.8rem;">BUS VOLTAGE</p>
    <p style="margin:0; font-size:1.2rem; font-weight:bold;">{live_data['Voltage_Magnitude_kV']:.2f} kV</p>
    <hr style="border-color:#333; margin: 10px 0;">
    <p style="margin:0; color:#888; font-size:0.8rem;">LINE CURRENT</p>
    <p style="margin:0; font-size:1.2rem; font-weight:bold;">{live_data['Current_Magnitude_A']:.2f} A</p>
    <hr style="border-color:#333; margin: 10px 0;">
    <p style="margin:0; color:#888; font-size:0.8rem;">POWER FACTOR</p>
    <p style="margin:0; font-size:1.2rem; font-weight:bold;">{pf:.3f}</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 3. Model Training Pipeline
# ==========================================
@st.cache_resource
def train_model(df):
    X = df.drop("Target", axis=1)
    y = df["Target"]
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Handle Imbalance with SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    
    # Enhanced CatBoost Classifier
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function='MultiClass',
        eval_metric='Accuracy',
        l2_leaf_reg=3,
        verbose=False
    )
    
    model.fit(X_train_sm, y_train_sm, eval_set=(X_test, y_test), early_stopping_rounds=50)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    return model, X_test, y_test, y_pred, y_prob, model.get_feature_importance()

model, X_test, y_test, y_pred, y_prob, feature_importance = train_model(df)

# ==========================================
# 4. Dashboard Layout & Visualizations
# ==========================================

# Custom Plotly Template for 'Nothing' aesthetic
nothing_template = go.layout.Template()
nothing_template.layout.plot_bgcolor = "#000000"
nothing_template.layout.paper_bgcolor = "#000000"
nothing_template.layout.font.family = "Courier New, monospace"
nothing_template.layout.font.color = "#FFFFFF"
nothing_template.layout.xaxis.gridcolor = "#222222"
nothing_template.layout.yaxis.gridcolor = "#222222"
pio.templates["nothing"] = nothing_template
pio.templates.default = "nothing"

# Toggle Buttons Navigation
if "view" not in st.session_state:
    st.session_state.view = "METRICS"

col_btn1, col_btn2, col_btn3, col_btn4, col_btn5 = st.columns(5)
if col_btn1.button("METRICS & ANALYSIS", use_container_width=True):
    st.session_state.view = "METRICS"
if col_btn2.button("14-BUS & WAVEFORMS", use_container_width=True):
    st.session_state.view = "14_BUS"
if col_btn3.button("3D VISUALIZATION", use_container_width=True):
    st.session_state.view = "3D_VIS"
if col_btn4.button("MODEL DIAGNOSTICS", use_container_width=True):
    st.session_state.view = "DIAGNOSTICS"
if col_btn5.button("RAW TELEMETRY", use_container_width=True):
    st.session_state.view = "TELEMETRY"

st.markdown("<hr style='border:1px solid #333; margin-top: 0;'>", unsafe_allow_html=True)

if st.session_state.view == "METRICS":
    st.markdown("### SYSTEM HEALTH // LIVE METRICS")
    
    accuracy = np.mean(y_pred.flatten() == y_test.values)
    num_datapoints = len(df)
    num_faults = len(df[df['Target'] != 'Normal'])
    
    st.markdown(f"""
    <div style="display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 2rem;">
        <div class="glow-card" style="flex: 1; min-width: 200px;">
            <div class="glow-card-title">MODEL ACCURACY</div>
            <div class="glow-card-value">{accuracy*100:.2f}%</div>
        </div>
        <div class="glow-card" style="flex: 1; min-width: 200px;">
            <div class="glow-card-title">TOTAL DATAPOINTS</div>
            <div class="glow-card-value">{num_datapoints:,}</div>
        </div>
        <div class="glow-card" style="flex: 1; min-width: 200px;">
            <div class="glow-card-title">DETECTED FAULTS</div>
            <div class="glow-card-value" style="color: #FF5000;">{num_faults:,}</div>
        </div>
        <div class="glow-card" style="flex: 1; min-width: 200px;">
            <div class="glow-card-title">ENGINE</div>
            <div class="glow-card-value" style="font-size: 1.5rem; margin-top: 0.5rem;">CATBOOST_SMOTE</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_a, col_b = st.columns([1, 1])
    
    # Common 5-class color palette
    palette_5 = ['#FFFFFF', '#FF5000', '#888888', '#444444', '#FF2200']
    
    with col_a:
        st.markdown("### FAULT DISTRIBUTION")
        # Minimalist Donut Chart
        fig_pie = px.pie(df, names='Target', hole=0.7, 
                         color_discrete_sequence=palette_5)
        fig_pie.update_traces(textinfo='percent+label', textfont_size=14, marker=dict(line=dict(color='#000000', width=2)))
        fig_pie.update_layout(showlegend=False, margin=dict(t=30, b=0, l=0, r=0), height=400)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_b:
        st.markdown("### VOLTAGE DISTRIBUTION")
        # New Histogram Chart
        fig_hist = px.histogram(df, x="Voltage_Magnitude_kV", color="Target", 
                                barmode="overlay", nbins=50,
                                color_discrete_sequence=palette_5)
        fig_hist.update_layout(xaxis_title="VOLTAGE (kV)", yaxis_title="COUNT", showlegend=True,
                               legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                               margin=dict(t=30, b=0, l=0, r=0), height=400)
        fig_hist.update_traces(opacity=0.75, marker_line_width=1, marker_line_color="#000000")
        st.plotly_chart(fig_hist, use_container_width=True)

elif st.session_state.view == "14_BUS":
    st.markdown("### IEEE 14-BUS TOPOLOGY & REAL-TIME WAVEFORMS")
    st.markdown(f"Displaying real-time state for selected telemetry row: **{selected_row}**")
    
    c_wave, c_bus = st.columns([3, 2])
    
    with c_wave:
        st.markdown("#### 🌊 3-PHASE AC WAVEFORMS")
        # Generate AC waveforms based on fault status
        t = np.linspace(0, 0.04, 400) # 2 cycles of 50Hz (40ms)
        f = 50
        w = 2 * np.pi * f
        
        # Nominal amplitude (peak voltage phase-neutral)
        V_nom = live_data['Voltage_Magnitude_kV'] * np.sqrt(2) / np.sqrt(3) 
        
        # Fault effects logic
        target = live_data['Target']
        Va_mag, Vb_mag, Vc_mag = V_nom, V_nom, V_nom
        shift_a, shift_b, shift_c = 0, -120, 120
        
        if target == "LG":
            Va_mag = V_nom * 0.2
        elif target == "LL":
            Va_mag = V_nom * 0.4
            Vb_mag = V_nom * 0.4
            shift_a, shift_b = -30, -90 
        elif target == "LLG":
            Va_mag = V_nom * 0.1
            Vb_mag = V_nom * 0.1
            shift_a, shift_b = -45, -75
        elif target == "LLLG":
            Va_mag = V_nom * 0.05
            Vb_mag = V_nom * 0.05
            Vc_mag = V_nom * 0.05
            
        Va = Va_mag * np.sin(w*t + np.radians(shift_a))
        Vb = Vb_mag * np.sin(w*t + np.radians(shift_b))
        Vc = Vc_mag * np.sin(w*t + np.radians(shift_c))
        
        fig_wave = go.Figure()
        fig_wave.add_trace(go.Scatter(x=t*1000, y=Va, mode='lines', name='Phase A', line=dict(color='#FF5000', width=2)))
        fig_wave.add_trace(go.Scatter(x=t*1000, y=Vb, mode='lines', name='Phase B', line=dict(color='#FFFFFF', width=2)))
        fig_wave.add_trace(go.Scatter(x=t*1000, y=Vc, mode='lines', name='Phase C', line=dict(color='#888888', width=2)))
        
        fig_wave.update_layout(
            xaxis_title="TIME (ms)", 
            yaxis_title="VOLTAGE (kV peak)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=30, b=0, l=0, r=0),
            height=400
        )
        st.plotly_chart(fig_wave, use_container_width=True)
        
    with c_bus:
        st.markdown("#### 🔌 14-BUS NETWORK STATUS")
        # Simulate localizing the fault to a random bus (seeded by selected_row)
        np.random.seed(selected_row) 
        fault_bus = np.random.randint(1, 15) if target != "Normal" else None
        
        bus_html = '<div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">'
        for b in range(1, 15):
            is_fault = (b == fault_bus)
            bg_color = "rgba(255, 80, 0, 0.2)" if is_fault else "rgba(50, 50, 50, 0.4)"
            border_color = "#FF5000" if is_fault else "#555"
            text_color = "#FFFFFF"
            status_text = target if is_fault else "NORMAL"
            
            # Make the faulted bus blink CSS
            blink_class = "live-dot" if is_fault else ""
            
            # Remove indentation so Markdown doesn't treat it as a code block
            bus_html += f"""<div style="background: {bg_color}; border: 1px solid {border_color}; padding: 10px; border-radius: 4px; text-align: center;">
<div style="font-size: 1.2rem; font-weight: bold; color: {text_color};">B{b}</div>
<div style="font-size: 0.8rem; color: {border_color}; font-weight: bold; margin-top: 5px;">
<span class="{blink_class}" style="display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px;"></span>{status_text}
</div>
</div>"""
        bus_html += "</div>"
        st.markdown(bus_html, unsafe_allow_html=True)

elif st.session_state.view == "3D_VIS":
    st.markdown("### 3D ANOMALY MAPPING")
    st.markdown("Interactive 3D representation separating the Normal state from critical faults (LG, LL, LLG, and **LLLG**).")
    
    # Map colors to specific faults for consistent aesthetics
    color_map = {
        "Normal": "#FFFFFF", 
        "LG": "#888888", 
        "LL": "#555555", 
        "LLG": "#FF8800",
        "LLLG": "#FF2200" # Deep red-orange for extreme fault
    }
    
    fig_3d = px.scatter_3d(df, x='Voltage_Magnitude_kV', y='Current_Magnitude_A', z='Active_Power_MW',
                           color='Target', color_discrete_map=color_map, opacity=0.8)
    
    fig_3d.update_layout(
        scene=dict(
            xaxis=dict(title='VOLTAGE (kV)', backgroundcolor="#000000", gridcolor="#333", showbackground=True),
            yaxis=dict(title='CURRENT (A)', backgroundcolor="#000000", gridcolor="#333", showbackground=True),
            zaxis=dict(title='POWER (MW)', backgroundcolor="#000000", gridcolor="#333", showbackground=True),
            bgcolor="#000000"
        ),
        margin=dict(t=0, b=0, l=0, r=0),
        height=700,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=0)
    )
    
    fig_3d.update_traces(marker=dict(size=4))
    st.plotly_chart(fig_3d, use_container_width=True)

elif st.session_state.view == "DIAGNOSTICS":
    st.markdown("### MODEL DIAGNOSTICS // CATBOOST")
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("### CONFUSION MATRIX")
        cm = confusion_matrix(y_test, y_pred)
        classes = sorted(list(df['Target'].unique()))
        # Black to Orange color scale
        custom_scale = [[0.0, '#000000'], [1.0, '#FF5000']]
        fig_cm = px.imshow(cm, text_auto=True, x=classes, y=classes, color_continuous_scale=custom_scale)
        fig_cm.update_layout(xaxis_title="PREDICTED CLASS", yaxis_title="TRUE CLASS", coloraxis_showscale=False,
                             margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig_cm, use_container_width=True)
        
    with c2:
        st.markdown("### MULTI-CLASS ROC CURVE")
        y_test_bin = label_binarize(y_test, classes=classes)
        fig_roc = go.Figure()
        
        palette_5 = ['#FFFFFF', '#FF5000', '#888888', '#444444', '#FF2200']
        for i, class_name in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{class_name} (AUC = {roc_auc:.2f})', line=dict(color=palette_5[i%5], width=2)))
            
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash='dash', color='#333333'), name='RANDOM'))
        fig_roc.update_layout(xaxis_title='FALSE POSITIVE RATE', yaxis_title='TRUE POSITIVE RATE',
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                              margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig_roc, use_container_width=True)

else:
    st.markdown("### RAW TELEMETRY DATA")
    st.markdown("FILTER AND SEARCH SYNTHETIC ETAP PARAMETERS.")
    target_filter = st.multiselect("FILTER STATE:", options=df['Target'].unique(), default=df['Target'].unique())
    filtered_df = df[df['Target'].isin(target_filter)]
    st.dataframe(filtered_df, use_container_width=True, height=500)
