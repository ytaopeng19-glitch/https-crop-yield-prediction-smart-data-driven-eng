import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. Page & Global Settings
# ==========================================
st.set_page_config(page_title="Crop Yield & Fertilizer Decision System", layout="wide", page_icon="🌾")

# Use Times New Roman for all academic plots
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 2. Dynamic Model Loading
# ==========================================
# Directory containing the SVR .pkl files
MODEL_DIR = "SVR_Models"

@st.cache_resource
def load_model(crop_choice):
    try:
        if crop_choice == "Soybean":
            model_path = os.path.join(MODEL_DIR, "svr_model_Soybean.pkl")
        else:
            model_path = os.path.join(MODEL_DIR, "svr_model_Maize.pkl")
            
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}. Please check the directory structure.")
        return None

# ==========================================
# 3. Sidebar: System Console
# ==========================================
st.sidebar.title("⚙️ System Console")
crop_type = st.sidebar.selectbox("Select Target Crop", ["Soybean", "Maize"])

# Dynamically load the corresponding model
current_model = load_model(crop_type)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Core Functions")
run_prediction = st.sidebar.button("Calculate Estimated Yield")
run_fertilizer = st.sidebar.button("Generate Fertilizer Plan")

# ==========================================
# 4. Main UI: Parameter Input Area
# ==========================================
st.title("🌾 Black Soil Yield Prediction & Intelligent Fertilization System")
st.markdown("""
Built upon Support Vector Regression (SVR) optimized with GridSearchCV. Please input the baseline field data below to predict the current season's yield and obtain optimal fertilization strategies via partial dependence simulation.
""")

with st.expander("📝 Required: Baseline Field Parameters & Meteorological Expectations", expanded=True):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**🌱 Soil Background Data**")
        ph = st.number_input("Soil pH", min_value=4.0, max_value=10.0, value=8.5, step=0.1)
        om = st.number_input("Organic Matter (OM) (g/kg)", min_value=0.0, max_value=100.0, value=15.0, step=0.5)
        
    with col2:
        st.markdown("**🧪 Current Available Nutrients**")
        an = st.number_input("Available Nitrogen (AN) (mg/kg)", min_value=0.0, max_value=300.0, value=90.0, step=1.0)
        ap = st.number_input("Available Phosphorus (AP) (mg/kg)", min_value=0.0, max_value=150.0, value=40.0, step=1.0)
        ak = st.number_input("Available Potassium (AK) (mg/kg)", min_value=0.0, max_value=300.0, value=170.0, step=1.0)
        
    with col3:
        st.markdown("**🌤️ Meteorological & Management**")
        temp = st.number_input("Mean Temperature (°C)", min_value=10.0, max_value=30.0, value=19.2, step=0.1)
        precip = st.number_input("Total Precipitation (mm)", min_value=10.0, max_value=1000.0, value=30.0, step=1.0)
        density = st.number_input("Planting Density (plants/ha)", min_value=10000, max_value=300000, value=180000 if crop_type == "Soybean" else 60000, step=1000)

with st.expander("🛠️ Optional: Advanced Auxiliary Parameters"):
    col4, col5, col6 = st.columns(3)
    with col4:
        tn = st.number_input("Total Nitrogen (TN) (%)", min_value=0.0, max_value=1.0, value=0.16, step=0.01)
    with col5:
        tp = st.number_input("Total Phosphorus (TP) (%)", min_value=0.0, max_value=1.0, value=0.14, step=0.01)
    with col6:
        tk = st.number_input("Total Potassium (TK) (%)", min_value=0.0, max_value=5.0, value=2.4, step=0.1)
        
        # English mapping for rotation types
        rotation_mapping = {
            0: "Continuous cropping",
            1: "Soybean-Maize rotation",
            2: "Maize-Soybean rotation",
            3: "Fallow or other patterns"
        }
        rotation = st.selectbox(
            "Rotation Type", 
            options=[0, 1, 2, 3], 
            index=2, 
            format_func=lambda x: rotation_mapping[x], 
            help="Select the actual rotation pattern of the current field."
        )

# ==========================================
# 5. Backend Logic: Build Feature Matrix
# ==========================================
def build_feature_df():
    # Ensure column names exactly match the training data
    density_col_name = 'Plant number per ha' if crop_type == "Soybean" else 'Crop number per ha'
    
    features = {
        'Rotation type': [rotation],
        'Temperature': [temp],
        'Precipitation': [precip],
        'pH': [ph],
        'OM': [om],
        'AN': [an],
        'AP': [ap],
        'AK': [ak],
        'TN': [tn],
        'TP': [tp],
        'TK': [tk],
        density_col_name: [density]
    }
    
    return pd.DataFrame(features)

input_df = build_feature_df()

# ==========================================
# 6. Module I: Yield Prediction
# ==========================================
if run_prediction:
    if current_model is not None:
        with st.spinner('Calculating based on baseline data...'):
            pred_yield = current_model.predict(input_df.values)[0]
            
            st.success("Calculation Complete!")
            st.metric(label=f"🏆 Predicted {crop_type} Yield", value=f"{pred_yield:.2f} kg/ha")
            st.info("💡 Tip: To explore the best intervention for yield improvement, click 'Generate Fertilizer Plan' on the sidebar.")

# ==========================================
# 7. Module II: Fertilizer Guidance (Simulation)
# ==========================================
if run_fertilizer:
    if current_model is not None:
        st.markdown("### 📊 Next-Season Available Nitrogen (AN) Simulation Curve")
        st.write("Simulating yield response across different fertilization rates while keeping other environmental and soil conditions constant...")
        
        # Simulate AN from 40% to 200% of current value
        an_test_values = np.linspace(an * 0.4, an * 2.0, 50)
        simulated_yields = []
        
        for val in an_test_values:
            temp_df = input_df.copy()
            temp_df['AN'] = val 
            simulated_yields.append(current_model.predict(temp_df.values)[0])
            
        best_idx = np.argmax(simulated_yields)
        best_an = an_test_values[best_idx]
        max_yield = simulated_yields[best_idx]
        
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(an_test_values, simulated_yields, label='Yield Response', color='#2ca02c', linewidth=2.5)
        ax.axvline(x=an, color='gray', linestyle='--', label=f'Current ({an:.1f})')
        ax.axvline(x=best_an, color='red', linestyle='--', label=f'Optimal ({best_an:.1f})')
        ax.scatter([best_an], [max_yield], color='red', s=80, zorder=5)
        
        ax.set_title(f"{crop_type} Yield vs. Available Nitrogen (AN)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Available Nitrogen (mg/kg)", fontsize=12)
        ax.set_ylabel("Predicted Yield (kg/ha)", fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)
        
        st.pyplot(fig)
        
        st.markdown("### 👨‍🌾 Agricultural Guidance & Recommendations")
        if best_an > an * 1.05:
            st.warning(f"**Increase Nitrogen Application:** The current AN is {an} mg/kg. The model indicates that peak yield ({max_yield:.1f} kg/ha) can be achieved when soil AN reaches **{best_an:.1f} mg/kg**. Consider increasing nitrogen fertilizer for the next season.")
        elif best_an < an * 0.95:
            st.success(f"**Reduce Nitrogen Application:** Potential nutrient excess or antagonism detected. The model shows the optimal AN level is around **{best_an:.1f} mg/kg**. Consider reducing nitrogen inputs to lower costs and protect the black soil ecosystem.")
        else:
            st.info("**Maintain Current Level:** The current nitrogen level is within the ideal range predicted by the model. It is recommended to maintain the existing fertilization strategy.")
