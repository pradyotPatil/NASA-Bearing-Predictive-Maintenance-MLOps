import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Industrial Bearing Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Real-Time Industrial Bearing Health Monitoring System")
st.markdown("Automated Failure Prediction & RUL Estimation pipeline for NASA IMS Sensor Data.")


@st.cache_data
def load_data():
    df = pd.read_csv('bearing1_features.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    
    window_size = 10
    for col in ['rms', 'kurtosis', 'peak', 'std']:
        df[f'{col}_roll_mean'] = df[col].rolling(window=window_size).mean()
        df[f'{col}_roll_std'] = df[col].rolling(window=window_size).std()
    
    df = df.dropna().reset_index(drop=True)
    return df

df = load_data()


st.sidebar.header("🕹️ Simulation Controls")
sample_index = st.sidebar.slider(
    "Select Sensor Time-Slice (Simulated Stream)",
    min_value=0,
    max_value=len(df) - 1,
    value=len(df) - 50, 
    step=1
)

current_row = df.iloc[sample_index]


payload = {
    "rms_roll_mean": float(current_row['rms_roll_mean']),
    "rms_roll_std": float(current_row['rms_roll_std']),
    "kurtosis_roll_mean": float(current_row['kurtosis_roll_mean']),
    "kurtosis_roll_std": float(current_row['kurtosis_roll_std']),
    "peak_roll_mean": float(current_row['peak_roll_mean']),
    "peak_roll_std": float(current_row['peak_roll_std']),
    "std_roll_mean": float(current_row['std_roll_mean']),
    "std_roll_std": float(current_row['std_roll_std'])
}


API_URL = "http://127.0.0.1:8000/predict"
try:
    response = requests.post(API_URL, json=payload)
    if response.status_code == 200:
        res_data = response.json()
        
        # Display Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric("Current Timestamp", str(current_row['timestamp'])[:19])
        
        hi = res_data['health_index']
        col2.metric("Health Index (HI)", f"{hi * 100:.1f}%")
        
        col3.metric("Estimated RUL", f"{res_data['rul_hours']} Hours")
        
        status = res_data['status']
        if status == "HEALTHY":
            col4.success(f"STATUS: {status}")
        elif status == "WARNING":
            col4.warning(f"STATUS: {status}")
        else:
            col4.error(f"STATUS: {status}")
            
        st.divider()
        st.subheader("💡 Recommended Maintenance Action")
        st.info(res_data['recommended_action'])
        
        
        st.subheader("📈 Live Sensor Waveform & Health History")
        fig, ax = plt.subplots(figsize=(10, 3.5))
        
        historical_df = df.iloc[:sample_index + 1]
        ax.plot(historical_df['timestamp'], historical_df['rms'], label='Vibration RMS Energy', color='#1f77b4')
        ax.plot(historical_df['timestamp'], historical_df['kurtosis'], label='Kurtosis (Spike)', color='#ff7f0e', alpha=0.7)
        ax.axvline(x=current_row['timestamp'], color='red', linestyle='--', label='Current Stream Marker')
        
        ax.set_ylabel("Sensor Reading")
        ax.legend(loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        st.pyplot(fig)
        
    else:
        st.error(f"API Error: {response.status_code}")
except Exception as e:
    st.error(f"Failed to connect to FastAPI Backend. Make sure FastAPI server is running on port 8000!\nError: {e}")