import streamlit as st
import pandas as pd
import altair as alt

# --- CONFIGURATION ---
st.set_page_config(page_title="Threat Hunter Dashboard", page_icon="🛡️", layout="wide")

# --- DATA LOADING ---
@st.cache_data
def load_data():
    # Load the output from our Phase 2 pipeline
    df = pd.read_csv('scored_threats.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

df = load_data()

# --- HEADER ---
st.title("🛡️ Autonomous Threat Hunter")
st.subheader("Insider Threat & Anomaly Detection System")
st.markdown("---")

# --- KPI METRICS ---
total_users = df['user_id'].nunique()
active_threats = df[df['is_anomaly_pred'] == 1]['user_id'].nunique()
total_flags = len(df[df['is_anomaly_pred'] == 1])

col1, col2, col3 = st.columns(3)
col1.metric("Total Users Monitored", total_users)
col2.metric("Active Insider Threats", active_threats, delta_color="inverse")
col3.metric("Total Anomalous Events", total_flags, delta_color="inverse")

st.markdown("---")

# --- HIGH SEVERITY ALERTS TABLE ---
st.header("🚨 Active Alerts (Ranked by Severity)")

# Filter for predicted anomalies and sort by highest severity score
anomalies_df = df[df['is_anomaly_pred'] == 1].sort_values(by='severity_score', ascending=False)

if not anomalies_df.empty:
    # Display a clean, focused dataframe to the judges
    display_cols = ['date', 'user_id', 'dept', 'severity_score', 'anomaly_type']
    st.dataframe(
        anomalies_df[display_cols].style.background_gradient(subset=['severity_score'], cmap='Reds'),
        width='stretch',  # Updated to fix Streamlit deprecation warning
        hide_index=True
    )
else:
    st.success("No anomalous behavior detected.")

st.markdown("---")

# --- BEHAVIORAL BASELINE VISUALIZATION ---
st.header("📈 Behavioral Baseline Analysis")
st.markdown("Select a flagged user to visualize their trajectory and isolate the anomalous event.")

# Sidebar for user selection
selected_user = st.selectbox("Select User ID to Investigate:", df['user_id'].unique())

# Filter data for the selected user
user_data = df[df['user_id'] == selected_user]

# Create two columns for the charts
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown(f"**Data Transfer Volume (MB) over 30 Days - {selected_user}**")
    # Line chart showing data transfer, highlighting anomalies in red
    transfer_chart = alt.Chart(user_data).mark_line(point=True).encode(
        x='date:T',
        y='data_transfer_mb:Q',
        color=alt.condition(
            alt.datum.is_anomaly_pred == 1,
            alt.value('red'),     # The anomaly stands out
            alt.value('steelblue') # Normal baseline
        ),
        tooltip=['date', 'data_transfer_mb', 'severity_score']
    ).interactive()
    st.altair_chart(transfer_chart, use_container_width=True)

with chart_col2:
    st.markdown(f"**File Access Volume over 30 Days - {selected_user}**")
    # Line chart showing file access
    file_chart = alt.Chart(user_data).mark_line(point=True).encode(
        x='date:T',
        y='file_access_count:Q',
        color=alt.condition(
            alt.datum.is_anomaly_pred == 1,
            alt.value('red'),
            alt.value('steelblue')
        ),
        tooltip=['date', 'file_access_count', 'severity_score']
    ).interactive()
    st.altair_chart(file_chart, use_container_width=True)

# --- DEMO NARRATIVE HELPER (For Hackathon Pitch) ---
with st.expander("🔍 Investigate Threat Signatures (Demo Notes)"):
    st.markdown("""
    * **EMP004 (Departing Employee):** Watch the *File Access Volume* spike drastically in the final 5 days.
    * **EMP006 (Off-Hour Exfiltration):** Look for massive, isolated spikes in *Data Transfer Volume*.
    * **EMP008 (The Slow Leak):** Observe the steady, incremental upward drift in data transfer over the month. This proves our model catches subtle deviations that static rules miss.
    """)