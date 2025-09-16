import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import streamlit.components.v1 as components
from data_utils import (
    load_train_data,
    load_stations_data,
    process_dataframe,
    prepare_train_data_for_map,
    detect_train_traffic
)
from map_visualization import generate_map_html

# -----------------------------
# App Title
# -----------------------------
st.title("🚆 Train Schedule Adjustment & Visualization")

# -----------------------------
# File paths
# -----------------------------
CSV_PATH = "processed_train_data.csv"
STATIONS_JSON_PATH = "stations.json"

# -----------------------------
# Session state for edited data
# -----------------------------
if 'edited_df' not in st.session_state:
    st.session_state.edited_df = None

# -----------------------------
# Load data
# -----------------------------
df, df_error = load_train_data(CSV_PATH)
stations, stations_message = load_stations_data(STATIONS_JSON_PATH)

if df_error:
    st.error(df_error)
    st.stop()

if stations is None:
    st.error(stations_message)
    st.stop()

st.success(f"✅ {stations_message}")

# -----------------------------
# Process dataframe
# -----------------------------
processed_df = process_dataframe(df.copy())
if processed_df is None:
    st.error("Failed to process train data.")
    st.stop()

# Initialize edited_df if not exists
if st.session_state.edited_df is None:
    st.session_state.edited_df = processed_df.copy()

edited_df = st.session_state.edited_df

# -----------------------------
# Train + Station Selection
# -----------------------------
st.subheader("🎛 Adjust Train Schedule")
train_numbers = edited_df['train_number'].unique()
selected_train = st.selectbox("Select Train:", train_numbers)

train_rows = edited_df[edited_df['train_number'] == selected_train]
selected_station = st.selectbox("Select Station:", train_rows['station_name'].unique())

row = train_rows[train_rows['station_name'] == selected_station].iloc[0]

with st.form("edit_schedule_form"):
    new_arrival = st.time_input(
        "Scheduled Arrival",
        value=row['scheduled_arrival_time'].to_pydatetime().time()
    )
    new_departure = st.time_input(
        "Scheduled Departure",
        value=row['scheduled_departure_time'].to_pydatetime().time()
    )
    submitted = st.form_submit_button("Update Schedule")

if submitted:
    idx = row.name
    edited_df.at[idx, 'scheduled_arrival_time'] = pd.to_datetime(
        f"{row['scheduled_arrival_time'].date()} {new_arrival}"
    )
    edited_df.at[idx, 'scheduled_departure_time'] = pd.to_datetime(
        f"{row['scheduled_departure_time'].date()} {new_departure}"
    )
    st.success(f"✅ Updated {selected_train} at {selected_station}")

# -----------------------------
# Global Scenario Adjustments
# -----------------------------
st.subheader("🚦 Scenario Adjustments")
delay_all = st.slider("Add delay to ALL trains (minutes):", -60, 120, 0)
if delay_all != 0:
    edited_df['scheduled_arrival_time'] += timedelta(minutes=delay_all)
    edited_df['scheduled_departure_time'] += timedelta(minutes=delay_all)
    st.info(f"Applied {delay_all} min delay to all trains")

# Reset / Bulk Buttons
col1, col2 = st.columns(2)
if col1.button("Reset Schedule"):
    edited_df = processed_df.copy()
    st.session_state.edited_df = edited_df
    st.experimental_rerun()

if col2.button("Add 10-min Departure Buffer"):
    edited_df['scheduled_departure_time'] += timedelta(minutes=10)
    st.success("Added 10-min buffer to all departures")

# -----------------------------
# Recalculate delays
# -----------------------------
edited_df["arrival_delay_in_minutes"] = (
    (edited_df["actual_arrival_time"] - edited_df["scheduled_arrival_time"]).dt.total_seconds() / 60
).fillna(0).round(2)

edited_df["departure_delay_in_minutes"] = (
    (edited_df["actual_departure_time"] - edited_df["scheduled_departure_time"]).dt.total_seconds() / 60
).fillna(0).round(2)

# -----------------------------
# Detect Traffic Conflicts
# -----------------------------
st.subheader("🚨 Train Traffic Conflicts")
traffic_conflicts = detect_train_traffic(edited_df, time_window_minutes=30)

if traffic_conflicts:
    st.warning(f"Found {len(traffic_conflicts)} potential traffic conflicts!")
    conflict_df = pd.DataFrame([
        {
            'Station': conflict['station'],
            'Time Window': conflict['time_window'],
            'Trains Involved': ', '.join([f"{t['name']} ({t['train_no']})" for t in conflict['trains']])
        }
        for conflict in traffic_conflicts
    ])
    st.dataframe(conflict_df, use_container_width=True)
else:
    st.success("No train traffic conflicts detected within a 30-minute window.")

# -----------------------------
# Prepare train data for map
# -----------------------------
train_data = prepare_train_data_for_map(edited_df)

# -----------------------------
# Map Visualization
# -----------------------------
st.subheader("🗺 Train Route Visualization")
map_html = generate_map_html(stations, train_data)
components.html(map_html, height=650)

# -----------------------------
# Schedule Summary Metrics
# -----------------------------
st.subheader("📊 Schedule Summary")
col1, col2, col3, col4 = st.columns(4)

with col1:
    avg_arrival_delay = edited_df['arrival_delay_in_minutes'].mean()
    st.metric("Avg Arrival Delay", f"{avg_arrival_delay:.2f} min")

with col2:
    avg_departure_delay = edited_df['departure_delay_in_minutes'].mean()
    st.metric("Avg Departure Delay", f"{avg_departure_delay:.2f} min")

with col3:
    total_trains = len(edited_df['train_number'].unique())
    st.metric("Total Trains", total_trains)

with col4:
    st.metric("Traffic Conflicts", len(traffic_conflicts))

# -----------------------------
# Export Data
# -----------------------------
st.subheader("💾 Export Data")
csv = edited_df.to_csv(index=False)
st.download_button(
    label="Download Updated Schedule as CSV",
    data=csv,
    file_name=f"updated_schedule_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv"
)

# -----------------------------
# View Current Schedule
# -----------------------------
with st.expander("View Current Schedule Data"):
    st.dataframe(edited_df, use_container_width=True)
