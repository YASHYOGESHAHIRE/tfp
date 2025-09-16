import pandas as pd
import json
import os
import streamlit as st
from datetime import timedelta

@st.cache_data
def load_train_data(csv_path):
    try:
        df = pd.read_csv(csv_path)
        return df, None
    except FileNotFoundError:
        return None, f"CSV file not found at {csv_path}. Please check the path."
    except Exception as e:
        return None, f"Error reading CSV file: {str(e)}"

@st.cache_data
def load_stations_data(stations_path):
    try:
        if not os.path.exists(stations_path):
            return None, f"stations.json not found at {stations_path}"
        
        with open(stations_path, 'r', encoding='utf-8') as f:
            stations_data = json.load(f)
        
        if "features" not in stations_data or not isinstance(stations_data["features"], list):
            return None, "stations.json must contain a 'features' key with a list of features"
        
        stations = {}
        for feature in stations_data["features"]:
            props = feature.get("properties", {})
            code = props.get("code")
            geom = feature.get("geometry")
            if not code or not geom or "coordinates" not in geom:
                continue
            coords = geom["coordinates"]
            if not coords or len(coords) < 2:
                continue
            stations[code] = [coords[1], coords[0]]
        
        if not stations:
            return None, "No valid station coordinates found in stations.json"
        
        return stations, None
    except Exception as e:
        return None, f"Error processing stations.json: {str(e)}"

def process_dataframe(df):
    datetime_columns = ["scheduled_arrival_time", "actual_arrival_time", 
                       "scheduled_departure_time", "actual_departure_time"]
    
    for col in datetime_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    required_columns = ["scheduled_arrival_time", "actual_arrival_time", 
                       "scheduled_departure_time", "actual_departure_time"]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return None
    
    df["arrival_delay_in_minutes"] = (
        (df["actual_arrival_time"] - df["scheduled_arrival_time"]).dt.total_seconds() / 60
    ).fillna(0).round(2)
    
    df["departure_delay_in_minutes"] = (
        (df["actual_departure_time"] - df["scheduled_departure_time"]).dt.total_seconds() / 60
    ).fillna(0).round(2)
    
    return df

def prepare_train_data_for_map(df):
    train_data = []
    if 'train_number' in df.columns:
        grouped = df.groupby('train_number')
        for train_no, group in grouped:
            train_route = []
            for _, row in group.iterrows():
                if pd.notna(row['scheduled_arrival_time']):
                    train_route.append({
                        'station': row.get('station_code', row.get('station_name', '')),
                        'arrival': row['scheduled_arrival_time'].strftime('%H:%M:%S') if pd.notna(row['scheduled_arrival_time']) else '',
                        'departure': row['scheduled_departure_time'].strftime('%H:%M:%S') if pd.notna(row['scheduled_departure_time']) else '',
                        'actual_arrival': row['actual_arrival_time'].strftime('%H:%M:%S') if pd.notna(row['actual_arrival_time']) else '',
                        'actual_departure': row['actual_departure_time'].strftime('%H:%M:%S') if pd.notna(row['actual_departure_time']) else '',
                        'arrival_delay': float(row['arrival_delay_in_minutes']) if pd.notna(row['arrival_delay_in_minutes']) else 0,
                        'departure_delay': float(row['departure_delay_in_minutes']) if pd.notna(row['departure_delay_in_minutes']) else 0
                    })
            
            train_data.append({
                'trainNo': str(train_no),
                'trainName': group.iloc[0].get('train_name', f'Train {train_no}'),
                'route': train_route
            })
    else:
        for idx, row in df.iterrows():
            train_data.append({
                'trainNo': str(idx),
                'trainName': row.get('train_name', f'Train {idx}'),
                'route': [{
                    'station': row.get('station_code', row.get('station_name', '')),
                    'arrival': row['scheduled_arrival_time'].strftime('%H:%M:%S') if pd.notna(row['scheduled_arrival_time']) else '',
                    'departure': row['scheduled_departure_time'].strftime('%H:%M:%S') if pd.notna(row['scheduled_departure_time']) else '',
                    'actual_arrival': row['actual_arrival_time'].strftime('%H:%M:%S') if pd.notna(row['actual_arrival_time']) else '',
                    'actual_departure': row['actual_departure_time'].strftime('%H:%M:%S') if pd.notna(row['actual_departure_time']) else '',
                    'arrival_delay': float(row['arrival_delay_in_minutes']) if pd.notna(row['arrival_delay_in_minutes']) else 0,
                    'departure_delay': float(row['departure_delay_in_minutes']) if pd.notna(row['departure_delay_in_minutes']) else 0
                }]
            })
    
    return train_data


def detect_train_traffic(df, time_window_minutes=5):
    """
    Detect traffic conflicts where multiple trains are at the same station & platform
    within a given time window.

    Parameters:
        df (pd.DataFrame): must have train_number, station_code, platform_number,
                           scheduled/actual arrival & departure
        time_window_minutes (int): overlap window in minutes

    Returns:
        conflicts (list of dict)
    """
    df = df.copy()
    df['arrival_time'] = pd.to_datetime(
        df['actual_arrival_time'].fillna(df['scheduled_arrival_time']), errors='coerce'
    )
    df['departure_time'] = pd.to_datetime(
        df['actual_departure_time'].fillna(df['scheduled_departure_time']), errors='coerce'
    )

    # Drop rows missing critical info
    df = df.dropna(subset=['train_number', 'station_code', 'arrival_time', 'departure_time'])

    # Sort for efficiency
    df = df.sort_values(by=['station_code', 'platform_number', 'arrival_time'])

    conflicts = []
    window = timedelta(minutes=time_window_minutes)

    # Group by station + platform
    for (station, platform), group in df.groupby(['station_code', 'platform_number']):
        trains = group.to_dict(orient='records')
        n = len(trains)

        for i in range(n):
            t1 = trains[i]
            overlapping_trains = [t1]

            for j in range(i+1, n):
                t2 = trains[j]

                # stop if too far apart
                if t2['arrival_time'] > t1['departure_time'] + window:
                    break

                # check real overlap
                overlap_start = max(t1['arrival_time'], t2['arrival_time'])
                overlap_end = min(t1['departure_time'], t2['departure_time'])

                if overlap_start <= overlap_end:
                    overlapping_trains.append(t2)

            if len(overlapping_trains) > 1:
                conflicts.append({
                    'station': station,
                    'platform': platform,
                    'time_window': f"{overlap_start.strftime('%H:%M')} - {overlap_end.strftime('%H:%M')}",
                    'trains': [
                        {'train_no': t['train_number'], 'name': t.get('train_name', '')}
                        for t in overlapping_trains
                    ]
                })

    # remove duplicates by unique (station, platform, time_window, trains)
    unique_conflicts = []
    seen = set()
    for c in conflicts:
        key = (c['station'], c['platform'], c['time_window'],
               tuple(sorted([t['train_no'] for t in c['trains']])))
        if key not in seen:
            seen.add(key)
            unique_conflicts.append(c)

    return unique_conflicts
