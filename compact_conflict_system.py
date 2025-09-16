import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
import pickle
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from functools import lru_cache
import concurrent.futures
from collections import defaultdict

# Import existing utilities
from data_utils import load_train_data, load_stations_data, process_dataframe

@dataclass
class CompactConflict:
    """Compact conflict representation for UI"""
    conflict_id: str
    station_code: str
    station_name: str
    time_window: str
    trains_involved: List[Dict]
    severity: str
    predicted_delays: Dict[str, float]
    estimated_impact: Dict

class CompactConflictDetectionSystem:
    """Compact UI-optimized conflict detection system"""
    
    def __init__(self, model_path: str = 'improved_train_delay_model.pkl'):
        self.delay_model = None
        self.feature_columns = []
        self.load_delay_model(model_path)
        
        self.train_type_mapping = {
            'Express/Superfast': 0, 'Suburban/Local': 1, 'Passenger/MEMU/DEMU': 2,
            'Special': 3, 'Luxury/Reserved Special': 4, 'Other': 5, 'N/A': 6
        }
        
    def load_delay_model(self, model_path: str):
        """Load delay prediction model"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            self.delay_model = model_data['model']
            self.feature_columns = model_data['feature_columns']
        except Exception as e:
            self.delay_model = None
    
    @lru_cache(maxsize=1000)
    def classify_train_by_number(self, train_number):
        """Classify train type"""
        if pd.isna(train_number):
            return 'N/A'
        first_digit = str(train_number)[0]
        if first_digit in ['1', '2']:
            return 'Express/Superfast'
        elif first_digit in ['3', '4', '7', '9']:
            return 'Suburban/Local'
        elif first_digit in ['5', '6']:
            return 'Passenger/MEMU/DEMU'
        elif first_digit == '0':
            return 'Special'
        elif first_digit == '8':
            return 'Luxury/Reserved Special'
        else:
            return 'Other'
    
    @lru_cache(maxsize=1000)
    def get_train_priority(self, train_number):
        """Get train priority"""
        if pd.isna(train_number):
            return 2
        first_digit = str(train_number)[0]
        if first_digit in ['1', '2', '0', '8']:
            return 1  # High priority
        elif first_digit in ['5', '6']:
            return 3  # Low priority
        else:
            return 2  # Medium priority
    
    def predict_delays_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fast delay prediction with minimal output"""
        if not self.delay_model:
            df['predicted_delay_minutes'] = 0
            return df
        
        df_pred = df.copy()
        
        # Vectorized feature engineering
        df_pred['train_type'] = df_pred['train_number'].apply(self.classify_train_by_number)
        df_pred['train_priority'] = df_pred['train_number'].apply(self.get_train_priority)
        df_pred['hour'] = df_pred['scheduled_arrival_time'].dt.hour
        df_pred['is_weekend'] = df_pred['scheduled_arrival_time'].dt.day_name().isin(['Saturday', 'Sunday']).astype(int)
        
        # Time encoding
        conditions = [
            (df_pred['hour'] >= 5) & (df_pred['hour'] < 12),
            (df_pred['hour'] >= 12) & (df_pred['hour'] < 17),
            (df_pred['hour'] >= 17) & (df_pred['hour'] < 21)
        ]
        df_pred['time_of_day_encoded'] = np.select(conditions, [2, 0, 1], default=3)
        df_pred['day_of_week_encoded'] = df_pred['scheduled_arrival_time'].dt.dayofweek
        
        # Season encoding
        month = df_pred['scheduled_arrival_time'].dt.month
        season_conditions = [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])]
        df_pred['season_encoded'] = np.select(season_conditions, [3, 2, 1], default=0)
        
        # Default features
        df_pred['scheduled_travel_time_minutes'] = 60
        df_pred['distance_between_stations_km'] = 50
        df_pred['avg_speed_kmh'] = 65
        df_pred['route_complexity'] = 2
        df_pred['departure_delay_minutes'] = 0
        
        # Time priority
        rush_hour = ((df_pred['hour'] >= 7) & (df_pred['hour'] <= 10)) | ((df_pred['hour'] >= 17) & (df_pred['hour'] <= 20))
        normal_hour = (df_pred['hour'] >= 6) & (df_pred['hour'] <= 22)
        df_pred['time_priority'] = np.where(rush_hour, 1, np.where(normal_hour, 2, 3))
        
        # Encodings
        df_pred['train_type_encoded'] = df_pred['train_type'].map(self.train_type_mapping).fillna(5)
        df_pred['from_station_code_encoded'] = pd.Categorical(df_pred['station_code']).codes
        df_pred['to_station_code_encoded'] = df_pred['from_station_code_encoded']
        
        try:
            feature_cols = [
                'departure_delay_minutes', 'scheduled_travel_time_minutes',
                'distance_between_stations_km', 'train_priority', 'time_priority',
                'is_weekend', 'avg_speed_kmh', 'route_complexity',
                'train_type_encoded', 'day_of_week_encoded', 'time_of_day_encoded',
                'season_encoded', 'from_station_code_encoded', 'to_station_code_encoded'
            ]
            
            X = df_pred[feature_cols].copy()
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            
            X = X[self.feature_columns]
            predictions = self.delay_model.predict(X)
            df['predicted_delay_minutes'] = predictions
            
        except Exception:
            df['predicted_delay_minutes'] = 0
        
        return df
    
    def detect_conflicts_compact(self, df: pd.DataFrame, time_window: int = 30, max_conflicts: int = 20) -> List[CompactConflict]:
        """Compact conflict detection with strict limits"""
        df_adjusted = df.copy()
        df_adjusted['predicted_arrival_time'] = (
            df_adjusted['scheduled_arrival_time'] + 
            pd.to_timedelta(df_adjusted['predicted_delay_minutes'], unit='minutes')
        )
        
        conflicts = []
        stations = df_adjusted['station_code'].unique()[:10]  # Limit stations
        
        for station in stations:
            if len(conflicts) >= max_conflicts:
                break
                
            station_trains = df_adjusted[df_adjusted['station_code'] == station].sort_values('predicted_arrival_time')
            
            for i in range(len(station_trains) - 1):
                if len(conflicts) >= max_conflicts:
                    break
                    
                train1 = station_trains.iloc[i]
                train2 = station_trains.iloc[i + 1]
                
                time_diff = (train2['predicted_arrival_time'] - train1['predicted_arrival_time']).total_seconds() / 60
                
                if time_diff <= time_window:
                    conflict = self._create_compact_conflict(train1, train2, station, time_diff)
                    conflicts.append(conflict)
        
        # Sort by severity
        conflicts.sort(key=lambda x: {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}[x.severity])
        return conflicts[:max_conflicts]
    
    def _create_compact_conflict(self, train1, train2, station, time_diff) -> CompactConflict:
        """Create compact conflict object"""
        trains_involved = [
            {
                'train_number': train1['train_number'],
                'name': train1.get('train_name', f"Train {train1['train_number']}"),
                'predicted_delay': train1['predicted_delay_minutes'],
                'priority': self.get_train_priority(train1['train_number'])
            },
            {
                'train_number': train2['train_number'],
                'name': train2.get('train_name', f"Train {train2['train_number']}"),
                'predicted_delay': train2['predicted_delay_minutes'],
                'priority': self.get_train_priority(train2['train_number'])
            }
        ]
        
        # Quick severity assessment
        priorities = [train['priority'] for train in trains_involved]
        min_priority = min(priorities)
        
        if min_priority == 1 and time_diff < 5:
            severity = "critical"
        elif min_priority == 1 or time_diff < 3:
            severity = "high"
        elif min_priority == 2 or time_diff < 10:
            severity = "medium"
        else:
            severity = "low"
        
        return CompactConflict(
            conflict_id=f"C_{station}_{train1['train_number']}_{train2['train_number']}",
            station_code=station,
            station_name=train1.get('station_name', station),
            time_window=f"{train1['predicted_arrival_time'].strftime('%H:%M')}-{train2['predicted_arrival_time'].strftime('%H:%M')}",
            trains_involved=trains_involved,
            severity=severity,
            predicted_delays={
                str(train1['train_number']): train1['predicted_delay_minutes'],
                str(train2['train_number']): train2['predicted_delay_minutes']
            },
            estimated_impact={
                'trains_affected': 2,
                'estimated_passengers': 2000,
                'delay_minutes': time_diff
            }
        )

def create_compact_app():
    """Create compact, scroll-optimized Streamlit app"""
    st.set_page_config(
        page_title="Train Conflict Detection",
        page_icon="🚆",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS for compact layout
    st.markdown("""
    <style>
    .main > div {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        border: 1px solid #e0e0e0;
        padding: 0.5rem;
        border-radius: 0.5rem;
        margin: 0.25rem 0;
    }
    .conflict-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .severity-critical { border-left: 4px solid #ff4444; }
    .severity-high { border-left: 4px solid #ff8800; }
    .severity-medium { border-left: 4px solid #ffaa00; }
    .severity-low { border-left: 4px solid #00aa00; }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🚆 Train Conflict Detection")
    
    # Initialize system
    @st.cache_resource
    def load_system():
        return CompactConflictDetectionSystem()
    
    system = load_system()
    
    # Load and process data
    CSV_PATH = "processed_train_data.csv"
    STATIONS_JSON_PATH = "stations.json"
    
    df, df_error = load_train_data(CSV_PATH)
    if df_error:
        st.error(df_error)
        return
    
    stations, stations_message = load_stations_data(STATIONS_JSON_PATH)
    if stations is None:
        st.error(stations_message)
        return
    
    processed_df = process_dataframe(df.copy())
    if processed_df is None:
        st.error("Failed to process data")
        return
    
    # Compact controls in sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        max_records = st.slider("Records", 100, 2000, 500, step=100)
        max_conflicts = st.slider("Conflicts", 5, 50, 15, step=5)
        time_window = st.slider("Time Window (min)", 5, 60, 30, step=5)
        
        auto_run = st.checkbox("Auto-run analysis", value=True)
    
    # Limit data
    if len(processed_df) > max_records:
        processed_df = processed_df.head(max_records)
    
    # Compact metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🚂 Trains", len(processed_df['train_number'].unique()))
    with col2:
        st.metric("🏢 Stations", len(processed_df['station_code'].unique()))
    with col3:
        st.metric("📊 Records", len(processed_df))
    with col4:
        st.metric("⏱️ Window", f"{time_window}min")
    
    # Main analysis section
    if auto_run or st.button("🔍 Analyze Conflicts", type="primary"):
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Predict delays
        status_text.text("🔮 Predicting delays...")
        progress_bar.progress(25)
        df_with_predictions = system.predict_delays_fast(processed_df)
        
        # Step 2: Detect conflicts
        status_text.text("🚨 Detecting conflicts...")
        progress_bar.progress(50)
        conflicts = system.detect_conflicts_compact(df_with_predictions, time_window, max_conflicts)
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        # Results summary
        st.subheader("📋 Analysis Results")
        
        if not conflicts:
            st.success("🎉 No conflicts detected!")
            return
        
        # Severity summary
        severity_counts = {}
        for conflict in conflicts:
            severity_counts[conflict.severity] = severity_counts.get(conflict.severity, 0) + 1
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🔴 Critical", severity_counts.get('critical', 0))
        with col2:
            st.metric("🟠 High", severity_counts.get('high', 0))
        with col3:
            st.metric("🟡 Medium", severity_counts.get('medium', 0))
        with col4:
            st.metric("🟢 Low", severity_counts.get('low', 0))
        
        # Compact conflict display
        st.subheader("🚨 Detected Conflicts")
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            severity_filter = st.selectbox("Filter by Severity", 
                                         ["All", "Critical", "High", "Medium", "Low"])
        with col2:
            show_details = st.checkbox("Show Details", value=False)
        
        # Filter conflicts
        filtered_conflicts = conflicts
        if severity_filter != "All":
            filtered_conflicts = [c for c in conflicts if c.severity.lower() == severity_filter.lower()]
        
        # Display conflicts in compact cards
        for i, conflict in enumerate(filtered_conflicts[:10], 1):  # Limit to 10 for UI
            severity_class = f"severity-{conflict.severity}"
            
            with st.container():
                st.markdown(f"""
                <div class="conflict-card {severity_class}">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <strong>#{i} {conflict.station_name}</strong> 
                            <span style="color: #666;">({conflict.time_window})</span>
                        </div>
                        <div>
                            <span style="background-color: {'#ff4444' if conflict.severity == 'critical' else '#ff8800' if conflict.severity == 'high' else '#ffaa00' if conflict.severity == 'medium' else '#00aa00'}; 
                                         color: white; padding: 0.2rem 0.5rem; border-radius: 0.3rem; font-size: 0.8rem;">
                                {conflict.severity.upper()}
                            </span>
                        </div>
                    </div>
                    <div style="margin-top: 0.5rem; font-size: 0.9rem;">
                        🚂 <strong>Trains:</strong> {', '.join([f"{t['train_number']} ({t['predicted_delay']:.0f}min)" for t in conflict.trains_involved])}
                    </div>
                    <div style="margin-top: 0.3rem; font-size: 0.8rem; color: #666;">
                        👥 ~{conflict.estimated_impact['estimated_passengers']} passengers affected
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if show_details:
                    with st.expander(f"Details for Conflict #{i}", expanded=False):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Train Details:**")
                            for train in conflict.trains_involved:
                                st.write(f"- {train['name']}")
                                st.write(f"  Priority: {train['priority']}, Delay: {train['predicted_delay']:.1f}min")
                        
                        with col2:
                            st.write("**Recommended Action:**")
                            if conflict.severity in ['critical', 'high']:
                                st.write("🚨 Immediate intervention required")
                                st.write("- Hold lower priority train")
                                st.write("- Assign alternative track if available")
                            else:
                                st.write("⚠️ Monitor situation")
                                st.write("- Minor speed adjustments")
                                st.write("- Maintain safe distance")
        
        if len(filtered_conflicts) > 10:
            st.info(f"Showing first 10 of {len(filtered_conflicts)} conflicts. Adjust filters to see more.")
        
        # Quick action buttons
        st.subheader("⚡ Quick Actions")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📊 Export Summary"):
                summary_data = []
                for conflict in conflicts:
                    summary_data.append({
                        'Station': conflict.station_name,
                        'Severity': conflict.severity,
                        'Time Window': conflict.time_window,
                        'Trains': ', '.join([str(t['train_number']) for t in conflict.trains_involved]),
                        'Total Delay': sum(conflict.predicted_delays.values())
                    })
                
                summary_df = pd.DataFrame(summary_data)
                st.download_button(
                    "Download CSV",
                    summary_df.to_csv(index=False),
                    "conflict_summary.csv",
                    "text/csv"
                )
        
        with col2:
            if st.button("🔄 Refresh Analysis"):
                st.rerun()
        
        with col3:
            if st.button("⚙️ Advanced Settings"):
                st.info("Use sidebar for advanced settings")

if __name__ == "__main__":
    create_compact_app()
