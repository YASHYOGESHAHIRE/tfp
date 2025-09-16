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
class OptimizedConflict:
    """Optimized conflict with batch processing support"""
    conflict_id: str
    station_code: str
    station_name: str
    time_window: str
    trains_involved: List[Dict]
    conflict_type: str
    severity: str
    predicted_delays: Dict[str, float]
    resolution_required: bool
    estimated_impact: Dict

class OptimizedConflictDetectionSystem:
    """
    Optimized conflict detection system with:
    1. Vectorized operations
    2. Batch processing
    3. Efficient algorithms
    4. Caching
    """
    
    def __init__(self, model_path: str = 'improved_train_delay_model.pkl'):
        self.delay_model = None
        self.feature_columns = []
        self.load_delay_model(model_path)
        self._cache = {}
        
        # Train classification mappings
        self.train_type_mapping = {
            'Express/Superfast': 0, 'Suburban/Local': 1, 'Passenger/MEMU/DEMU': 2,
            'Special': 3, 'Luxury/Reserved Special': 4, 'Other': 5, 'N/A': 6
        }
        
    def load_delay_model(self, model_path: str):
        """Load the trained delay prediction model"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.delay_model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            print(f"✅ Loaded delay prediction model from {model_path}")
            
        except Exception as e:
            print(f"⚠️ Could not load delay model: {e}")
            self.delay_model = None
    
    @lru_cache(maxsize=1000)
    def classify_train_by_number(self, train_number):
        """Cached train classification"""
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
        """Cached train priority calculation"""
        if pd.isna(train_number):
            return 2
        
        first_digit = str(train_number)[0]
        
        if first_digit in ['1', '2', '0', '8']:
            return 1  # High priority
        elif first_digit in ['5', '6']:
            return 3  # Low priority
        else:
            return 2  # Medium priority
    
    def predict_train_delays_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized delay prediction for better performance"""
        if not self.delay_model:
            df['predicted_delay_minutes'] = 0
            return df
        
        print("🔮 Predicting delays using vectorized operations...")
        
        # Vectorized feature engineering
        df_pred = df.copy()
        
        # Batch classify trains
        df_pred['train_type'] = df_pred['train_number'].apply(self.classify_train_by_number)
        df_pred['train_priority'] = df_pred['train_number'].apply(self.get_train_priority)
        
        # Vectorized time features
        df_pred['day_of_week'] = df_pred['scheduled_arrival_time'].dt.day_name()
        df_pred['hour'] = df_pred['scheduled_arrival_time'].dt.hour
        df_pred['is_weekend'] = df_pred['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
        
        # Vectorized time encoding
        conditions = [
            (df_pred['hour'] >= 5) & (df_pred['hour'] < 12),
            (df_pred['hour'] >= 12) & (df_pred['hour'] < 17),
            (df_pred['hour'] >= 17) & (df_pred['hour'] < 21)
        ]
        choices = [2, 0, 1]  # Morning, Afternoon, Evening
        df_pred['time_of_day_encoded'] = np.select(conditions, choices, default=3)  # Night
        
        df_pred['day_of_week_encoded'] = df_pred['scheduled_arrival_time'].dt.dayofweek
        
        # Vectorized season encoding
        month = df_pred['scheduled_arrival_time'].dt.month
        season_conditions = [
            month.isin([12, 1, 2]),
            month.isin([3, 4, 5]),
            month.isin([6, 7, 8])
        ]
        season_choices = [3, 2, 1]  # Winter, Spring, Summer
        df_pred['season_encoded'] = np.select(season_conditions, season_choices, default=0)  # Autumn
        
        # Default values for missing features
        df_pred['scheduled_travel_time_minutes'] = 60
        df_pred['distance_between_stations_km'] = 50
        df_pred['avg_speed_kmh'] = 65
        df_pred['route_complexity'] = 2
        df_pred['departure_delay_minutes'] = 0
        
        # Vectorized time priority
        rush_hour_condition = ((df_pred['hour'] >= 7) & (df_pred['hour'] <= 10)) | \
                             ((df_pred['hour'] >= 17) & (df_pred['hour'] <= 20))
        normal_hour_condition = (df_pred['hour'] >= 6) & (df_pred['hour'] <= 22)
        
        df_pred['time_priority'] = np.where(rush_hour_condition, 1,
                                          np.where(normal_hour_condition, 2, 3))
        
        # Vectorized train type encoding
        df_pred['train_type_encoded'] = df_pred['train_type'].map(self.train_type_mapping).fillna(5)
        
        # Vectorized station encoding
        df_pred['from_station_code_encoded'] = pd.Categorical(df_pred['station_code']).codes
        df_pred['to_station_code_encoded'] = df_pred['from_station_code_encoded']
        
        try:
            # Prepare feature matrix efficiently
            feature_cols = [
                'departure_delay_minutes', 'scheduled_travel_time_minutes',
                'distance_between_stations_km', 'train_priority', 'time_priority',
                'is_weekend', 'avg_speed_kmh', 'route_complexity',
                'train_type_encoded', 'day_of_week_encoded', 'time_of_day_encoded',
                'season_encoded', 'from_station_code_encoded', 'to_station_code_encoded'
            ]
            
            # Create feature matrix
            X = df_pred[feature_cols].copy()
            
            # Ensure all required columns are present
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            
            # Select features in correct order
            X = X[self.feature_columns]
            
            # Batch prediction
            predictions = self.delay_model.predict(X)
            df['predicted_delay_minutes'] = predictions
            
            print(f"✅ Predicted delays for {len(df)} trains")
            print(f"   Average predicted delay: {np.mean(predictions):.2f} minutes")
            
        except Exception as e:
            print(f"⚠️ Error in delay prediction: {e}")
            df['predicted_delay_minutes'] = 0
        
        return df
    
    def detect_conflicts_optimized(self, df: pd.DataFrame, time_window_minutes: int = 30, 
                                 max_conflicts: int = 100) -> List[OptimizedConflict]:
        """Optimized conflict detection with early stopping"""
        print(f"🔍 Detecting conflicts (max {max_conflicts}) with optimized algorithm...")
        
        # Create adjusted arrival times
        df_adjusted = df.copy()
        df_adjusted['predicted_arrival_time'] = (
            df_adjusted['scheduled_arrival_time'] + 
            pd.to_timedelta(df_adjusted['predicted_delay_minutes'], unit='minutes')
        )
        
        conflicts = []
        stations = df_adjusted['station_code'].unique()
        
        # Process stations in parallel for better performance
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = []
            
            for station in stations[:20]:  # Limit to first 20 stations for demo
                if len(conflicts) >= max_conflicts:
                    break
                    
                future = executor.submit(
                    self._detect_station_conflicts_optimized,
                    df_adjusted[df_adjusted['station_code'] == station],
                    station, time_window_minutes
                )
                futures.append(future)
            
            # Collect results
            for future in concurrent.futures.as_completed(futures):
                try:
                    station_conflicts = future.result()
                    conflicts.extend(station_conflicts)
                    
                    # Early stopping if we have enough conflicts
                    if len(conflicts) >= max_conflicts:
                        break
                        
                except Exception as e:
                    print(f"Error processing station: {e}")
        
        # Sort by severity and limit results
        conflicts.sort(key=lambda x: {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}[x.severity])
        conflicts = conflicts[:max_conflicts]
        
        print(f"✅ Found {len(conflicts)} conflicts (limited to {max_conflicts})")
        return conflicts
    
    def _detect_station_conflicts_optimized(self, station_trains: pd.DataFrame, 
                                          station: str, time_window_minutes: int) -> List[OptimizedConflict]:
        """Optimized conflict detection for a single station"""
        if len(station_trains) < 2:
            return []
        
        conflicts = []
        station_trains = station_trains.sort_values('predicted_arrival_time').reset_index(drop=True)
        
        # Use sliding window approach instead of nested loops
        for i in range(len(station_trains) - 1):
            train1 = station_trains.iloc[i]
            
            # Only check trains within the time window
            j = i + 1
            while j < len(station_trains):
                train2 = station_trains.iloc[j]
                
                time_diff = (train2['predicted_arrival_time'] - train1['predicted_arrival_time']).total_seconds() / 60
                
                # Break if outside time window (since trains are sorted)
                if time_diff > time_window_minutes:
                    break
                
                # Create conflict
                conflict = self._create_conflict_object(train1, train2, station, time_diff)
                conflicts.append(conflict)
                
                j += 1
        
        return conflicts
    
    def _create_conflict_object(self, train1: pd.Series, train2: pd.Series, 
                              station: str, time_diff: float) -> OptimizedConflict:
        """Create conflict object efficiently"""
        conflict_id = f"OPT_{station}_{train1['train_number']}_{train2['train_number']}"
        
        trains_involved = [
            {
                'train_number': train1['train_number'],
                'name': train1.get('train_name', f"Train {train1['train_number']}"),
                'scheduled_arrival': train1['scheduled_arrival_time'],
                'predicted_arrival': train1['predicted_arrival_time'],
                'predicted_delay': train1['predicted_delay_minutes'],
                'priority': self.get_train_priority(train1['train_number']),
                'train_type': self.classify_train_by_number(train1['train_number'])
            },
            {
                'train_number': train2['train_number'],
                'name': train2.get('train_name', f"Train {train2['train_number']}"),
                'scheduled_arrival': train2['scheduled_arrival_time'],
                'predicted_arrival': train2['predicted_arrival_time'],
                'predicted_delay': train2['predicted_delay_minutes'],
                'priority': self.get_train_priority(train2['train_number']),
                'train_type': self.classify_train_by_number(train2['train_number'])
            }
        ]
        
        severity = self._assess_conflict_severity(trains_involved, time_diff)
        
        return OptimizedConflict(
            conflict_id=conflict_id,
            station_code=station,
            station_name=train1.get('station_name', station),
            time_window=f"{train1['predicted_arrival_time'].strftime('%H:%M')} - {train2['predicted_arrival_time'].strftime('%H:%M')}",
            trains_involved=trains_involved,
            conflict_type="predicted_based",
            severity=severity,
            predicted_delays={
                str(train1['train_number']): train1['predicted_delay_minutes'],
                str(train2['train_number']): train2['predicted_delay_minutes']
            },
            resolution_required=severity in ['critical', 'high'],
            estimated_impact=self._estimate_impact(trains_involved, time_diff)
        )
    
    def _assess_conflict_severity(self, trains_involved: List[Dict], time_diff_minutes: float) -> str:
        """Assess conflict severity"""
        priorities = [train['priority'] for train in trains_involved]
        min_priority = min(priorities)
        
        if min_priority == 1 and time_diff_minutes < 5:
            return "critical"
        elif min_priority == 1 or time_diff_minutes < 3:
            return "high"
        elif min_priority == 2 or time_diff_minutes < 10:
            return "medium"
        else:
            return "low"
    
    def _estimate_impact(self, trains_involved: List[Dict], time_diff_minutes: float) -> Dict:
        """Estimate conflict impact"""
        passenger_capacity = {
            'Express/Superfast': 1200, 'Suburban/Local': 1500,
            'Passenger/MEMU/DEMU': 800, 'Special': 1000, 'Other': 800
        }
        
        total_passengers = sum(passenger_capacity.get(train['train_type'], 800) for train in trains_involved)
        high_priority_trains = sum(1 for train in trains_involved if train['priority'] == 1)
        
        return {
            'trains_affected': len(trains_involved),
            'high_priority_trains': high_priority_trains,
            'estimated_passengers': total_passengers,
            'potential_delay_propagation': time_diff_minutes * 0.5,
            'economic_impact': total_passengers * time_diff_minutes * 0.1
        }
    
    def resolve_conflicts_batch(self, conflicts: List[OptimizedConflict], 
                               max_resolutions: int = 50) -> Dict[str, Dict]:
        """Batch conflict resolution with limits"""
        print(f"🧠 Resolving up to {max_resolutions} conflicts...")
        
        # Prioritize critical and high severity conflicts
        priority_conflicts = [c for c in conflicts if c.severity in ['critical', 'high']]
        other_conflicts = [c for c in conflicts if c.severity not in ['critical', 'high']]
        
        # Process priority conflicts first
        conflicts_to_resolve = priority_conflicts[:max_resolutions]
        if len(conflicts_to_resolve) < max_resolutions:
            remaining = max_resolutions - len(conflicts_to_resolve)
            conflicts_to_resolve.extend(other_conflicts[:remaining])
        
        solutions = {}
        for conflict in conflicts_to_resolve:
            solution = self._generate_quick_solution(conflict)
            solutions[conflict.conflict_id] = solution
        
        print(f"✅ Generated {len(solutions)} solutions")
        return solutions
    
    def _generate_quick_solution(self, conflict: OptimizedConflict) -> Dict:
        """Generate quick solution for conflict"""
        trains = conflict.trains_involved
        trains_sorted = sorted(trains, key=lambda x: x['priority'])
        
        if len(trains) == 2:
            high_priority = trains_sorted[0]
            low_priority = trains_sorted[1]
            
            solution = {
                'conflict_id': conflict.conflict_id,
                'station': conflict.station_name,
                'severity': conflict.severity,
                'resolution_strategy': 'Priority-based Sequencing',
                'train_actions': {
                    str(high_priority['train_number']): {
                        'action': 'Proceed as scheduled',
                        'delay_adjustment': 0,
                        'track_assignment': 'Main line'
                    },
                    str(low_priority['train_number']): {
                        'action': 'Hold at previous station',
                        'delay_adjustment': 8,
                        'track_assignment': 'Siding'
                    }
                },
                'expected_outcomes': {
                    'conflict_resolved': True,
                    'total_delay_adjustment': 8,
                    'safety_score': 'High'
                }
            }
        else:
            solution = {
                'conflict_id': conflict.conflict_id,
                'resolution_strategy': 'Multi-train coordination required',
                'status': 'Requires manual review'
            }
        
        return solution

def create_optimized_conflict_app():
    """Create optimized Streamlit app with pagination and filtering"""
    st.title("🚆 Optimized Train Conflict Detection System")
    st.markdown("*High-Performance ML + CSP with Smart Limits*")
    
    # Initialize system
    @st.cache_resource
    def load_optimized_system():
        return OptimizedConflictDetectionSystem()
    
    system = load_optimized_system()
    
    # Load data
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
    
    st.success(f"✅ {stations_message}")
    
    # Process dataframe
    processed_df = process_dataframe(df.copy())
    if processed_df is None:
        st.error("Failed to process train data.")
        return
    
    # Performance settings
    st.sidebar.header("⚙️ Performance Settings")
    max_records = st.sidebar.slider("Max Records to Process", 100, 5000, 1000)
    max_conflicts = st.sidebar.slider("Max Conflicts to Detect", 10, 200, 50)
    max_resolutions = st.sidebar.slider("Max Resolutions to Generate", 5, 100, 25)
    
    # Limit data for performance
    if len(processed_df) > max_records:
        processed_df = processed_df.head(max_records)
        st.info(f"📊 Processing first {max_records} records for performance")
    
    # Data overview
    st.subheader("📊 Data Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Trains", len(processed_df['train_number'].unique()))
    with col2:
        st.metric("Stations", len(processed_df['station_code'].unique()))
    with col3:
        st.metric("Records", len(processed_df))
    
    # Step 1: Predict Delays
    st.subheader("🔮 Step 1: Optimized Delay Prediction")
    
    if st.button("Predict Delays (Vectorized)", type="primary"):
        with st.spinner("Running vectorized delay prediction..."):
            df_with_predictions = system.predict_train_delays_vectorized(processed_df)
        
        st.success("✅ Predictions completed!")
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Delay", f"{df_with_predictions['predicted_delay_minutes'].mean():.1f} min")
        with col2:
            st.metric("Max Delay", f"{df_with_predictions['predicted_delay_minutes'].max():.1f} min")
        with col3:
            delayed = len(df_with_predictions[df_with_predictions['predicted_delay_minutes'] > 5])
            st.metric("Delayed Trains", delayed)
        
        st.session_state.df_with_predictions = df_with_predictions
    
    # Step 2: Detect Conflicts
    if 'df_with_predictions' in st.session_state:
        st.subheader("🚨 Step 2: Optimized Conflict Detection")
        
        time_window = st.slider("Detection Window (minutes)", 5, 60, 30)
        
        if st.button("Detect Conflicts (Optimized)", type="primary"):
            with st.spinner(f"Detecting up to {max_conflicts} conflicts..."):
                conflicts = system.detect_conflicts_optimized(
                    st.session_state.df_with_predictions, 
                    time_window, 
                    max_conflicts
                )
            
            st.session_state.conflicts = conflicts
            st.success(f"✅ Found {len(conflicts)} conflicts")
            
            # Conflict summary
            if conflicts:
                severity_counts = {}
                for conflict in conflicts:
                    severity_counts[conflict.severity] = severity_counts.get(conflict.severity, 0) + 1
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Critical", severity_counts.get('critical', 0))
                with col2:
                    st.metric("High", severity_counts.get('high', 0))
                with col3:
                    st.metric("Medium", severity_counts.get('medium', 0))
                with col4:
                    st.metric("Low", severity_counts.get('low', 0))
    
    # Step 3: Display Conflicts with Pagination
    if 'conflicts' in st.session_state and st.session_state.conflicts:
        st.subheader("📋 Detected Conflicts")
        
        conflicts = st.session_state.conflicts
        
        # Pagination
        conflicts_per_page = 10
        total_pages = (len(conflicts) - 1) // conflicts_per_page + 1
        page = st.selectbox("Page", range(1, total_pages + 1))
        
        start_idx = (page - 1) * conflicts_per_page
        end_idx = min(start_idx + conflicts_per_page, len(conflicts))
        page_conflicts = conflicts[start_idx:end_idx]
        
        # Display conflicts
        for i, conflict in enumerate(page_conflicts, start_idx + 1):
            with st.expander(f"🚦 Conflict {i}: {conflict.station_name} - {conflict.severity.upper()}", 
                           expanded=conflict.severity in ['critical', 'high']):
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Station:** {conflict.station_name}")
                    st.write(f"**Time Window:** {conflict.time_window}")
                    st.write(f"**Severity:** {conflict.severity}")
                
                with col2:
                    st.write("**Trains Involved:**")
                    for train in conflict.trains_involved:
                        st.write(f"- {train['name']} (Priority: {train['priority']})")
                        st.write(f"  Delay: {train['predicted_delay']:.1f} min")
        
        st.info(f"Showing {start_idx + 1}-{end_idx} of {len(conflicts)} conflicts")
        
        # Step 4: Resolve Conflicts
        st.subheader("🧠 Step 3: Batch Conflict Resolution")
        
        if st.button("Generate Solutions (Batch)", type="primary"):
            with st.spinner(f"Generating up to {max_resolutions} solutions..."):
                solutions = system.resolve_conflicts_batch(conflicts, max_resolutions)
            
            st.session_state.solutions = solutions
            st.success(f"✅ Generated {len(solutions)} solutions")
        
        # Display solutions
        if 'solutions' in st.session_state:
            st.subheader("🎯 Resolution Solutions")
            
            solutions = st.session_state.solutions
            for conflict_id, solution in list(solutions.items())[:10]:  # Show first 10
                with st.expander(f"Solution: {conflict_id}", expanded=False):
                    st.write(f"**Strategy:** {solution.get('resolution_strategy', 'N/A')}")
                    
                    if 'train_actions' in solution:
                        st.write("**Actions:**")
                        for train_num, action in solution['train_actions'].items():
                            st.write(f"- Train {train_num}: {action['action']}")
                    
                    if 'expected_outcomes' in solution:
                        outcomes = solution['expected_outcomes']
                        st.write(f"**Expected Delay Adjustment:** {outcomes.get('total_delay_adjustment', 0)} min")

if __name__ == "__main__":
    create_optimized_conflict_app()
