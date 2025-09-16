import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
import pickle
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json

# Import existing utilities
from data_utils import load_train_data, load_stations_data, process_dataframe

@dataclass
class EnhancedConflict:
    """Enhanced conflict with ML predictions and detailed analysis"""
    conflict_id: str
    station_code: str
    station_name: str
    time_window: str
    trains_involved: List[Dict]
    conflict_type: str  # "schedule_based", "predicted_based", "both"
    severity: str  # "critical", "high", "medium", "low"
    predicted_delays: Dict[str, float]  # train_id -> predicted_delay
    resolution_required: bool
    estimated_impact: Dict  # passengers_affected, delay_propagation, etc.

class EnhancedConflictDetectionSystem:
    """
    Enhanced conflict detection system that integrates:
    1. Existing schedule-based conflict detection
    2. ML-based delay prediction
    3. CSP-based conflict resolution
    """
    
    def __init__(self, model_path: str = 'improved_train_delay_model.pkl'):
        self.delay_model = None
        self.feature_columns = []
        self.load_delay_model(model_path)
        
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
    
    def classify_train_by_number(self, train_number):
        """Classify train type based on first digit (Indian Railways system)"""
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
    
    def get_train_priority(self, train_number):
        """Get train priority based on train number classification"""
        if pd.isna(train_number):
            return 2  # Medium priority
        
        first_digit = str(train_number)[0]
        
        if first_digit in ['1', '2']:  # Express/Superfast
            return 1  # High priority
        elif first_digit in ['5', '6']:  # Passenger/MEMU/DEMU
            return 3  # Low priority
        elif first_digit == '0':  # Special
            return 1  # High priority
        elif first_digit == '8':  # Luxury/Reserved Special
            return 1  # High priority
        else:  # Suburban/Local and Others
            return 2  # Medium priority
    
    def predict_train_delays(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict delays for all trains using the ML model"""
        if not self.delay_model:
            print("⚠️ No delay model available. Using zero delays.")
            df['predicted_delay_minutes'] = 0
            return df
        
        print("🔮 Predicting delays using ML model...")
        
        # Create a copy for processing
        df_pred = df.copy()
        
        # Add train classification
        df_pred['train_type'] = df_pred['train_number'].apply(self.classify_train_by_number)
        df_pred['train_priority'] = df_pred['train_number'].apply(self.get_train_priority)
        
        # Add time-based features
        df_pred['day_of_week'] = df_pred['scheduled_arrival_time'].dt.day_name()
        df_pred['hour'] = df_pred['scheduled_arrival_time'].dt.hour
        df_pred['is_weekend'] = df_pred['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
        
        # Time of day encoding
        def encode_time_of_day(hour):
            if 5 <= hour < 12:
                return 2  # Morning
            elif 12 <= hour < 17:
                return 0  # Afternoon
            elif 17 <= hour < 21:
                return 1  # Evening
            else:
                return 3  # Night
        
        df_pred['time_of_day_encoded'] = df_pred['hour'].apply(encode_time_of_day)
        df_pred['day_of_week_encoded'] = df_pred['scheduled_arrival_time'].dt.dayofweek
        
        # Season encoding
        def encode_season(month):
            if month in [12, 1, 2]:
                return 3  # Winter
            elif month in [3, 4, 5]:
                return 2  # Spring
            elif month in [6, 7, 8]:
                return 1  # Summer
            else:
                return 0  # Autumn
        
        df_pred['season_encoded'] = df_pred['scheduled_arrival_time'].dt.month.apply(encode_season)
        
        # Calculate travel time and distance estimates
        df_pred['scheduled_travel_time_minutes'] = 60  # Default
        df_pred['distance_between_stations_km'] = 50   # Default
        df_pred['avg_speed_kmh'] = 65  # Default
        df_pred['route_complexity'] = 2  # Medium
        
        # Time priority
        def get_time_priority(hour):
            if 7 <= hour <= 10 or 17 <= hour <= 20:  # Rush hours
                return 1
            elif 6 <= hour <= 22:  # Normal hours
                return 2
            else:  # Off-peak
                return 3
        
        df_pred['time_priority'] = df_pred['hour'].apply(get_time_priority)
        
        # Encode train type
        df_pred['train_type_encoded'] = df_pred['train_type'].map(self.train_type_mapping).fillna(5)
        
        # Station code encoding (simplified)
        df_pred['from_station_code_encoded'] = pd.Categorical(df_pred['station_code']).codes
        df_pred['to_station_code_encoded'] = pd.Categorical(df_pred['station_code']).codes
        
        # Current departure delay (assume minimal)
        df_pred['departure_delay_minutes'] = df_pred.get('departure_delay_in_minutes', 0).fillna(0)
        
        # Prepare feature matrix
        try:
            feature_data = []
            for _, row in df_pred.iterrows():
                features = {
                    'departure_delay_minutes': row['departure_delay_minutes'],
                    'scheduled_travel_time_minutes': row['scheduled_travel_time_minutes'],
                    'distance_between_stations_km': row['distance_between_stations_km'],
                    'train_priority': row['train_priority'],
                    'time_priority': row['time_priority'],
                    'is_weekend': row['is_weekend'],
                    'avg_speed_kmh': row['avg_speed_kmh'],
                    'route_complexity': row['route_complexity'],
                    'train_type_encoded': row['train_type_encoded'],
                    'day_of_week_encoded': row['day_of_week_encoded'],
                    'time_of_day_encoded': row['time_of_day_encoded'],
                    'season_encoded': row['season_encoded'],
                    'from_station_code_encoded': row['from_station_code_encoded'],
                    'to_station_code_encoded': row['to_station_code_encoded']
                }
                feature_data.append(features)
            
            # Create feature DataFrame
            feature_df = pd.DataFrame(feature_data)
            
            # Ensure all required columns are present
            for col in self.feature_columns:
                if col not in feature_df.columns:
                    feature_df[col] = 0
            
            # Select only the required features in the correct order
            X = feature_df[self.feature_columns]
            
            # Make predictions
            predictions = self.delay_model.predict(X)
            df['predicted_delay_minutes'] = predictions
            
            print(f"✅ Predicted delays for {len(df)} trains")
            print(f"   Average predicted delay: {np.mean(predictions):.2f} minutes")
            print(f"   Delay range: {np.min(predictions):.2f} to {np.max(predictions):.2f} minutes")
            
        except Exception as e:
            print(f"⚠️ Error in delay prediction: {e}")
            df['predicted_delay_minutes'] = 0
        
        return df
    
    def detect_schedule_conflicts(self, df: pd.DataFrame, time_window_minutes: int = 30) -> List[Dict]:
        """Detect conflicts based on original scheduled times"""
        from data_utils import detect_train_traffic
        return detect_train_traffic(df, time_window_minutes)
    
    def detect_predicted_conflicts(self, df: pd.DataFrame, time_window_minutes: int = 30) -> List[EnhancedConflict]:
        """Detect conflicts using ML-predicted arrival times (Optimized)"""
        print(f"🔍 Detecting conflicts with predicted delays...")
        
        # Create adjusted arrival times
        df_adjusted = df.copy()
        df_adjusted['predicted_arrival_time'] = (
            df_adjusted['scheduled_arrival_time'] + 
            pd.to_timedelta(df_adjusted['predicted_delay_minutes'], unit='minutes')
        )
        
        # Pre-compute train metadata to avoid repeated calculations
        df_adjusted['train_priority'] = df_adjusted['train_number'].apply(self.get_train_priority)
        df_adjusted['train_type'] = df_adjusted['train_number'].apply(self.classify_train_by_number)
        
        conflicts = []
        stations = df_adjusted['station_code'].unique()
        total_stations = len(stations)
        
        print(f"Processing {total_stations} stations...")
        
        for station_idx, station in enumerate(stations):
            if station_idx % 50 == 0:  # Progress indicator
                print(f"  Progress: {station_idx}/{total_stations} stations processed")
            
            station_trains = df_adjusted[df_adjusted['station_code'] == station].copy()
            
            if len(station_trains) < 2:
                continue  # Skip stations with less than 2 trains
            
            # Sort by predicted arrival time
            station_trains = station_trains.sort_values('predicted_arrival_time').reset_index(drop=True)
            
            # Optimized conflict detection using sliding window approach
            conflicts.extend(self._detect_station_conflicts_optimized(
                station_trains, station, time_window_minutes
            ))
        
        print(f"✅ Found {len(conflicts)} predicted conflicts")
        return conflicts
    
    def _detect_station_conflicts_optimized(self, station_trains: pd.DataFrame, station: str, time_window_minutes: int) -> List[EnhancedConflict]:
        """Optimized conflict detection for a single station using sliding window"""
        conflicts = []
        n_trains = len(station_trains)
        
        # Convert to list for faster access
        trains_list = station_trains.to_dict('records')
        
        for i in range(n_trains):
            train1 = trains_list[i]
            train1_time = train1['predicted_arrival_time']
            
            # Only check trains within the time window (sliding window optimization)
            j = i + 1
            while j < n_trains:
                train2 = trains_list[j]
                train2_time = train2['predicted_arrival_time']
                
                time_diff_minutes = (train2_time - train1_time).total_seconds() / 60
                
                # If time difference exceeds window, no more conflicts for this train1
                if time_diff_minutes > time_window_minutes:
                    break
                
                # Found a conflict
                conflict = self._create_conflict_object(
                    train1, train2, station, time_diff_minutes
                )
                conflicts.append(conflict)
                
                j += 1
        
        return conflicts
    
    def _create_conflict_object(self, train1: dict, train2: dict, station: str, time_diff_minutes: float) -> EnhancedConflict:
        """Create conflict object efficiently"""
        conflict_id = f"PRED_{station}_{train1['train_number']}_{train2['train_number']}"
        
        trains_involved = [
            {
                'train_number': train1['train_number'],
                'name': train1.get('train_name', f"Train {train1['train_number']}"),
                'scheduled_arrival': train1['scheduled_arrival_time'],
                'predicted_arrival': train1['predicted_arrival_time'],
                'predicted_delay': train1['predicted_delay_minutes'],
                'priority': train1['train_priority'],
                'train_type': train1['train_type']
            },
            {
                'train_number': train2['train_number'],
                'name': train2.get('train_name', f"Train {train2['train_number']}"),
                'scheduled_arrival': train2['scheduled_arrival_time'],
                'predicted_arrival': train2['predicted_arrival_time'],
                'predicted_delay': train2['predicted_delay_minutes'],
                'priority': train2['train_priority'],
                'train_type': train2['train_type']
            }
        ]
        
        # Assess severity
        severity = self._assess_conflict_severity(trains_involved, time_diff_minutes)
        
        return EnhancedConflict(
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
            estimated_impact=self._estimate_impact(trains_involved, time_diff_minutes)
        )
    
    def _assess_conflict_severity(self, trains_involved: List[Dict], time_diff_minutes: float) -> str:
        """Assess the severity of a conflict"""
        # Get priorities
        priorities = [train['priority'] for train in trains_involved]
        min_priority = min(priorities)  # Lower number = higher priority
        
        # Critical: High priority trains with <5 min gap
        if min_priority == 1 and time_diff_minutes < 5:
            return "critical"
        
        # High: High priority trains or very close timing
        if min_priority == 1 or time_diff_minutes < 3:
            return "high"
        
        # Medium: Medium priority or moderate timing
        if min_priority == 2 or time_diff_minutes < 10:
            return "medium"
        
        # Low: Low priority trains with reasonable gap
        return "low"
    
    def _estimate_impact(self, trains_involved: List[Dict], time_diff_minutes: float) -> Dict:
        """Estimate the impact of a conflict"""
        # Simplified impact estimation
        total_trains = len(trains_involved)
        high_priority_trains = sum(1 for train in trains_involved if train['priority'] == 1)
        
        # Estimate passengers affected (simplified)
        passenger_capacity = {
            'Express/Superfast': 1200,
            'Suburban/Local': 1500,
            'Passenger/MEMU/DEMU': 800,
            'Special': 1000,
            'Other': 800
        }
        
        total_passengers = sum(passenger_capacity.get(train['train_type'], 800) for train in trains_involved)
        
        return {
            'trains_affected': total_trains,
            'high_priority_trains': high_priority_trains,
            'estimated_passengers': total_passengers,
            'potential_delay_propagation': time_diff_minutes * 0.5,  # Simplified
            'economic_impact': total_passengers * time_diff_minutes * 0.1  # Rs per minute per passenger
        }
    
    def resolve_conflicts_with_csp(self, conflicts: List[EnhancedConflict]) -> Dict[str, Dict]:
        """Resolve conflicts using CSP approach"""
        print(f"🧠 Resolving {len(conflicts)} conflicts using CSP...")
        
        solutions = {}
        
        for conflict in conflicts:
            print(f"\n🚦 Resolving: {conflict.conflict_id}")
            print(f"   Station: {conflict.station_name}")
            print(f"   Severity: {conflict.severity}")
            print(f"   Trains: {[train['train_number'] for train in conflict.trains_involved]}")
            
            solution = self._generate_csp_solution(conflict)
            solutions[conflict.conflict_id] = solution
        
        return solutions
    
    def _generate_csp_solution(self, conflict: EnhancedConflict) -> Dict:
        """Generate CSP solution for a specific conflict"""
        trains = conflict.trains_involved
        
        # Sort trains by priority (lower number = higher priority)
        trains_sorted = sorted(trains, key=lambda x: x['priority'])
        
        solution = {
            'conflict_id': conflict.conflict_id,
            'station': conflict.station_name,
            'severity': conflict.severity,
            'resolution_strategy': '',
            'train_actions': {},
            'expected_outcomes': {},
            'implementation_steps': []
        }
        
        if len(trains) == 2:
            high_priority_train = trains_sorted[0]
            low_priority_train = trains_sorted[1]
            
            # Strategy selection based on priority difference and timing
            if high_priority_train['priority'] < low_priority_train['priority']:
                # Clear priority difference
                solution['resolution_strategy'] = 'Priority-based Sequencing'
                
                solution['train_actions'][str(high_priority_train['train_number'])] = {
                    'action': 'Proceed as scheduled',
                    'delay_adjustment': 0,
                    'track_assignment': 'Main line',
                    'signal_priority': 'Green'
                }
                
                solution['train_actions'][str(low_priority_train['train_number'])] = {
                    'action': 'Hold at previous station',
                    'delay_adjustment': 8,  # 8-minute hold
                    'track_assignment': 'Siding (if available)',
                    'signal_priority': 'Red until clear'
                }
                
                solution['implementation_steps'] = [
                    f"1. Signal {high_priority_train['train_number']} to proceed",
                    f"2. Hold {low_priority_train['train_number']} at previous station",
                    f"3. Release {low_priority_train['train_number']} after 8-minute gap",
                    "4. Monitor for cascade effects"
                ]
                
            else:
                # Same priority - use timing-based resolution
                solution['resolution_strategy'] = 'Time-slot Optimization'
                
                # Earlier train gets priority
                earlier_train = trains_sorted[0] if trains_sorted[0]['predicted_arrival'] < trains_sorted[1]['predicted_arrival'] else trains_sorted[1]
                later_train = trains_sorted[1] if earlier_train == trains_sorted[0] else trains_sorted[0]
                
                solution['train_actions'][str(earlier_train['train_number'])] = {
                    'action': 'Maintain schedule',
                    'delay_adjustment': 0,
                    'track_assignment': 'Main line',
                    'signal_priority': 'Green'
                }
                
                solution['train_actions'][str(later_train['train_number'])] = {
                    'action': 'Minor speed adjustment',
                    'delay_adjustment': 5,
                    'track_assignment': 'Main line',
                    'signal_priority': 'Caution'
                }
                
                solution['implementation_steps'] = [
                    f"1. {earlier_train['train_number']} maintains current schedule",
                    f"2. {later_train['train_number']} reduces speed by 10 km/h",
                    "3. Monitor 5-minute separation",
                    "4. Resume normal speed after clearance"
                ]
        
        # Calculate expected outcomes
        total_delay_before = sum(train['predicted_delay'] for train in trains)
        total_delay_after = sum(action.get('delay_adjustment', 0) for action in solution['train_actions'].values())
        
        solution['expected_outcomes'] = {
            'conflict_resolved': True,
            'total_delay_before': total_delay_before,
            'total_delay_after': total_delay_after,
            'delay_improvement': total_delay_before - total_delay_after,
            'safety_score': 'High',
            'efficiency_score': 'Good' if total_delay_after < total_delay_before else 'Fair'
        }
        
        return solution

def create_enhanced_conflict_app():
    """Create the enhanced Streamlit app"""
    st.title("🚆 Enhanced Train Conflict Detection & Resolution System")
    st.markdown("*Powered by ML Delay Prediction + CSP Conflict Resolution*")
    
    # Initialize the system
    @st.cache_resource
    def load_conflict_system():
        return EnhancedConflictDetectionSystem()
    
    conflict_system = load_conflict_system()
    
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
    
    st.subheader("📊 Data Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Trains", len(processed_df['train_number'].unique()))
    with col2:
        st.metric("Total Stations", len(processed_df['station_code'].unique()))
    with col3:
        st.metric("Total Records", len(processed_df))
    
    # Step 1: Predict Delays
    st.subheader("🔮 Step 1: ML-Based Delay Prediction")
    
    if st.button("Predict Train Delays", type="primary"):
        with st.spinner("Predicting delays using ML model..."):
            df_with_predictions = conflict_system.predict_train_delays(processed_df)
        
        st.success("✅ Delay predictions completed!")
        
        # Show prediction summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Predicted Delay", f"{df_with_predictions['predicted_delay_minutes'].mean():.1f} min")
        with col2:
            st.metric("Max Predicted Delay", f"{df_with_predictions['predicted_delay_minutes'].max():.1f} min")
        with col3:
            delayed_trains = len(df_with_predictions[df_with_predictions['predicted_delay_minutes'] > 5])
            st.metric("Trains with >5min Delay", delayed_trains)
        with col4:
            critical_delays = len(df_with_predictions[df_with_predictions['predicted_delay_minutes'] > 30])
            st.metric("Critical Delays (>30min)", critical_delays)
        
        # Store in session state
        st.session_state.df_with_predictions = df_with_predictions
    
    # Step 2: Detect Conflicts
    if 'df_with_predictions' in st.session_state:
        st.subheader("🚨 Step 2: Enhanced Conflict Detection")
        
        time_window = st.slider("Conflict Detection Window (minutes)", 5, 60, 30)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Detect Schedule-Based Conflicts"):
                schedule_conflicts = conflict_system.detect_schedule_conflicts(
                    st.session_state.df_with_predictions, time_window
                )
                st.session_state.schedule_conflicts = schedule_conflicts
                st.info(f"Found {len(schedule_conflicts)} schedule-based conflicts")
        
        with col2:
            if st.button("Detect Prediction-Based Conflicts"):
                with st.spinner("Analyzing predicted conflicts... This may take a moment for large datasets."):
                    # Add progress bar
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Update progress during detection
                    predicted_conflicts = conflict_system.detect_predicted_conflicts(
                        st.session_state.df_with_predictions, time_window
                    )
                    
                    progress_bar.progress(100)
                    status_text.text("Conflict detection completed!")
                    
                st.session_state.predicted_conflicts = predicted_conflicts
                st.success(f"✅ Found {len(predicted_conflicts)} prediction-based conflicts")
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
        
        # Display conflicts comparison
        if 'schedule_conflicts' in st.session_state and 'predicted_conflicts' in st.session_state:
            st.subheader("📋 Conflict Analysis")
            
            tab1, tab2, tab3 = st.tabs(["Schedule Conflicts", "Predicted Conflicts", "Comparison"])
            
            with tab1:
                if st.session_state.schedule_conflicts:
                    schedule_df = pd.DataFrame([
                        {
                            'Station': conflict['station'],
                            'Time Window': conflict['time_window'],
                            'Trains': ', '.join([f"{t['name']} ({t['train_no']})" for t in conflict['trains']]),
                            'Type': 'Schedule-based'
                        }
                        for conflict in st.session_state.schedule_conflicts
                    ])
                    st.dataframe(schedule_df, use_container_width=True)
                else:
                    st.success("No schedule-based conflicts detected!")
            
            with tab2:
                if st.session_state.predicted_conflicts:
                    predicted_df = pd.DataFrame([
                        {
                            'Station': conflict.station_name,
                            'Time Window': conflict.time_window,
                            'Trains': ', '.join([f"{t['name']} ({t['train_number']})" for t in conflict.trains_involved]),
                            'Severity': conflict.severity,
                            'Type': 'Prediction-based',
                            'Avg Delay': f"{np.mean(list(conflict.predicted_delays.values())):.1f} min"
                        }
                        for conflict in st.session_state.predicted_conflicts
                    ])
                    st.dataframe(predicted_df, use_container_width=True)
                else:
                    st.success("No prediction-based conflicts detected!")
            
            with tab3:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Schedule-Based Conflicts", len(st.session_state.schedule_conflicts))
                with col2:
                    st.metric("Prediction-Based Conflicts", len(st.session_state.predicted_conflicts))
                
                st.info("💡 Prediction-based conflicts show what will actually happen with ML-predicted delays, while schedule-based conflicts show planned schedule issues.")
    
    # Step 3: Resolve Conflicts
    if 'predicted_conflicts' in st.session_state and st.session_state.predicted_conflicts:
        st.subheader("🧠 Step 3: CSP-Based Conflict Resolution")
        
        if st.button("Generate Resolution Solutions", type="primary"):
            with st.spinner("Generating CSP solutions..."):
                solutions = conflict_system.resolve_conflicts_with_csp(st.session_state.predicted_conflicts)
            
            st.session_state.solutions = solutions
            st.success(f"✅ Generated solutions for {len(solutions)} conflicts!")
        
        # Display solutions with pagination and filtering
        if 'solutions' in st.session_state:
            st.subheader("🎯 Resolution Solutions")
            
            # Create solutions summary dashboard
            solutions = st.session_state.solutions
            total_conflicts = len(solutions)
            
            # Summary metrics
            severity_counts = {}
            strategy_counts = {}
            total_delay_improvement = 0
            
            for solution in solutions.values():
                severity = solution['severity']
                strategy = solution['resolution_strategy']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
                strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
                total_delay_improvement += solution['expected_outcomes'].get('delay_improvement', 0)
            
            # Display summary dashboard
            st.markdown("### 📊 Solutions Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Conflicts", total_conflicts)
            with col2:
                critical_high = severity_counts.get('critical', 0) + severity_counts.get('high', 0)
                st.metric("Critical/High Priority", critical_high)
            with col3:
                st.metric("Total Delay Saved", f"{total_delay_improvement:.1f} min")
            with col4:
                avg_improvement = total_delay_improvement / total_conflicts if total_conflicts > 0 else 0
                st.metric("Avg Improvement", f"{avg_improvement:.1f} min")
            
            # Severity breakdown
            if severity_counts:
                st.markdown("**Severity Distribution:**")
                severity_cols = st.columns(len(severity_counts))
                for i, (severity, count) in enumerate(severity_counts.items()):
                    with severity_cols[i]:
                        color = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}.get(severity, '⚪')
                        st.metric(f"{color} {severity.title()}", count)
            
            st.divider()
            
            # Filtering and search options
            st.markdown("### 🔍 Filter & Search Solutions")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                severity_filter = st.selectbox(
                    "Filter by Severity",
                    options=['All'] + list(severity_counts.keys()),
                    index=0
                )
            
            with col2:
                strategy_filter = st.selectbox(
                    "Filter by Strategy",
                    options=['All'] + list(strategy_counts.keys()),
                    index=0
                )
            
            with col3:
                search_term = st.text_input("Search by Station/Train", placeholder="Enter station code or train number")
            
            # Filter solutions based on criteria
            filtered_solutions = {}
            for conflict_id, solution in solutions.items():
                # Apply severity filter
                if severity_filter != 'All' and solution['severity'] != severity_filter:
                    continue
                
                # Apply strategy filter
                if strategy_filter != 'All' and solution['resolution_strategy'] != strategy_filter:
                    continue
                
                # Apply search filter
                if search_term:
                    search_lower = search_term.lower()
                    station_match = search_lower in solution['station'].lower()
                    train_match = any(search_lower in str(train_num).lower() 
                                    for train_num in solution['train_actions'].keys())
                    if not (station_match or train_match):
                        continue
                
                filtered_solutions[conflict_id] = solution
            
            # Pagination setup
            items_per_page = st.selectbox("Solutions per page", [10, 25, 50, 100], index=1)
            total_filtered = len(filtered_solutions)
            total_pages = max(1, (total_filtered + items_per_page - 1) // items_per_page)
            
            if total_filtered == 0:
                st.warning("No solutions match the current filters.")
            else:
                # Page navigation
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    current_page = st.number_input(
                        f"Page (1-{total_pages})",
                        min_value=1,
                        max_value=total_pages,
                        value=1,
                        key="solutions_page"
                    )
                
                st.info(f"Showing {total_filtered} of {total_conflicts} solutions (Page {current_page} of {total_pages})")
                
                # Calculate pagination slice
                start_idx = (current_page - 1) * items_per_page
                end_idx = min(start_idx + items_per_page, total_filtered)
                
                # Get current page items
                filtered_items = list(filtered_solutions.items())[start_idx:end_idx]
                
                # Display mode selection
                display_mode = st.radio(
                    "Display Mode",
                    ["Summary Table", "Detailed View"],
                    horizontal=True
                )
                
                if display_mode == "Summary Table":
                    # Create summary table
                    table_data = []
                    for conflict_id, solution in filtered_items:
                        outcomes = solution['expected_outcomes']
                        trains_involved = list(solution['train_actions'].keys())
                        
                        table_data.append({
                            'Conflict ID': conflict_id.split('_')[-2:],  # Show last 2 parts
                            'Station': solution['station'],
                            'Severity': solution['severity'],
                            'Strategy': solution['resolution_strategy'],
                            'Trains': ', '.join(trains_involved),
                            'Delay Before': f"{outcomes['total_delay_before']:.1f}m",
                            'Delay After': f"{outcomes['total_delay_after']:.1f}m",
                            'Improvement': f"{outcomes['delay_improvement']:.1f}m",
                            'Safety': outcomes['safety_score']
                        })
                    
                    if table_data:
                        summary_df = pd.DataFrame(table_data)
                        st.dataframe(summary_df, use_container_width=True, hide_index=True)
                        
                        # Export option
                        if st.button("📥 Export Current Page to CSV"):
                            csv = summary_df.to_csv(index=False)
                            st.download_button(
                                label="Download CSV",
                                data=csv,
                                file_name=f"conflict_solutions_page_{current_page}.csv",
                                mime="text/csv"
                            )
                
                else:  # Detailed View
                    for conflict_id, solution in filtered_items:
                        with st.expander(f"🚦 {conflict_id.split('_')[-2:]} - {solution['resolution_strategy']}", expanded=False):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**Conflict Details:**")
                                st.write(f"- Station: {solution['station']}")
                                st.write(f"- Severity: {solution['severity']}")
                                st.write(f"- Strategy: {solution['resolution_strategy']}")
                            
                            with col2:
                                st.write("**Expected Outcomes:**")
                                outcomes = solution['expected_outcomes']
                                st.write(f"- Delay Before: {outcomes['total_delay_before']:.1f} min")
                                st.write(f"- Delay After: {outcomes['total_delay_after']:.1f} min")
                                st.write(f"- Improvement: {outcomes['delay_improvement']:.1f} min")
                                st.write(f"- Safety Score: {outcomes['safety_score']}")
                            
                            st.write("**Train Actions:**")
                            for train_num, action in solution['train_actions'].items():
                                st.write(f"🚂 **Train {train_num}:**")
                                st.write(f"  - Action: {action['action']}")
                                st.write(f"  - Delay Adjustment: {action['delay_adjustment']} minutes")
                                st.write(f"  - Track: {action['track_assignment']}")
                                st.write(f"  - Signal: {action['signal_priority']}")
                            
                            st.write("**Implementation Steps:**")
                            for step in solution['implementation_steps']:
                                st.write(f"  {step}")
                
                # Page navigation buttons
                col1, col2, col3 = st.columns([1, 1, 1])
                with col1:
                    if current_page > 1:
                        if st.button("⬅️ Previous Page"):
                            st.session_state.solutions_page = current_page - 1
                            st.rerun()
                
                with col3:
                    if current_page < total_pages:
                        if st.button("Next Page ➡️"):
                            st.session_state.solutions_page = current_page + 1
                            st.rerun()

if __name__ == "__main__":
    create_enhanced_conflict_app()
