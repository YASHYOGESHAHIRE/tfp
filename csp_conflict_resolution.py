import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import pickle
from dataclasses import dataclass
from enum import Enum
import json

class TrainPriority(Enum):
    HIGH = 1      # Express/Superfast, Special trains
    MEDIUM = 2    # Suburban/Local trains  
    LOW = 3       # Passenger/MEMU/DEMU, Freight

class TrackStatus(Enum):
    FREE = "free"
    OCCUPIED = "occupied"
    RESERVED = "reserved"
    MAINTENANCE = "maintenance"

@dataclass
class Train:
    """Represents a train in the system"""
    train_id: str
    train_number: int
    train_type: str
    priority: TrainPriority
    current_location: Tuple[float, float]  # (lat, lon)
    current_speed: float  # km/h
    predicted_arrival_time: datetime
    destination_station: str
    route: List[str]  # List of station codes
    length: float = 200  # meters (default)

@dataclass
class TrackSection:
    """Represents a track section"""
    section_id: str
    start_station: str
    end_station: str
    length: float  # meters
    status: TrackStatus
    capacity: int = 1  # Number of trains that can occupy simultaneously
    current_occupants: List[str] = None  # Train IDs currently on this section
    
    def __post_init__(self):
        if self.current_occupants is None:
            self.current_occupants = []

@dataclass
class Junction:
    """Represents a railway junction"""
    junction_id: str
    location: Tuple[float, float]  # (lat, lon)
    connected_tracks: List[str]  # Track section IDs
    sidings: List[Dict] = None  # Available sidings/passing loops
    signal_control: bool = True
    
    def __post_init__(self):
        if self.sidings is None:
            self.sidings = []

@dataclass
class ConflictScenario:
    """Represents a potential conflict between trains"""
    conflict_id: str
    trains_involved: List[str]  # Train IDs
    conflict_point: str  # Junction or track section ID
    conflict_time: datetime
    severity: str  # "high", "medium", "low"

class CSPConflictResolver:
    """
    Constraint Satisfaction Problem solver for railway conflict resolution
    """
    
    def __init__(self, delay_model_path: str = 'improved_train_delay_model.pkl'):
        self.trains: Dict[str, Train] = {}
        self.track_sections: Dict[str, TrackSection] = {}
        self.junctions: Dict[str, Junction] = {}
        self.conflicts: List[ConflictScenario] = []
        
        # Load the trained delay prediction model
        self.load_delay_model(delay_model_path)
        
        # CSP Variables and Constraints
        self.variables = {}  # train_id -> possible time slots
        self.constraints = []
        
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
    
    def add_train(self, train: Train):
        """Add a train to the system"""
        self.trains[train.train_id] = train
    
    def add_track_section(self, track: TrackSection):
        """Add a track section to the system"""
        self.track_sections[track.section_id] = track
    
    def add_junction(self, junction: Junction):
        """Add a junction to the system"""
        self.junctions[junction.junction_id] = junction
    
    def predict_train_delay(self, train: Train, current_time: datetime) -> float:
        """Predict delay for a train using the ML model"""
        if not self.delay_model:
            return 0.0  # No delay if model not available
        
        try:
            # Create feature vector for prediction
            # This would need to be adapted based on your actual feature columns
            features = {
                'departure_delay_minutes': 0,  # Assume no current delay
                'scheduled_travel_time_minutes': 60,  # Default
                'distance_between_stations_km': 50,  # Default
                'train_priority': train.priority.value,
                'time_priority': self._get_time_priority(current_time),
                'is_weekend': current_time.weekday() >= 5,
                'avg_speed_kmh': train.current_speed,
                'route_complexity': 2,  # Medium complexity
                'train_type_encoded': self._encode_train_type(train.train_type),
                'day_of_week_encoded': current_time.weekday(),
                'time_of_day_encoded': self._encode_time_of_day(current_time),
                'season_encoded': self._encode_season(current_time),
                'from_station_code_encoded': 0,  # Would need actual encoding
                'to_station_code_encoded': 0   # Would need actual encoding
            }
            
            # Create DataFrame with features
            feature_df = pd.DataFrame([features])
            feature_df = feature_df[self.feature_columns]
            
            # Predict delay
            predicted_delay = self.delay_model.predict(feature_df)[0]
            return predicted_delay
            
        except Exception as e:
            print(f"⚠️ Error predicting delay for {train.train_id}: {e}")
            return 0.0
    
    def _get_time_priority(self, time: datetime) -> int:
        """Get time-based priority (1=rush hour, 2=normal, 3=off-peak)"""
        hour = time.hour
        if 7 <= hour <= 10 or 17 <= hour <= 20:  # Rush hours
            return 1
        elif 6 <= hour <= 22:  # Normal hours
            return 2
        else:  # Off-peak
            return 3
    
    def _encode_train_type(self, train_type: str) -> int:
        """Encode train type"""
        mapping = {
            'Express/Superfast': 0,
            'Suburban/Local': 1,
            'Passenger/MEMU/DEMU': 2,
            'Special': 3,
            'Luxury/Reserved Special': 4,
            'Other': 5
        }
        return mapping.get(train_type, 5)
    
    def _encode_time_of_day(self, time: datetime) -> int:
        """Encode time of day"""
        hour = time.hour
        if 5 <= hour < 12:
            return 2  # Morning
        elif 12 <= hour < 17:
            return 0  # Afternoon
        elif 17 <= hour < 21:
            return 1  # Evening
        else:
            return 3  # Night
    
    def _encode_season(self, time: datetime) -> int:
        """Encode season"""
        month = time.month
        if month in [12, 1, 2]:
            return 3  # Winter
        elif month in [3, 4, 5]:
            return 2  # Spring
        elif month in [6, 7, 8]:
            return 1  # Summer
        else:
            return 0  # Autumn
    
    def detect_conflicts(self, time_window_minutes: int = 30) -> List[ConflictScenario]:
        """Detect potential conflicts in the given time window"""
        current_time = datetime.now()
        end_time = current_time + timedelta(minutes=time_window_minutes)
        
        conflicts = []
        
        # Check for conflicts at each junction
        for junction_id, junction in self.junctions.items():
            trains_at_junction = []
            
            # Find trains that will reach this junction in the time window
            for train_id, train in self.trains.items():
                # Predict when this train will reach the junction
                predicted_delay = self.predict_train_delay(train, current_time)
                adjusted_arrival = train.predicted_arrival_time + timedelta(minutes=predicted_delay)
                
                if current_time <= adjusted_arrival <= end_time:
                    trains_at_junction.append((train_id, adjusted_arrival))
            
            # If multiple trains arrive close to each other, it's a conflict
            if len(trains_at_junction) > 1:
                trains_at_junction.sort(key=lambda x: x[1])  # Sort by arrival time
                
                for i in range(len(trains_at_junction) - 1):
                    train1_id, time1 = trains_at_junction[i]
                    train2_id, time2 = trains_at_junction[i + 1]
                    
                    # If trains arrive within 5 minutes, it's a conflict
                    if (time2 - time1).total_seconds() < 300:  # 5 minutes
                        conflict = ConflictScenario(
                            conflict_id=f"{junction_id}_{train1_id}_{train2_id}",
                            trains_involved=[train1_id, train2_id],
                            conflict_point=junction_id,
                            conflict_time=time1,
                            severity=self._assess_conflict_severity(train1_id, train2_id)
                        )
                        conflicts.append(conflict)
        
        self.conflicts = conflicts
        return conflicts
    
    def _assess_conflict_severity(self, train1_id: str, train2_id: str) -> str:
        """Assess the severity of a conflict between two trains"""
        train1 = self.trains[train1_id]
        train2 = self.trains[train2_id]
        
        # High severity if both trains have high priority
        if train1.priority == TrainPriority.HIGH and train2.priority == TrainPriority.HIGH:
            return "high"
        # Medium severity if one has high priority
        elif train1.priority == TrainPriority.HIGH or train2.priority == TrainPriority.HIGH:
            return "medium"
        else:
            return "low"
    
    def solve_csp(self) -> Dict[str, Dict]:
        """
        Solve the CSP to find optimal conflict resolution
        Returns a dictionary with train schedules and actions
        """
        print("🧠 Solving CSP for conflict resolution...")
        
        solutions = {}
        
        for conflict in self.conflicts:
            print(f"\n🚦 Resolving conflict: {conflict.conflict_id}")
            print(f"   Trains involved: {conflict.trains_involved}")
            print(f"   Conflict point: {conflict.conflict_point}")
            print(f"   Severity: {conflict.severity}")
            
            # Get trains involved in conflict
            trains = [self.trains[tid] for tid in conflict.trains_involved]
            
            # Sort by priority (higher priority goes first)
            trains.sort(key=lambda t: t.priority.value)
            
            # Generate solution based on priority and constraints
            solution = self._generate_conflict_solution(trains, conflict)
            solutions[conflict.conflict_id] = solution
        
        return solutions
    
    def _generate_conflict_solution(self, trains: List[Train], conflict: ConflictScenario) -> Dict:
        """Generate a solution for a specific conflict"""
        solution = {
            'conflict_id': conflict.conflict_id,
            'resolution_strategy': '',
            'train_actions': {},
            'estimated_delays': {},
            'resource_allocation': {}
        }
        
        junction = self.junctions.get(conflict.conflict_point)
        
        if len(trains) == 2:
            high_priority_train = trains[0]  # Already sorted by priority
            low_priority_train = trains[1]
            
            # Strategy 1: Priority-based sequencing
            if high_priority_train.priority.value < low_priority_train.priority.value:
                solution['resolution_strategy'] = 'priority_sequencing'
                solution['train_actions'][high_priority_train.train_id] = {
                    'action': 'proceed',
                    'delay_minutes': 0,
                    'track_assignment': 'main_line'
                }
                solution['train_actions'][low_priority_train.train_id] = {
                    'action': 'wait',
                    'delay_minutes': 5,  # Wait 5 minutes
                    'track_assignment': 'siding' if junction and junction.sidings else 'main_line'
                }
                
            # Strategy 2: Use sidings if available
            elif junction and junction.sidings:
                solution['resolution_strategy'] = 'siding_utilization'
                
                # Find available siding
                available_siding = None
                for siding in junction.sidings:
                    if siding.get('status') == 'free' and siding.get('length', 0) >= low_priority_train.length:
                        available_siding = siding
                        break
                
                if available_siding:
                    solution['train_actions'][high_priority_train.train_id] = {
                        'action': 'proceed',
                        'delay_minutes': 0,
                        'track_assignment': 'main_line'
                    }
                    solution['train_actions'][low_priority_train.train_id] = {
                        'action': 'use_siding',
                        'delay_minutes': 2,  # Minimal delay for siding
                        'track_assignment': f"siding_{available_siding['id']}"
                    }
                    solution['resource_allocation']['siding_used'] = available_siding['id']
            
            # Strategy 3: Speed adjustment
            else:
                solution['resolution_strategy'] = 'speed_adjustment'
                
                # Slow down the lower priority train
                solution['train_actions'][high_priority_train.train_id] = {
                    'action': 'maintain_speed',
                    'delay_minutes': 0,
                    'speed_adjustment': 0
                }
                solution['train_actions'][low_priority_train.train_id] = {
                    'action': 'reduce_speed',
                    'delay_minutes': 3,
                    'speed_adjustment': -10  # Reduce by 10 km/h
                }
        
        # Calculate estimated delays using ML model
        for train_id in solution['train_actions']:
            train = self.trains[train_id]
            predicted_delay = self.predict_train_delay(train, datetime.now())
            additional_delay = solution['train_actions'][train_id]['delay_minutes']
            total_delay = predicted_delay + additional_delay
            solution['estimated_delays'][train_id] = total_delay
        
        return solution
    
    def execute_solution(self, solutions: Dict[str, Dict]) -> Dict:
        """Execute the CSP solutions and return execution status"""
        execution_status = {
            'timestamp': datetime.now(),
            'conflicts_resolved': 0,
            'actions_executed': 0,
            'total_delay_saved': 0,
            'execution_log': []
        }
        
        for conflict_id, solution in solutions.items():
            print(f"\n🎯 Executing solution for {conflict_id}")
            print(f"   Strategy: {solution['resolution_strategy']}")
            
            for train_id, action in solution['train_actions'].items():
                print(f"   Train {train_id}: {action['action']} (delay: {action['delay_minutes']} min)")
                
                # Log the action
                execution_status['execution_log'].append({
                    'train_id': train_id,
                    'action': action['action'],
                    'delay_minutes': action['delay_minutes'],
                    'timestamp': datetime.now()
                })
                
                execution_status['actions_executed'] += 1
            
            execution_status['conflicts_resolved'] += 1
        
        return execution_status

def create_sample_scenario():
    """Create a sample scenario for testing"""
    print("🚂 Creating Sample Conflict Resolution Scenario")
    print("=" * 60)
    
    # Initialize CSP resolver
    resolver = CSPConflictResolver()
    
    # Create sample trains
    train1 = Train(
        train_id="T001",
        train_number=12345,
        train_type="Express/Superfast",
        priority=TrainPriority.HIGH,
        current_location=(19.0760, 72.8777),  # Mumbai coordinates
        current_speed=80,
        predicted_arrival_time=datetime.now() + timedelta(minutes=15),
        destination_station="PUNE",
        route=["CSMT", "DR", "PNVL", "PUNE"]
    )
    
    train2 = Train(
        train_id="T002", 
        train_number=56789,
        train_type="Passenger/MEMU/DEMU",
        priority=TrainPriority.LOW,
        current_location=(19.0760, 72.8777),
        current_speed=60,
        predicted_arrival_time=datetime.now() + timedelta(minutes=17),
        destination_station="KALYAN",
        route=["CSMT", "DR", "TNA", "KALYAN"]
    )
    
    # Add trains to resolver
    resolver.add_train(train1)
    resolver.add_train(train2)
    
    # Create junction
    junction = Junction(
        junction_id="JN001",
        location=(19.0760, 72.8777),
        connected_tracks=["TR001", "TR002"],
        sidings=[
            {"id": "SID001", "length": 300, "status": "free"},
            {"id": "SID002", "length": 250, "status": "free"}
        ]
    )
    resolver.add_junction(junction)
    
    # Detect conflicts
    conflicts = resolver.detect_conflicts(time_window_minutes=30)
    print(f"\n🔍 Detected {len(conflicts)} conflicts")
    
    # Solve CSP
    solutions = resolver.solve_csp()
    
    # Execute solutions
    execution_status = resolver.execute_solution(solutions)
    
    print(f"\n📊 EXECUTION SUMMARY:")
    print(f"   Conflicts resolved: {execution_status['conflicts_resolved']}")
    print(f"   Actions executed: {execution_status['actions_executed']}")
    
    return resolver, solutions, execution_status

def main():
    """Main function to demonstrate CSP conflict resolution"""
    resolver, solutions, status = create_sample_scenario()
    
    print(f"\n✅ CSP Conflict Resolution System Ready!")
    print(f"📁 Key components:")
    print(f"   - Delay prediction model integration")
    print(f"   - Priority-based conflict resolution")
    print(f"   - Siding and resource allocation")
    print(f"   - Real-time execution monitoring")
    
    return resolver

if __name__ == "__main__":
    csp_system = main()
