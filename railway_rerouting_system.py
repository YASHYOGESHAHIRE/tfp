import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
import json
import heapq
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from math import radians, sin, cos, sqrt, atan2
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px

@dataclass
class TrackSegment:
    """Represents a track segment between two stations"""
    segment_id: str
    from_station: str
    to_station: str
    distance_km: float
    travel_time_minutes: float
    track_type: str  # "main", "branch", "siding"
    capacity: int
    is_blocked: bool = False
    block_reason: str = ""
    alternative_available: bool = True

@dataclass
class Station:
    """Represents a railway station"""
    code: str
    name: str
    latitude: float
    longitude: float
    station_type: str  # "junction", "terminal", "intermediate"
    platforms: int = 2
    sidings: int = 0

@dataclass
class TrainRoute:
    """Represents a train's route"""
    train_number: int
    train_name: str
    origin: str
    destination: str
    original_path: List[str]  # Station codes
    current_position: str
    is_affected: bool = False
    rerouted_path: Optional[List[str]] = None
    additional_distance: float = 0
    additional_time: float = 0

class RailwayNetworkGraph:
    """Railway network representation using graph data structure"""
    
    def __init__(self):
        self.graph = nx.Graph()
        self.stations: Dict[str, Station] = {}
        self.track_segments: Dict[str, TrackSegment] = {}
        self.blocked_segments: Set[str] = set()
        
    def add_station(self, station: Station):
        """Add a station to the network"""
        self.stations[station.code] = station
        self.graph.add_node(station.code, 
                           name=station.name,
                           lat=station.latitude,
                           lon=station.longitude,
                           type=station.station_type)
    
    def add_track_segment(self, segment: TrackSegment):
        """Add a track segment to the network"""
        self.track_segments[segment.segment_id] = segment
        
        # Add edge to graph with multiple weights
        self.graph.add_edge(
            segment.from_station, 
            segment.to_station,
            segment_id=segment.segment_id,
            distance=segment.distance_km,
            time=segment.travel_time_minutes,
            blocked=segment.is_blocked,
            track_type=segment.track_type
        )
    
    def block_segment(self, segment_id: str, reason: str = "Maintenance"):
        """Block a track segment"""
        if segment_id in self.track_segments:
            segment = self.track_segments[segment_id]
            segment.is_blocked = True
            segment.block_reason = reason
            self.blocked_segments.add(segment_id)
            
            # Update graph edge
            if self.graph.has_edge(segment.from_station, segment.to_station):
                self.graph[segment.from_station][segment.to_station]['blocked'] = True
    
    def unblock_segment(self, segment_id: str):
        """Unblock a track segment"""
        if segment_id in self.track_segments:
            segment = self.track_segments[segment_id]
            segment.is_blocked = False
            segment.block_reason = ""
            self.blocked_segments.discard(segment_id)
            
            # Update graph edge
            if self.graph.has_edge(segment.from_station, segment.to_station):
                self.graph[segment.from_station][segment.to_station]['blocked'] = False

class RailwayReroutingSystem:
    """A* based rerouting system for blocked railway tracks"""
    
    def __init__(self, training_data_path: str = 'enhanced_training_data_improved.csv'):
        self.network = RailwayNetworkGraph()
        self.train_routes: Dict[int, TrainRoute] = {}
        self.stations_data = {}
        
        # Load and build network
        self.load_training_data(training_data_path)
        self.load_stations_coordinates()
        self.build_network_topology()
    
    def load_training_data(self, data_path: str):
        """Load training data to build network topology"""
        try:
            self.df = pd.read_csv(data_path)
            print(f"✅ Loaded {len(self.df)} records from training data")
        except Exception as e:
            print(f"❌ Error loading training data: {e}")
            self.df = pd.DataFrame()
    
    def load_stations_coordinates(self, stations_path: str = 'stations.json'):
        """Load station coordinates from JSON file"""
        try:
            with open(stations_path, 'r', encoding='utf-8') as f:
                stations_data = json.load(f)
            
            for feature in stations_data.get("features", []):
                props = feature.get("properties", {})
                code = props.get("code")
                geom = feature.get("geometry")
                
                if code and geom and "coordinates" in geom:
                    coords = geom["coordinates"]
                    if coords and len(coords) >= 2:
                        self.stations_data[code] = {
                            'name': props.get("name", code),
                            'lat': coords[1], 
                            'lon': coords[0]
                        }
            
            print(f"✅ Loaded coordinates for {len(self.stations_data)} stations")
            
        except Exception as e:
            print(f"⚠️ Error loading stations: {e}")
    
    def build_network_topology(self):
        """Build network topology from training data"""
        if self.df.empty:
            return
        
        print("🔨 Building railway network topology...")
        
        # Add stations
        unique_stations = set()
        for _, row in self.df.iterrows():
            from_code = row['from_station_code']
            to_code = row['to_station_code']
            unique_stations.add(from_code)
            unique_stations.add(to_code)
        
        for station_code in unique_stations:
            station_info = self.stations_data.get(station_code, {})
            
            station = Station(
                code=station_code,
                name=station_info.get('name', station_code),
                latitude=station_info.get('lat', 0.0),
                longitude=station_info.get('lon', 0.0),
                station_type="intermediate"  # Default
            )
            self.network.add_station(station)
        
        # Add track segments from training data
        segment_id = 0
        processed_pairs = set()
        
        for _, row in self.df.iterrows():
            from_code = row['from_station_code']
            to_code = row['to_station_code']
            
            # Avoid duplicate segments
            pair_key = tuple(sorted([from_code, to_code]))
            if pair_key in processed_pairs:
                continue
            processed_pairs.add(pair_key)
            
            distance = row.get('distance_between_stations_km', 50)
            travel_time = row.get('scheduled_travel_time_minutes', 60)
            
            segment = TrackSegment(
                segment_id=f"SEG_{segment_id:04d}",
                from_station=from_code,
                to_station=to_code,
                distance_km=distance,
                travel_time_minutes=travel_time,
                track_type="main",
                capacity=1
            )
            
            self.network.add_track_segment(segment)
            segment_id += 1
        
        print(f"✅ Built network with {len(self.network.stations)} stations and {len(self.network.track_segments)} track segments")
    
    def haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate haversine distance for A* heuristic"""
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        return 6371.0 * 2 * atan2(sqrt(a), sqrt(1-a))
    
    def a_star_search(self, start: str, goal: str, cost_type: str = "distance") -> Tuple[List[str], float]:
        """
        A* search algorithm for finding optimal path
        cost_type: "distance" or "time"
        """
        if start not in self.network.stations or goal not in self.network.stations:
            return [], float('inf')
        
        # Priority queue: (f_score, g_score, current_node, path)
        open_set = [(0, 0, start, [start])]
        closed_set = set()
        g_scores = {start: 0}
        
        goal_station = self.network.stations[goal]
        
        while open_set:
            f_score, g_score, current, path = heapq.heappop(open_set)
            
            if current in closed_set:
                continue
            
            closed_set.add(current)
            
            if current == goal:
                return path, g_score
            
            # Explore neighbors
            for neighbor in self.network.graph.neighbors(current):
                if neighbor in closed_set:
                    continue
                
                edge_data = self.network.graph[current][neighbor]
                
                # Skip blocked segments
                if edge_data.get('blocked', False):
                    continue
                
                # Calculate cost
                if cost_type == "distance":
                    edge_cost = edge_data.get('distance', 50)
                else:  # time
                    edge_cost = edge_data.get('time', 60)
                
                tentative_g = g_score + edge_cost
                
                if neighbor not in g_scores or tentative_g < g_scores[neighbor]:
                    g_scores[neighbor] = tentative_g
                    
                    # Heuristic: straight-line distance to goal
                    current_station = self.network.stations[neighbor]
                    h_score = self.haversine_distance(
                        current_station.latitude, current_station.longitude,
                        goal_station.latitude, goal_station.longitude
                    )
                    
                    if cost_type == "time":
                        h_score = h_score / 65 * 60  # Convert to approximate time (65 km/h avg speed)
                    
                    f_score = tentative_g + h_score
                    new_path = path + [neighbor]
                    
                    heapq.heappush(open_set, (f_score, tentative_g, neighbor, new_path))
        
        return [], float('inf')  # No path found
    
    def find_affected_routes(self, blocked_segment_id: str) -> List[TrainRoute]:
        """Find all train routes affected by a blocked segment"""
        if blocked_segment_id not in self.network.track_segments:
            return []
        
        segment = self.network.track_segments[blocked_segment_id]
        affected_routes = []
        
        # Find routes that pass through the blocked segment
        for train_num, route in self.train_routes.items():
            path = route.original_path
            
            # Check if route passes through blocked segment
            for i in range(len(path) - 1):
                station1, station2 = path[i], path[i + 1]
                if ((station1 == segment.from_station and station2 == segment.to_station) or
                    (station1 == segment.to_station and station2 == segment.from_station)):
                    route.is_affected = True
                    affected_routes.append(route)
                    break
        
        return affected_routes
    
    def reroute_train(self, train_route: TrainRoute, cost_type: str = "distance") -> TrainRoute:
        """Reroute a single train using A* algorithm"""
        if not train_route.is_affected:
            return train_route
        
        origin = train_route.original_path[0]
        destination = train_route.original_path[-1]
        
        # Find new path using A*
        new_path, total_cost = self.a_star_search(origin, destination, cost_type)
        
        if new_path:
            train_route.rerouted_path = new_path
            
            # Calculate additional cost
            original_cost = self.calculate_path_cost(train_route.original_path, cost_type)
            train_route.additional_distance = total_cost - original_cost if cost_type == "distance" else 0
            train_route.additional_time = total_cost - original_cost if cost_type == "time" else 0
            
            print(f"✅ Rerouted Train {train_route.train_number}: {len(new_path)} stations, additional {cost_type}: {total_cost - original_cost:.2f}")
        else:
            print(f"❌ No alternative route found for Train {train_route.train_number}")
        
        return train_route
    
    def calculate_path_cost(self, path: List[str], cost_type: str = "distance") -> float:
        """Calculate total cost of a path"""
        if len(path) < 2:
            return 0
        
        total_cost = 0
        for i in range(len(path) - 1):
            station1, station2 = path[i], path[i + 1]
            
            if self.network.graph.has_edge(station1, station2):
                edge_data = self.network.graph[station1][station2]
                if cost_type == "distance":
                    total_cost += edge_data.get('distance', 50)
                else:  # time
                    total_cost += edge_data.get('time', 60)
        
        return total_cost
    
    def create_sample_routes(self) -> Dict[int, TrainRoute]:
        """Create sample train routes for demonstration"""
        sample_routes = {}
        
        # Get some station pairs from training data
        unique_pairs = self.df[['from_station_code', 'to_station_code', 'train_number']].drop_duplicates()
        
        for i, (_, row) in enumerate(unique_pairs.head(10).iterrows()):
            train_num = int(row['train_number'])
            origin = row['from_station_code']
            destination = row['to_station_code']
            
            # Find path using A*
            path, _ = self.a_star_search(origin, destination)
            
            if path:
                route = TrainRoute(
                    train_number=train_num,
                    train_name=f"Train {train_num}",
                    origin=origin,
                    destination=destination,
                    original_path=path,
                    current_position=origin
                )
                sample_routes[train_num] = route
        
        self.train_routes = sample_routes
        return sample_routes

def create_rerouting_app():
    """Create Streamlit app for railway rerouting system"""
    st.title("🔄 Railway Rerouting System")
    st.markdown("*AI-Powered Alternative Route Planning for Blocked Tracks*")
    
    # Initialize system
    @st.cache_resource
    def load_rerouting_system():
        return RailwayReroutingSystem()
    
    rerouting_system = load_rerouting_system()
    
    # Create sample routes
    if not rerouting_system.train_routes:
        with st.spinner("Creating sample train routes..."):
            rerouting_system.create_sample_routes()
    
    # Network overview
    st.subheader("🗺️ Railway Network Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Stations", len(rerouting_system.network.stations))
    with col2:
        st.metric("Track Segments", len(rerouting_system.network.track_segments))
    with col3:
        st.metric("Active Routes", len(rerouting_system.train_routes))
    with col4:
        st.metric("Blocked Segments", len(rerouting_system.network.blocked_segments))
    
    # Block Track Interface
    st.subheader("🚫 Block Track Segment")
    
    # Get available segments
    segment_options = []
    for seg_id, segment in rerouting_system.network.track_segments.items():
        from_name = rerouting_system.network.stations[segment.from_station].name
        to_name = rerouting_system.network.stations[segment.to_station].name
        segment_options.append(f"{seg_id}: {from_name} ↔ {to_name} ({segment.distance_km:.1f} km)")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_segment = st.selectbox(
            "Select Track Segment to Block:",
            segment_options,
            help="Choose a track segment to simulate blocking"
        )
    
    with col2:
        block_reason = st.selectbox(
            "Block Reason:",
            ["Maintenance", "Accident", "Signal Failure", "Weather", "Track Damage"]
        )
    
    # Manual segment entry
    with st.expander("🔧 Manual Segment Entry"):
        col1, col2 = st.columns(2)
        with col1:
            manual_from = st.text_input("From Station Code:")
        with col2:
            manual_to = st.text_input("To Station Code:")
    
    # Block/Unblock buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🚫 Block Selected Segment", type="primary"):
            if selected_segment:
                segment_id = selected_segment.split(":")[0]
                rerouting_system.network.block_segment(segment_id, block_reason)
                st.success(f"✅ Blocked segment: {segment_id}")
                st.rerun()
    
    with col2:
        if st.button("🔧 Block Manual Segment"):
            if manual_from and manual_to:
                # Find segment between these stations
                for seg_id, segment in rerouting_system.network.track_segments.items():
                    if ((segment.from_station == manual_from and segment.to_station == manual_to) or
                        (segment.from_station == manual_to and segment.to_station == manual_from)):
                        rerouting_system.network.block_segment(seg_id, block_reason)
                        st.success(f"✅ Blocked segment between {manual_from} and {manual_to}")
                        st.rerun()
                        break
                else:
                    st.error("❌ No segment found between these stations")
    
    with col3:
        if st.button("🔓 Clear All Blocks"):
            for seg_id in list(rerouting_system.network.blocked_segments):
                rerouting_system.network.unblock_segment(seg_id)
            st.success("✅ All segments unblocked")
            st.rerun()
    
    # Show blocked segments
    if rerouting_system.network.blocked_segments:
        st.subheader("🚫 Currently Blocked Segments")
        blocked_data = []
        
        for seg_id in rerouting_system.network.blocked_segments:
            segment = rerouting_system.network.track_segments[seg_id]
            from_name = rerouting_system.network.stations[segment.from_station].name
            to_name = rerouting_system.network.stations[segment.to_station].name
            
            blocked_data.append({
                'Segment ID': seg_id,
                'Route': f"{from_name} ↔ {to_name}",
                'Distance': f"{segment.distance_km:.1f} km",
                'Reason': segment.block_reason,
                'From Code': segment.from_station,
                'To Code': segment.to_station
            })
        
        blocked_df = pd.DataFrame(blocked_data)
        st.dataframe(blocked_df, use_container_width=True)
        
        # Find and display affected routes
        st.subheader("🚂 Affected Train Routes")
        
        all_affected_routes = []
        for seg_id in rerouting_system.network.blocked_segments:
            affected = rerouting_system.find_affected_routes(seg_id)
            all_affected_routes.extend(affected)
        
        if all_affected_routes:
            st.warning(f"⚠️ {len(all_affected_routes)} train routes are affected by blocked segments")
            
            affected_data = []
            for route in all_affected_routes:
                affected_data.append({
                    'Train Number': route.train_number,
                    'Train Name': route.train_name,
                    'Origin': route.origin,
                    'Destination': route.destination,
                    'Original Path Length': len(route.original_path),
                    'Status': 'Affected' if route.is_affected else 'Normal'
                })
            
            affected_df = pd.DataFrame(affected_data)
            st.dataframe(affected_df, use_container_width=True)
            
            # Rerouting section
            st.subheader("🔄 Generate Alternative Routes")
            
            cost_type = st.radio(
                "Optimization Criteria:",
                ["distance", "time"],
                help="Choose whether to minimize distance or travel time"
            )
            
            if st.button("🚀 Generate Rerouted Paths", type="primary"):
                with st.spinner("Calculating alternative routes using A* algorithm..."):
                    rerouted_count = 0
                    
                    for route in all_affected_routes:
                        rerouted_route = rerouting_system.reroute_train(route, cost_type)
                        if rerouted_route.rerouted_path:
                            rerouted_count += 1
                    
                    st.success(f"✅ Successfully rerouted {rerouted_count} out of {len(all_affected_routes)} affected trains")
                
                # Display rerouting results
                st.subheader("📊 Rerouting Results")
                
                results_data = []
                for route in all_affected_routes:
                    if route.rerouted_path:
                        original_cost = rerouting_system.calculate_path_cost(route.original_path, cost_type)
                        new_cost = rerouting_system.calculate_path_cost(route.rerouted_path, cost_type)
                        
                        results_data.append({
                            'Train': route.train_number,
                            'Origin': route.origin,
                            'Destination': route.destination,
                            'Original Path': ' → '.join(route.original_path[:3]) + ('...' if len(route.original_path) > 3 else ''),
                            'New Path': ' → '.join(route.rerouted_path[:3]) + ('...' if len(route.rerouted_path) > 3 else ''),
                            f'Original {cost_type.title()}': f"{original_cost:.1f}",
                            f'New {cost_type.title()}': f"{new_cost:.1f}",
                            f'Additional {cost_type.title()}': f"{new_cost - original_cost:.1f}",
                            'Status': '✅ Rerouted'
                        })
                    else:
                        results_data.append({
                            'Train': route.train_number,
                            'Origin': route.origin,
                            'Destination': route.destination,
                            'Original Path': ' → '.join(route.original_path[:3]) + ('...' if len(route.original_path) > 3 else ''),
                            'New Path': 'No alternative found',
                            f'Original {cost_type.title()}': 'N/A',
                            f'New {cost_type.title()}': 'N/A',
                            f'Additional {cost_type.title()}': 'N/A',
                            'Status': '❌ No Route'
                        })
                
                if results_data:
                    results_df = pd.DataFrame(results_data)
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Summary statistics
                    successful_reroutes = len([r for r in all_affected_routes if r.rerouted_path])
                    if successful_reroutes > 0:
                        st.subheader("📈 Rerouting Summary")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Successfully Rerouted", f"{successful_reroutes}/{len(all_affected_routes)}")
                        
                        with col2:
                            if cost_type == "distance":
                                avg_additional = np.mean([r.additional_distance for r in all_affected_routes if r.rerouted_path])
                                st.metric("Avg Additional Distance", f"{avg_additional:.1f} km")
                            else:
                                avg_additional = np.mean([r.additional_time for r in all_affected_routes if r.rerouted_path])
                                st.metric("Avg Additional Time", f"{avg_additional:.1f} min")
                        
                        with col3:
                            success_rate = (successful_reroutes / len(all_affected_routes)) * 100
                            st.metric("Success Rate", f"{success_rate:.1f}%")
                        
                        # Detailed path comparison
                        st.subheader("🛤️ Detailed Path Comparison")
                        
                        selected_train = st.selectbox(
                            "Select train for detailed path view:",
                            [r.train_number for r in all_affected_routes if r.rerouted_path]
                        )
                        
                        if selected_train:
                            selected_route = next(r for r in all_affected_routes if r.train_number == selected_train)
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**Original Path:**")
                                for i, station in enumerate(selected_route.original_path):
                                    station_name = rerouting_system.network.stations[station].name
                                    st.write(f"{i+1}. {station} ({station_name})")
                            
                            with col2:
                                st.write("**Rerouted Path:**")
                                for i, station in enumerate(selected_route.rerouted_path):
                                    station_name = rerouting_system.network.stations[station].name
                                    # Highlight new stations
                                    if station not in selected_route.original_path:
                                        st.write(f"{i+1}. **{station} ({station_name})** 🔄")
                                    else:
                                        st.write(f"{i+1}. {station} ({station_name})")
        else:
            st.success("✅ No train routes are affected by the blocked segments")
    else:
        st.info("ℹ️ No track segments are currently blocked. Select a segment above to simulate blocking.")

if __name__ == "__main__":
    create_rerouting_app()
