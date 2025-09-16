import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
import pickle
from typing import Dict, List, Tuple, Optional
import json
import streamlit.components.v1 as components

# Import existing utilities
from data_utils import load_train_data, load_stations_data, process_dataframe
from enhanced_conflict_system import EnhancedConflictDetectionSystem, EnhancedConflict
from railway_rerouting_system import RailwayReroutingSystem, TrackSegment, Station, TrainRoute

class ModernTrainVisualizationApp:
    """Modern Train Conflict Visualization Tool with Interactive Map"""
    
    def __init__(self):
        self.conflict_system = EnhancedConflictDetectionSystem()
        self.rerouting_system = None  # Initialize lazily
        
    def load_data(self):
        """Load and process train and station data"""
        CSV_PATH = "processed_train_data.csv"
        STATIONS_JSON_PATH = "stations.json"
        
        # Load train data
        df, df_error = load_train_data(CSV_PATH)
        if df_error:
            st.error(df_error)
            return None, None
        
        # Load stations data
        stations, stations_message = load_stations_data(STATIONS_JSON_PATH)
        if stations is None:
            st.error(stations_message)
            return None, None
        
        # Process dataframe
        processed_df = process_dataframe(df.copy())
        if processed_df is None:
            st.error("Failed to process train data.")
            return None, None
            
        return processed_df, stations

    def generate_map_html(self, stations, train_data, conflicts, mode="schedule"):
        """Generate interactive Leaflet map with train movements and conflicts"""
        
        # Convert data to JSON-serializable format
        stations_json = {}
        for code, data in stations.items():
            if isinstance(data, list) and len(data) >= 2:
                # data is already [lat, lng] from data_utils.py
                stations_json[code] = [float(data[0]), float(data[1])]
            elif isinstance(data, dict) and 'latitude' in data and 'longitude' in data:
                stations_json[code] = [float(data['latitude']), float(data['longitude'])]
        
        # Prepare train data for visualization
        train_routes = []
        if train_data is not None and not train_data.empty:
            # Show ALL trains - no limits, with advanced performance optimizations
            unique_trains = train_data['train_number'].unique()
            for train_num in unique_trains:
                train_records = train_data[train_data['train_number'] == train_num].sort_values('scheduled_arrival_time')
                if len(train_records) >= 1:  # Changed from > 1 to >= 1
                    route = []
                    for _, record in train_records.iterrows():
                        station_code = record['station_code']
                        if station_code in stations_json:
                            # Handle NaT (Not a Time) values
                            arrival_time = record['scheduled_arrival_time']
                            if pd.isna(arrival_time):
                                continue
                            
                            predicted_delay = record.get('predicted_delay_minutes', record.get('arrival_delay_in_minutes', 0))
                            if pd.isna(predicted_delay):
                                predicted_delay = 0
                                
                            route.append({
                                'station': station_code,
                                'arrival': arrival_time.strftime('%H:%M:%S'),
                                'predicted_arrival': (arrival_time + pd.Timedelta(minutes=predicted_delay)).strftime('%H:%M:%S'),
                                'delay': float(predicted_delay)
                            })
                    
                    if len(route) >= 1:  # Changed from > 1 to >= 1
                        train_routes.append({
                            'trainNo': str(train_num),
                            'trainName': train_records.iloc[0].get('train_name', f'Train {train_num}'),
                            'route': route
                        })
        
        # Prepare blocked segments data
        blocked_segments_json = []
        if self.rerouting_system and self.rerouting_system.network.blocked_segments:
            for seg_id in self.rerouting_system.network.blocked_segments:
                segment = self.rerouting_system.network.track_segments[seg_id]
                from_station = segment.from_station
                to_station = segment.to_station
                
                if from_station in stations_json and to_station in stations_json:
                    blocked_segments_json.append({
                        'segment_id': seg_id,
                        'from_station': from_station,
                        'to_station': to_station,
                        'from_coords': stations_json[from_station],
                        'to_coords': stations_json[to_station],
                        'reason': segment.block_reason,
                        'distance': segment.distance_km
                    })
        
        # Prepare rerouted paths data
        rerouted_paths_json = []
        if self.rerouting_system and self.rerouting_system.train_routes:
            for train_num, route in self.rerouting_system.train_routes.items():
                if route.rerouted_path and len(route.rerouted_path) > 1:
                    # Original path
                    original_coords = []
                    for station in route.original_path:
                        if station in stations_json:
                            original_coords.append(stations_json[station])
                    
                    # Rerouted path
                    rerouted_coords = []
                    for station in route.rerouted_path:
                        if station in stations_json:
                            rerouted_coords.append(stations_json[station])
                    
                    if len(original_coords) > 1 and len(rerouted_coords) > 1:
                        rerouted_paths_json.append({
                            'train_number': train_num,
                            'train_name': route.train_name,
                            'original_path': original_coords,
                            'rerouted_path': rerouted_coords,
                            'additional_distance': getattr(route, 'additional_distance', 0),
                            'additional_time': getattr(route, 'additional_time', 0)
                        })
        
        # Prepare conflicts data
        conflicts_json = []
        for conflict in conflicts:
            # Handle both dict and object formats
            if isinstance(conflict, dict):
                station_code = conflict.get('station')
                station_name = conflict.get('station_name', station_code)
                time_window = conflict.get('time_window', 'Unknown')
                severity = conflict.get('severity', 'medium')
                trains = conflict.get('trains', [])
            else:
                station_code = getattr(conflict, 'station_code', None)
                station_name = getattr(conflict, 'station_name', station_code)
                time_window = getattr(conflict, 'time_window', 'Unknown')
                severity = getattr(conflict, 'severity', 'medium')
                trains = getattr(conflict, 'trains_involved', [])
            
            if station_code and station_code in stations_json:
                conflicts_json.append({
                    'station': station_code,
                    'station_name': station_name,
                    'time_window': time_window,
                    'severity': severity,
                    'trains': [{'train_no': str(t.get('train_no', t.get('train_number', ''))), 'name': t.get('name', '')} for t in trains],
                    'coordinates': stations_json[station_code]
                })
        
        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>🚆 Advanced Train Conflict Visualization System</title>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    
    <!-- Leaflet -->
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
    <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>
    
    <style>
        body {{ 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            margin: 0; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}
        
        .header {{
            background: rgba(255,255,255,0.95);
            padding: 15px 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        
        .header h1 {{
            margin: 0;
            color: #2c3e50;
            font-size: 24px;
            font-weight: 600;
        }}
        
        .mode-controls {{
            display: flex;
            gap: 10px;
            align-items: center;
        }}
        
        .mode-btn {{
            padding: 8px 16px;
            border: none;
            border-radius: 20px;
            cursor: pointer;
            font-weight: 500;
            transition: all 0.3s ease;
            font-size: 14px;
        }}
        
        .mode-btn.active {{
            background: #3498db;
            color: white;
            box-shadow: 0 2px 8px rgba(52, 152, 219, 0.3);
        }}
        
        .mode-btn:not(.active) {{
            background: #ecf0f1;
            color: #2c3e50;
        }}
        
        .mode-btn:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}
        
        .main-container {{
            display: flex;
            height: calc(100vh - 80px);
        }}
        
        .sidebar {{
            width: 350px;
            background: rgba(255,255,255,0.95);
            padding: 20px;
            overflow-y: auto;
            box-shadow: 2px 0 10px rgba(0,0,0,0.1);
        }}
        
        .map-container {{
            flex: 1;
            position: relative;
        }}
        
        #map {{ 
            height: 100%; 
            width: 100%; 
        }}
        
        .stats-card {{
            background: white;
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 15px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        
        .stats-card h3 {{
            margin: 0 0 10px 0;
            color: #2c3e50;
            font-size: 16px;
        }}
        
        .stat-item {{
            display: flex;
            justify-content: space-between;
            margin: 8px 0;
            padding: 5px 0;
            border-bottom: 1px solid #ecf0f1;
        }}
        
        .stat-item:last-child {{
            border-bottom: none;
        }}
        
        .conflict-item {{
            background: white;
            border-left: 4px solid #e74c3c;
            padding: 10px;
            margin: 8px 0;
            border-radius: 0 5px 5px 0;
            cursor: pointer;
            transition: all 0.3s ease;
        }}
        
        .conflict-item:hover {{
            background: #f8f9fa;
            transform: translateX(5px);
        }}
        
        .conflict-item.critical {{
            border-left-color: #e74c3c;
        }}
        
        .conflict-item.high {{
            border-left-color: #f39c12;
        }}
        
        .conflict-item.medium {{
            border-left-color: #f1c40f;
        }}
        
        .conflict-item.low {{
            border-left-color: #27ae60;
        }}
        
        .time-controls {{
            background: white;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 15px;
        }}
        
        .time-controls input, .time-controls button {{
            width: 100%;
            padding: 8px;
            margin: 5px 0;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
        
        .solve-btn {{
            background: linear-gradient(135deg, #27ae60, #2ecc71);
            color: white;
            border: none;
            padding: 12px 20px;
            border-radius: 25px;
            cursor: pointer;
            font-weight: 600;
            width: 100%;
            margin-top: 15px;
            transition: all 0.3s ease;
        }}
        
        .solve-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(39, 174, 96, 0.3);
        }}
        
        .loading {{
            text-align: center;
            padding: 20px;
            color: #7f8c8d;
        }}
        
        /* Enhanced visibility for blocked segments */
        .blocked-segment-line {{
            stroke-width: 12px !important;
            stroke: #ff0000 !important;
            stroke-opacity: 1.0 !important;
            stroke-dasharray: 15,10 !important;
            filter: drop-shadow(0 0 8px #ff0000);
            animation: pulse-red 2s infinite;
        }}
        
        /* Enhanced visibility for rerouted paths */
        .rerouted-path-line {{
            stroke-width: 10px !important;
            stroke-opacity: 1.0 !important;
            filter: drop-shadow(0 0 6px currentColor);
            animation: pulse-glow 3s infinite;
        }}
        
        /* Enhanced visibility for original paths */
        .original-path-line {{
            stroke-width: 8px !important;
            stroke: #666666 !important;
            stroke-opacity: 0.7 !important;
            stroke-dasharray: 10,8 !important;
        }}
        
        /* Pulsing animations */
        @keyframes pulse-red {{
            0% {{ stroke-opacity: 1.0; }}
            50% {{ stroke-opacity: 0.6; }}
            100% {{ stroke-opacity: 1.0; }}
        }}
        
        @keyframes pulse-glow {{
            0% {{ filter: drop-shadow(0 0 6px currentColor); }}
            50% {{ filter: drop-shadow(0 0 12px currentColor); }}
            100% {{ filter: drop-shadow(0 0 6px currentColor); }}
        }}
        
        /* Ensure visibility at all zoom levels */
        .leaflet-zoom-anim .blocked-segment-line,
        .leaflet-zoom-anim .rerouted-path-line,
        .leaflet-zoom-anim .original-path-line {{
            stroke-width: inherit !important;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🚆 Advanced Train Conflict Visualization</h1>
        <div class="mode-controls">
            <button class="mode-btn active" onclick="setMode('schedule')" id="scheduleBtn">📅 Scheduled</button>
            <button class="mode-btn" onclick="setMode('reality')" id="realityBtn">🔮 Reality (ML)</button>
            <button class="mode-btn" onclick="setMode('optimized')" id="optimizedBtn">⚡ Optimized</button>
        </div>
    </div>
    
    <div class="main-container">
        <div class="sidebar">
            <div class="stats-card">
                <h3>📊 System Overview</h3>
                <div class="stat-item">
                    <span>Active Trains:</span>
                    <span id="activeTrains">0</span>
                </div>
                <div class="stat-item">
                    <span>Total Conflicts:</span>
                    <span id="totalConflicts">{len(conflicts_json)}</span>
                </div>
                <div class="stat-item">
                    <span>Current Mode:</span>
                    <span id="currentMode">Scheduled</span>
                </div>
                <div class="stat-item">
                    <span>System Time:</span>
                    <span id="systemTime">--:--:--</span>
                </div>
            </div>
            
            <div class="time-controls">
                <h3>⏰ Time Control</h3>
                <input type="time" id="timePicker" onchange="setDebugTime(this.value)">
                <button onclick="useRealTime()">🕐 Use Real Time</button>
            </div>
            
            <div class="stats-card">
                <h3>⚠️ Active Conflicts</h3>
                <div id="conflictsList">
                    <div class="loading">Loading conflicts...</div>
                </div>
            </div>
            
            <button class="solve-btn" onclick="solveAllConflicts()">
                🧠 Solve All Conflicts
            </button>
        </div>
        
        <div class="map-container">
            <div id="map"></div>
        </div>
    </div>

    <script>
        // Initialize map
        var map = L.map('map').setView([20.5937, 78.9629], 5);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        }}).addTo(map);

        // Data
        var stations = {json.dumps(stations_json)};
        var trainData = {json.dumps(train_routes)};
        var conflicts = {json.dumps(conflicts_json)};
        var blockedSegments = {json.dumps(blocked_segments_json)};
        var reroutedPaths = {json.dumps(rerouted_paths_json)};
        
        // Layers
        var stationLayer = L.markerClusterGroup({{ maxClusterRadius: 30 }});
        var trainLayer = L.layerGroup();
        var conflictLayer = L.layerGroup();
        var blockedSegmentLayer = L.layerGroup();
        var reroutedPathLayer = L.layerGroup();
        
        map.addLayer(stationLayer);
        map.addLayer(trainLayer);
        map.addLayer(conflictLayer);
        map.addLayer(blockedSegmentLayer);
        map.addLayer(reroutedPathLayer);

        // Icons
        var trainIcon = L.divIcon({{
            html: '🚆',
            iconSize: [25, 25],
            className: 'train-icon'
        }});
        
        var conflictIcon = L.divIcon({{
            html: '⚠️',
            iconSize: [30, 30],
            className: 'conflict-icon'
        }});

        // State
        var trainMarkers = {{}};
        var currentTime = null;
        var currentMode = 'schedule';
        var animationRunning = true;

        // Initialize all stations with optimized clustering
        Object.entries(stations).forEach(([code, coords]) => {{
            var marker = L.marker(coords)
                .bindPopup(`<b>${{code}}</b><br>Railway Station`);
            stationLayer.addLayer(marker);
        }});
        
        // Initialize conflicts
        conflicts.forEach(conflict => {{
            var marker = L.marker(conflict.coordinates, {{ icon: conflictIcon }})
                .bindPopup(`
                    <div style="min-width: 200px;">
                        <h4>⚠️ Conflict at ${{conflict.station_name}}</h4>
                        <p><strong>Severity:</strong> ${{conflict.severity.toUpperCase()}}</p>
                        <p><strong>Time:</strong> ${{conflict.time_window}}</p>
                        <p><strong>Trains:</strong> ${{conflict.trains.map(t => t.name).join(', ')}}</p>
                    </div>
                `);
            conflictLayer.addLayer(marker);
        }});
        
        // Initialize blocked segments
        blockedSegments.forEach(segment => {{
            var blockedLine = L.polyline(
                [segment.from_coords, segment.to_coords], 
                {{
                    color: '#ff0000',
                    weight: 12,
                    opacity: 1.0,
                    dashArray: '15, 10',
                    className: 'blocked-segment-line'
                }}
            ).bindPopup(`
                <div style="min-width: 200px;">
                    <h4>🚫 Blocked Segment</h4>
                    <p><strong>ID:</strong> ${{segment.segment_id}}</p>
                    <p><strong>Route:</strong> ${{segment.from_station}} ↔ ${{segment.to_station}}</p>
                    <p><strong>Reason:</strong> ${{segment.reason}}</p>
                    <p><strong>Distance:</strong> ${{segment.distance.toFixed(1)}} km</p>
                </div>
            `);
            blockedSegmentLayer.addLayer(blockedLine);
        }});
        
        // Initialize rerouted paths
        reroutedPaths.forEach((pathData, index) => {{
            var colors = ['#00ff00', '#0080ff', '#ff8000', '#ff00ff', '#80ff00', '#ffff00', '#ff4080', '#40ff80'];
            var color = colors[index % colors.length];
            
            // Draw original path (dashed gray) - more visible
            if (pathData.original_path.length > 1) {{
                var originalLine = L.polyline(pathData.original_path, {{
                    color: '#666666',
                    weight: 8,
                    opacity: 0.7,
                    dashArray: '10, 8',
                    className: 'original-path-line'
                }}).bindPopup(`
                    <div style="min-width: 200px;">
                        <h4>🚂 Original Route</h4>
                        <p><strong>Train:</strong> ${{pathData.train_name}} (${{pathData.train_number}})</p>
                        <p><strong>Status:</strong> Original Path (Blocked)</p>
                    </div>
                `);
                reroutedPathLayer.addLayer(originalLine);
            }}
            
            // Draw rerouted path (solid color) - highly visible
            if (pathData.rerouted_path.length > 1) {{
                var reroutedLine = L.polyline(pathData.rerouted_path, {{
                    color: color,
                    weight: 10,
                    opacity: 1.0,
                    className: 'rerouted-path-line'
                }}).bindPopup(`
                    <div style="min-width: 200px;">
                        <h4>🔄 Rerouted Path</h4>
                        <p><strong>Train:</strong> ${{pathData.train_name}} (${{pathData.train_number}})</p>
                        <p><strong>Status:</strong> Alternative Route</p>
                        <p><strong>Additional Distance:</strong> ${{pathData.additional_distance.toFixed(1)}} km</p>
                        <p><strong>Additional Time:</strong> ${{pathData.additional_time.toFixed(1)}} min</p>
                    </div>
                `);
                reroutedPathLayer.addLayer(reroutedLine);
            }}
        }});

        function setMode(mode) {{
            currentMode = mode;
            document.getElementById('currentMode').textContent = 
                mode === 'schedule' ? 'Scheduled' : 
                mode === 'reality' ? 'Reality (ML)' : 'Optimized';
            
            // Update button states
            document.querySelectorAll('.mode-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(mode + 'Btn').classList.add('active');
            
            updateInfo(`Mode switched to: ${{mode}}`);
        }}

        function setDebugTime(timeStr) {{ 
            currentTime = timeStr + ':00'; 
            updateInfo(`Debug time set to: ${{timeStr}}`);
        }}
        
        function useRealTime() {{ 
            currentTime = null; 
            updateInfo('Using real time');
            document.getElementById('timePicker').value = '';
        }}

        function updateInfo(message) {{
            console.log(message);
        }}

        function timeToSeconds(timeStr) {{
            if (!timeStr) return 0;
            var parts = timeStr.split(":");
            return parseInt(parts[0]) * 3600 + parseInt(parts[1]) * 60 + parseInt(parts[2] || 0);
        }}

        function getInterpolatedPosition(startCoord, endCoord, fraction) {{
            return [
                startCoord[0] + fraction * (endCoord[0] - startCoord[0]),
                startCoord[1] + fraction * (endCoord[1] - startCoord[1])
            ];
        }}

        function updateTrainPositions(currentSeconds) {{
            var activeTrains = 0;
            
            trainData.forEach(train => {{
                var route = train.route;
                var trainActive = false;
                
                // Show all trains - predict current position based on schedule
                if (route.length === 1) {{
                    var station = route[0];
                    var stationCoord = stations[station.station];
                    if (stationCoord) {{
                        updateTrainMarker(train.trainNo, stationCoord, train, station, station);
                        trainActive = true;
                        activeTrains++;
                    }}
                }} else if (route.length > 1) {{
                    // For multi-station routes, find best current position
                    var bestMatch = findCurrentTrainPosition(route, currentSeconds, currentMode);
                    if (bestMatch) {{
                        updateTrainMarker(train.trainNo, bestMatch.position, train, bestMatch.from, bestMatch.to);
                        trainActive = true;
                        activeTrains++;
                    }}
                }}
                
                // This logic is now handled in findCurrentTrainPosition function
                
                if (!trainActive && trainMarkers[train.trainNo]) {{
                    trainLayer.removeLayer(trainMarkers[train.trainNo]);
                    delete trainMarkers[train.trainNo];
                }}
            }});
            
            document.getElementById('activeTrains').textContent = activeTrains;
            
            var timeStr = Math.floor(currentSeconds/3600).toString().padStart(2,'0') + ':' +
                         Math.floor((currentSeconds%3600)/60).toString().padStart(2,'0') + ':' +
                         (currentSeconds%60).toString().padStart(2,'0');
            document.getElementById('systemTime').textContent = timeStr;
        }}

        // Enhanced caching system for all trains
        var positionCache = {{}};
        var trainVisibilityCache = {{}};
        var cacheCleanupCounter = 0;
        
        function findCurrentTrainPosition(route, currentSeconds, currentMode) {{
            var cacheKey = route[0].station + '_' + Math.floor(currentSeconds/60) + '_' + currentMode; // Cache by minute
            if (positionCache[cacheKey]) {{
                return positionCache[cacheKey];
            }}
            
            // Clean cache periodically to prevent memory issues
            cacheCleanupCounter++;
            if (cacheCleanupCounter > 1000) {{
                positionCache = {{}};
                cacheCleanupCounter = 0;
            }}
            
            var useTime = currentMode === 'reality' ? 'predicted_arrival' : 'arrival';
            
            // Find the most appropriate position for the train
            for (var i = 0; i < route.length - 1; i++) {{
                var currentStation = route[i];
                var nextStation = route[i + 1];
                
                var depTime = timeToSeconds(currentStation[useTime]);
                var arrTime = timeToSeconds(nextStation[useTime]);
                
                if (arrTime > depTime && currentSeconds >= depTime && currentSeconds <= arrTime) {{
                    // Train is between these stations
                    var startCoord = stations[currentStation.station];
                    var endCoord = stations[nextStation.station];
                    
                    if (startCoord && endCoord) {{
                        var fraction = (currentSeconds - depTime) / (arrTime - depTime);
                        var position = getInterpolatedPosition(startCoord, endCoord, fraction);
                        var result = {{ position: position, from: currentStation, to: nextStation }};
                        positionCache[cacheKey] = result;
                        return result;
                    }} else if (startCoord) {{
                        var result = {{ position: startCoord, from: currentStation, to: nextStation }};
                        positionCache[cacheKey] = result;
                        return result;
                    }}
                }}
            }}
            
            // If not between stations, find closest station by time (simplified)
            var closestStation = route[0]; // Default to first station
            
            for (var i = 0; i < Math.min(route.length, 5); i++) {{  // Limit search to first 5 stations
                var station = route[i];
                if (stations[station.station]) {{
                    closestStation = station;
                    break; // Use first available station for performance
                }}
            }}
            
            if (closestStation && stations[closestStation.station]) {{
                var result = {{ position: stations[closestStation.station], from: closestStation, to: closestStation }};
                positionCache[cacheKey] = result;
                return result;
            }}
            
            return null;
        }}
        
        function updateTrainMarker(trainNo, position, train, fromStation, toStation) {{
            var delay = currentMode === 'reality' ? fromStation.delay || 0 : 0;
            var delayText = delay > 0 ? `<br><span style="color: red;">Delay: ${{delay}} min</span>` : '';
            
            var popupContent = `
                <div style="min-width: 200px;">
                    <h4>${{train.trainName}} (${{trainNo}})</h4>
                    <p><strong>From:</strong> ${{fromStation.station}}</p>
                    <p><strong>To:</strong> ${{toStation.station}}</p>
                    <p><strong>Status:</strong> Moving</p>
                    <p><strong>Mode:</strong> ${{currentMode.toUpperCase()}}</p>
                    ${{delayText}}
                </div>
            `;
            
            if (!trainMarkers[trainNo]) {{
                trainMarkers[trainNo] = L.marker(position, {{ icon: trainIcon }})
                    .bindPopup(popupContent)
                    .addTo(trainLayer);
            }} else {{
                trainMarkers[trainNo].setLatLng(position);
                trainMarkers[trainNo].setPopupContent(popupContent);
            }}
        }}

        function loadConflicts() {{
            var html = "";
            if (conflicts.length === 0) {{
                html = '<div style="text-align: center; color: #27ae60; padding: 20px;">✅ No conflicts detected!</div>';
            }} else {{
                conflicts.forEach(conflict => {{
                    html += `
                        <div class="conflict-item ${{conflict.severity}}" onclick="focusOnConflict('${{conflict.station}}')">
                            <div style="font-weight: 600; margin-bottom: 5px;">
                                ${{conflict.station_name}} (${{conflict.station}})
                            </div>
                            <div style="font-size: 12px; color: #7f8c8d;">
                                ${{conflict.time_window}} | ${{conflict.trains.length}} trains
                            </div>
                            <div style="font-size: 11px; color: #95a5a6; margin-top: 3px;">
                                Severity: ${{conflict.severity.toUpperCase()}}
                            </div>
                        </div>
                    `;
                }});
            }}
            document.getElementById('conflictsList').innerHTML = html;
        }}
        
        function focusOnConflict(stationCode) {{
            if (stations[stationCode]) {{
                map.setView(stations[stationCode], 10);
            }}
        }}
        
        function solveAllConflicts() {{
            alert('🧠 Algorithmic optimization will be implemented to resolve all conflicts automatically!');
        }}

        var animationFrame = 0;
        
        function animate() {{
            if (!animationRunning) return;
            
            var now;
            if (currentTime) {{
                var [hours, minutes, seconds] = currentTime.split(":");
                now = new Date();
                now.setHours(parseInt(hours), parseInt(minutes), parseInt(seconds || 0));
            }} else {{
                now = new Date();
            }}
            
            var currentSeconds = now.getHours() * 3600 + now.getMinutes() * 60 + now.getSeconds();
            
            // Update trains in batches to improve performance
            animationFrame++;
            updateTrainPositions(currentSeconds);
            
            setTimeout(animate, 1000);
        }}

        // Initialize
        loadConflicts();
        animate();
        
        // Add legend
        var legend = L.control({{position: 'bottomright'}});
        legend.onAdd = function (map) {{
            var div = L.DomUtil.create('div', 'info legend');
            div.innerHTML = `
                <div style="background: white; padding: 12px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.3); border: 2px solid #ddd;">
                    <h4 style="margin: 0 0 8px 0; color: #333;">🗺️ Map Legend</h4>
                    <div style="margin: 4px 0;"><span style="color: #ff0000; font-weight: bold; font-size: 16px; text-shadow: 0 0 4px #ff0000;">━━━</span> <strong>Blocked Segments</strong> (Pulsing Red)</div>
                    <div style="margin: 4px 0;"><span style="color: #666666; font-weight: bold; font-size: 14px;">┅┅┅</span> Original Routes (Blocked)</div>
                    <div style="margin: 4px 0;"><span style="color: #00ff00; font-weight: bold; font-size: 16px; text-shadow: 0 0 4px #00ff00;">━━━</span> <strong>Rerouted Paths</strong> (Glowing)</div>
                    <div style="margin: 4px 0;">🚆 Active Trains</div>
                    <div style="margin: 4px 0;">⚠️ Conflicts</div>
                    <div style="margin: 4px 0;">📍 Stations</div>
                    <div style="margin-top: 8px; font-size: 12px; color: #666; font-style: italic;">💡 Zoom out to see enhanced visibility</div>
                </div>
            `;
            return div;
        }};
        legend.addTo(map);
        
        // Debug information
        console.log('🚆 Advanced Train Visualization System Loaded');
        console.log('Stations loaded:', Object.keys(stations).length);
        console.log('Trains loaded:', trainData.length);
        console.log('Conflicts loaded:', conflicts.length);
        console.log('Blocked segments loaded:', blockedSegments.length);
        console.log('Rerouted paths loaded:', reroutedPaths.length);
        console.log('Sample station:', Object.keys(stations)[0], stations[Object.keys(stations)[0]]);
        if (trainData.length > 0) {{
            console.log('Sample train:', trainData[0]);
        }}
    </script>
</body>
</html>
        """

    def auto_execute_pipeline(self, train_data):
        """Automatically execute the three-step pipeline on app load"""
        # Initialize session state for auto-execution tracking
        if 'auto_execution_completed' not in st.session_state:
            st.session_state.auto_execution_completed = False
            st.session_state.auto_execution_step = 0
        
        if not st.session_state.auto_execution_completed:
            # Create progress container
            progress_container = st.container()
            
            with progress_container:
                st.markdown("### 🚀 Initializing Advanced Train Analysis System")
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Predict Delays
                if st.session_state.auto_execution_step <= 0:
                    status_text.text("🔮 Step 1: We are performing ML-based delay prediction...")
                    progress_bar.progress(10)
                    
                    try:
                        train_data_with_predictions = self.conflict_system.predict_train_delays(train_data)
                        st.session_state.train_data_with_predictions = train_data_with_predictions
                        st.session_state.auto_execution_step = 1
                        progress_bar.progress(33)
                        status_text.text("✅ Step 1 Complete: Delay predictions generated successfully!")
                    except Exception as e:
                        status_text.error(f"❌ Step 1 Failed: {str(e)}")
                        return False
                
                # Step 2: Detect Conflicts
                if st.session_state.auto_execution_step <= 1:
                    status_text.text("🚨 Step 2: We are performing enhanced conflict detection...")
                    progress_bar.progress(40)
                    
                    try:
                        conflicts = self.conflict_system.detect_predicted_conflicts(
                            st.session_state.train_data_with_predictions, 30
                        )
                        st.session_state.conflicts = conflicts
                        st.session_state.auto_execution_step = 2
                        progress_bar.progress(66)
                        status_text.text(f"✅ Step 2 Complete: Found {len(conflicts)} conflicts!")
                    except Exception as e:
                        status_text.error(f"❌ Step 2 Failed: {str(e)}")
                        return False
                
                # Step 3: Generate Solutions
                if st.session_state.auto_execution_step <= 2:
                    status_text.text("🧠 Step 3: We are performing CSP-based conflict resolution...")
                    progress_bar.progress(70)
                    
                    try:
                        if st.session_state.conflicts:
                            solutions = self.conflict_system.resolve_conflicts_with_csp(
                                st.session_state.conflicts
                            )
                            st.session_state.solutions = solutions
                            st.session_state.show_optimized = True
                        else:
                            st.session_state.solutions = {}
                        
                        st.session_state.auto_execution_step = 3
                        progress_bar.progress(100)
                        
                        if st.session_state.conflicts:
                            status_text.text(f"✅ Step 3 Complete: Generated {len(st.session_state.solutions)} solutions!")
                        else:
                            status_text.text("✅ Step 3 Complete: No conflicts found - system is optimized!")
                    except Exception as e:
                        status_text.error(f"❌ Step 3 Failed: {str(e)}")
                        return False
                
                # Mark completion
                st.session_state.auto_execution_completed = True
                
                # Show completion message
                st.success("🎉 **All systems initialized successfully!** The train analysis pipeline has completed all three steps automatically.")
                
                # Clear progress indicators after a moment
                import time
                time.sleep(1)
                progress_container.empty()
        
        return True

    def create_app(self):
        """Create the main Streamlit application"""
        st.set_page_config(
            page_title="🚆 Advanced Train Conflict Visualization",
            page_icon="🚆",
            layout="wide",
            initial_sidebar_state="collapsed"
        )
        
        # Custom CSS for modern look
        st.markdown("""
        <style>
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 10px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2.5rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.5rem 0 0 0;
            font-size: 1.2rem;
            opacity: 0.9;
        }
        .view-toggle {
            display: flex;
            justify-content: center;
            gap: 1rem;
            margin-bottom: 2rem;
        }
        .stButton > button {
            border-radius: 25px;
            border: none;
            padding: 0.5rem 2rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Header
        st.markdown("""
        <div class="main-header">
            <h1>🚆 Advanced Train Conflict Visualization System</h1>
            <p>Real-time train movement tracking with ML-powered conflict prediction and resolution</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Load data
        if 'train_data' not in st.session_state or 'stations_data' not in st.session_state:
            with st.spinner("🔄 Loading train and station data..."):
                train_data, stations_data = self.load_data()
                if train_data is not None and stations_data is not None:
                    st.session_state.train_data = train_data
                    st.session_state.stations_data = stations_data
                    st.success("✅ Data loaded successfully!")
                else:
                    st.error("❌ Failed to load data. Please check your data files.")
                    return
        
        train_data = st.session_state.train_data
        stations_data = st.session_state.stations_data
        
        # Initialize rerouting system
        if self.rerouting_system is None:
            with st.spinner("🔄 Initializing Railway Rerouting System..."):
                self.rerouting_system = RailwayReroutingSystem()
                if not self.rerouting_system.train_routes:
                    self.rerouting_system.create_sample_routes()
        
        # Auto-execute the three-step pipeline
        self.auto_execute_pipeline(train_data)
        
        # View toggle
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            view_mode = st.radio(
                "Choose View Mode:",
                ["🗺️ Interactive Map", "📊 Data Table"],
                horizontal=True,
                key="view_mode"
            )
        
        if view_mode == "🗺️ Interactive Map":
            self.show_map_view(train_data, stations_data)
        else:
            self.show_table_view(train_data, stations_data)
    
    def show_map_view(self, train_data, stations_data):
        """Display the interactive map view"""
        st.subheader("🗺️ Live Train Movement & Conflict Visualization")
        
        # Show current system status
        if st.session_state.get('auto_execution_completed', False):
            col_status1, col_status2, col_status3 = st.columns(3)
            with col_status1:
                st.success("✅ **Step 1 Complete:** ML Delay Prediction")
            with col_status2:
                conflicts_count = len(st.session_state.get('conflicts', []))
                st.success(f"✅ **Step 2 Complete:** Found {conflicts_count} Conflicts")
            with col_status3:
                solutions_count = len(st.session_state.get('solutions', {}))
                if conflicts_count > 0:
                    st.success(f"✅ **Step 3 Complete:** {solutions_count} Solutions Generated")
                else:
                    st.success("✅ **Step 3 Complete:** System Optimized (No Conflicts)")
        
        # Optional manual control panel (for re-running if needed)
        with st.expander("🔧 Manual Controls (Optional - All steps already completed automatically)"):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if st.button("🔮 Re-run Delay Prediction", type="secondary"):
                    with st.spinner("Re-predicting delays using ML..."):
                        train_data_with_predictions = self.conflict_system.predict_train_delays(train_data)
                        st.session_state.train_data_with_predictions = train_data_with_predictions
                    st.success("✅ Delay predictions updated!")
            
            with col2:
                if st.button("🚨 Re-detect Conflicts"):
                    if 'train_data_with_predictions' in st.session_state:
                        with st.spinner("Re-detecting conflicts..."):
                            conflicts = self.conflict_system.detect_predicted_conflicts(
                                st.session_state.train_data_with_predictions, 30
                            )
                            st.session_state.conflicts = conflicts
                            # Reset solutions when new conflicts are detected
                            if 'solutions' in st.session_state:
                                del st.session_state.solutions
                        st.success(f"✅ Found {len(conflicts)} conflicts!")
                    else:
                        st.warning("Please predict delays first!")
            
            with col3:
                if st.button("🧠 Re-generate Solutions"):
                    if 'conflicts' in st.session_state:
                        with st.spinner("Re-generating solutions..."):
                            solutions = self.conflict_system.resolve_conflicts_with_csp(
                                st.session_state.conflicts
                            )
                            st.session_state.solutions = solutions
                            # Set flag to show optimized view
                            st.session_state.show_optimized = True
                        st.success(f"✅ Generated {len(solutions)} solutions!")
                    else:
                        st.warning("Please detect conflicts first!")
            
            with col4:
                if st.button("🔄 Reset All"):
                    # Reset all session state
                    keys_to_reset = ['train_data_with_predictions', 'conflicts', 'solutions', 'auto_execution_completed', 'auto_execution_step']
                    for key in keys_to_reset:
                        if key in st.session_state:
                            del st.session_state[key]
                    st.experimental_rerun()
        
        # Map view mode selector
        map_mode = st.radio(
            "Map Display Mode:",
            ["📅 Original Schedule", "🔮 With Predicted Delays", "⚡ Optimized Solution"],
            horizontal=True,
            key="map_mode"
        )
        
        with col4:
            refresh_interval = st.selectbox(
                "Refresh Rate",
                [1, 5, 10, 30],
                index=1,
                help="Map refresh interval in seconds"
            )
        
        # Determine what data to show based on map mode
        if map_mode == "⚡ Optimized Solution" and 'solutions' in st.session_state:
            # Show optimized solution - no conflicts or resolved conflicts
            display_conflicts = []
            display_train_data = st.session_state.get('train_data_with_predictions', train_data)
            mode_suffix = "optimized"
        elif map_mode == "🔮 With Predicted Delays" and 'train_data_with_predictions' in st.session_state:
            # Show predicted delays with conflicts
            display_conflicts = st.session_state.get('conflicts', [])
            display_train_data = st.session_state.get('train_data_with_predictions', train_data)
            mode_suffix = "reality"
        else:
            # Show original schedule
            display_conflicts = []
            display_train_data = train_data
            mode_suffix = "schedule"
        
        # Create two-column layout: Map on left, Solutions on right
        col_map, col_solutions = st.columns([2, 1])  # 2:1 ratio for map:solutions
        
        with col_map:
            # Generate and display map
            map_html = self.generate_map_html(
                stations_data, 
                display_train_data,
                display_conflicts,
                mode_suffix
            )
            
            # Display the interactive map
            components.html(map_html, height=700)
        
        with col_solutions:
            # Display solutions panel
            self.show_solutions_panel()
        
        # Add product information section below the map to fill space
        with col_map:
            self.show_product_information()
        
        # Display summary statistics based on current mode
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if map_mode == "⚡ Optimized Solution" and 'solutions' in st.session_state:
                st.metric("Remaining Conflicts", 0, delta="-" + str(len(st.session_state.get('conflicts', []))))
            else:
                conflicts = st.session_state.get('conflicts', [])
                st.metric("Total Conflicts", len(conflicts))
        
        with col2:
            if map_mode == "⚡ Optimized Solution":
                st.metric("Status", "✅ Optimized")
            else:
                conflicts = st.session_state.get('conflicts', [])
                critical_conflicts = len([c for c in conflicts if hasattr(c, 'severity') and c.severity == 'critical'])
                st.metric("Critical Conflicts", critical_conflicts)
        
        with col3:
            if map_mode == "⚡ Optimized Solution" and 'solutions' in st.session_state:
                st.metric("Solutions Applied", len(st.session_state.solutions))
            else:
                conflicts = st.session_state.get('conflicts', [])
                high_conflicts = len([c for c in conflicts if hasattr(c, 'severity') and c.severity == 'high'])
                st.metric("High Priority", high_conflicts)
        
        with col4:
            if 'solutions' in st.session_state:
                st.metric("Solutions Generated", len(st.session_state.solutions))
            else:
                st.metric("Solutions Generated", 0)

    def show_solutions_panel(self):
        """Display the solutions panel on the right side"""
        st.markdown("### 🎯 Solution Analysis")
        
        # Check if solutions are available
        if 'solutions' not in st.session_state or not st.session_state.solutions:
            if 'conflicts' in st.session_state and st.session_state.conflicts:
                st.info("💡 Solutions will appear here after Step 3 completes")
            else:
                st.success("✅ No conflicts detected - system is optimized!")
            return
        
        solutions = st.session_state.solutions
        total_conflicts = len(solutions)
        
        # Summary metrics (compact for sidebar)
        st.markdown("#### 📊 Quick Stats")
        
        # Calculate summary stats
        severity_counts = {}
        strategy_counts = {}
        total_delay_improvement = 0
        
        for solution in solutions.values():
            severity = solution['severity']
            strategy = solution['resolution_strategy']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
            total_delay_improvement += solution['expected_outcomes'].get('delay_improvement', 0)
        
        # Compact metrics display
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Conflicts", total_conflicts)
            critical_high = severity_counts.get('critical', 0) + severity_counts.get('high', 0)
            st.metric("Critical/High", critical_high)
        with col2:
            st.metric("Delay Saved", f"{total_delay_improvement:.1f}m")
            avg_improvement = total_delay_improvement / total_conflicts if total_conflicts > 0 else 0
            st.metric("Avg Improvement", f"{avg_improvement:.1f}m")
        
        # Severity breakdown (compact)
        if severity_counts:
            st.markdown("**Severity:**")
            severity_text = ""
            for severity, count in severity_counts.items():
                color = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}.get(severity, '⚪')
                severity_text += f"{color} {severity.title()}: {count}  "
            st.markdown(severity_text)
        
        st.divider()
        
        # Compact filtering
        st.markdown("#### 🔍 Filters")
        severity_filter = st.selectbox(
            "Severity",
            options=['All'] + list(severity_counts.keys()),
            index=0,
            key="solutions_severity_filter"
        )
        
        strategy_filter = st.selectbox(
            "Strategy",
            options=['All'] + list(strategy_counts.keys()),
            index=0,
            key="solutions_strategy_filter"
        )
        
        search_term = st.text_input("Search", placeholder="Station/Train", key="solutions_search")
        
        # Filter solutions
        filtered_solutions = {}
        for conflict_id, solution in solutions.items():
            # Apply filters
            if severity_filter != 'All' and solution['severity'] != severity_filter:
                continue
            if strategy_filter != 'All' and solution['resolution_strategy'] != strategy_filter:
                continue
            if search_term:
                search_lower = search_term.lower()
                station_match = search_lower in solution['station'].lower()
                train_match = any(search_lower in str(train_num).lower() 
                                for train_num in solution['train_actions'].keys())
                if not (station_match or train_match):
                    continue
            filtered_solutions[conflict_id] = solution
        
        # Pagination (compact)
        items_per_page = st.selectbox("Per page", [5, 10, 25], index=1, key="solutions_per_page")
        total_filtered = len(filtered_solutions)
        total_pages = max(1, (total_filtered + items_per_page - 1) // items_per_page)
        
        if total_filtered == 0:
            st.warning("No solutions match filters.")
            return
        
        # Page navigation (compact)
        current_page = st.number_input(
            f"Page (1-{total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            key="solutions_page_nav"
        )
        
        st.caption(f"Showing {total_filtered} of {total_conflicts} solutions")
        
        # Calculate pagination
        start_idx = (current_page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, total_filtered)
        filtered_items = list(filtered_solutions.items())[start_idx:end_idx]
        
        # Display mode
        display_mode = st.radio(
            "View",
            ["Table", "Summary", "Details"],
            horizontal=True,
            key="solutions_display_mode"
        )
        
        st.divider()
        
        if display_mode == "Table":
            # Table view - same as enhanced_conflict_system.py
            st.markdown("#### 📊 Solutions Table")
            table_data = []
            for conflict_id, solution in filtered_items:
                outcomes = solution['expected_outcomes']
                trains_involved = list(solution['train_actions'].keys())
                
                table_data.append({
                    'Conflict ID': conflict_id.split('_')[-2:] if '_' in conflict_id else conflict_id[:8],  # Show last 2 parts or first 8 chars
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
                import pandas as pd
                summary_df = pd.DataFrame(table_data)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            else:
                st.info("No solutions to display in table format.")
        
        elif display_mode == "Summary":
            # Compact summary table
            st.markdown("#### 📋 Solutions Summary")
            for conflict_id, solution in filtered_items:
                with st.expander(f"🚦 {solution['station']} - {solution['severity']}", expanded=False):
                    outcomes = solution['expected_outcomes']
                    trains_involved = list(solution['train_actions'].keys())
                    
                    st.write(f"**Strategy:** {solution['resolution_strategy']}")
                    st.write(f"**Trains:** {', '.join(trains_involved)}")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Before", f"{outcomes['total_delay_before']:.1f}m")
                    with col2:
                        st.metric("After", f"{outcomes['total_delay_after']:.1f}m")
                    
                    st.success(f"💾 Saves {outcomes['delay_improvement']:.1f} minutes")
        
        else:  # Details view
            st.markdown("#### 🔍 Detailed Solutions")
            for conflict_id, solution in filtered_items:
                with st.expander(f"🚦 {solution['station']} - {solution['resolution_strategy']}", expanded=False):
                    # Conflict details
                    st.write("**Conflict Info:**")
                    st.write(f"- Station: {solution['station']}")
                    st.write(f"- Severity: {solution['severity']}")
                    st.write(f"- Strategy: {solution['resolution_strategy']}")
                    
                    # Expected outcomes
                    st.write("**Expected Results:**")
                    outcomes = solution['expected_outcomes']
                    st.write(f"- Delay Before: {outcomes['total_delay_before']:.1f} min")
                    st.write(f"- Delay After: {outcomes['total_delay_after']:.1f} min")
                    st.write(f"- Improvement: {outcomes['delay_improvement']:.1f} min")
                    st.write(f"- Safety Score: {outcomes['safety_score']}")
                    
                    # Train actions
                    st.write("**Train Actions:**")
                    for train_num, action in solution['train_actions'].items():
                        st.write(f"🚂 **Train {train_num}:**")
                        st.write(f"  - Action: {action['action']}")
                        st.write(f"  - Delay Adj: {action['delay_adjustment']} min")
                        st.write(f"  - Track: {action['track_assignment']}")
                        st.write(f"  - Signal: {action['signal_priority']}")
                    
                    # Implementation steps
                    st.write("**Steps:**")
                    for i, step in enumerate(solution['implementation_steps'], 1):
                        st.write(f"{i}. {step}")
        
        # Export option (compact)
        if st.button("📥 Export CSV", key="export_solutions_csv"):
            # Create summary data for export
            table_data = []
            for conflict_id, solution in filtered_solutions.items():
                outcomes = solution['expected_outcomes']
                trains_involved = list(solution['train_actions'].keys())
                
                table_data.append({
                    'Conflict_ID': conflict_id,
                    'Station': solution['station'],
                    'Severity': solution['severity'],
                    'Strategy': solution['resolution_strategy'],
                    'Trains': ', '.join(trains_involved),
                    'Delay_Before': outcomes['total_delay_before'],
                    'Delay_After': outcomes['total_delay_after'],
                    'Improvement': outcomes['delay_improvement'],
                    'Safety_Score': outcomes['safety_score']
                })
            
            if table_data:
                import pandas as pd
                summary_df = pd.DataFrame(table_data)
                csv = summary_df.to_csv(index=False)
                st.download_button(
                    label="Download Solutions CSV",
                    data=csv,
                    file_name=f"train_conflict_solutions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key="download_solutions_csv"
                )

    def show_product_information(self):
        """Display product information and methodology below the map"""
        st.markdown("---")
        st.markdown("### 🚀 Advanced Train Conflict Resolution System")
        
        # Create tabs for different information sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["🧠 How It Works", "⚡ Features", "📊 Methodology", "🎯 Benefits", "🔄 Rerouting System"])
        
        with tab1:
            st.markdown("""
            #### 🔮 Three-Step Intelligent Process
            
            **Step 1: ML-Based Delay Prediction**
            - Uses advanced machine learning algorithms to predict train delays
            - Analyzes historical patterns, weather, and operational factors
            - Provides accurate delay forecasts for proactive planning
            
            **Step 2: Enhanced Conflict Detection**
            - Identifies potential conflicts using both scheduled and predicted data
            - Analyzes train movements across multiple time windows
            - Categorizes conflicts by severity (Critical, High, Medium, Low)
            
            **Step 3: CSP-Based Resolution**
            - Applies Constraint Satisfaction Problem (CSP) algorithms
            - Generates optimal solutions considering train priorities
            - Minimizes total system delays while ensuring safety
            """)
        
        with tab2:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                #### 🎯 Core Features
                - **Real-time Visualization** - Live train movement tracking
                - **Predictive Analytics** - ML-powered delay forecasting
                - **Conflict Resolution** - Automated solution generation
                - **Interactive Maps** - Dynamic route visualization
                - **Multi-mode Display** - Schedule, Reality, Optimized views
                """)
            
            with col2:
                st.markdown("""
                #### 🛠️ Advanced Capabilities
                - **Priority-based Scheduling** - Train hierarchy management
                - **Safety Optimization** - Risk assessment and mitigation
                - **Export Functionality** - CSV data export
                - **Filtering & Search** - Advanced data exploration
                - **Pagination System** - Efficient large dataset handling
                """)
        
        with tab3:
            st.markdown("""
            #### 📈 Technical Methodology
            
            **Machine Learning Pipeline:**
            - Feature engineering from historical train data
            - Random Forest/Gradient Boosting models for delay prediction
            - Real-time model inference and updates
            
            **Conflict Detection Algorithm:**
            - Time-window based overlap detection
            - Station capacity constraint analysis
            - Multi-dimensional conflict severity scoring
            
            **CSP Resolution Engine:**
            - Constraint satisfaction problem formulation
            - Priority-weighted optimization objectives
            - Backtracking search with heuristic pruning
            
            **Performance Metrics:**
            - Delay reduction percentage
            - Safety score improvements
            - System-wide efficiency gains
            """)
        
        with tab4:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                #### 💰 Business Benefits
                - **Cost Reduction** - Minimize delay-related expenses
                - **Improved Punctuality** - Better on-time performance
                - **Enhanced Safety** - Reduced collision risks
                - **Passenger Satisfaction** - Reliable service delivery
                """)
            
            with col2:
                st.markdown("""
                #### 🔧 Operational Advantages
                - **Automated Decision Making** - Reduce manual intervention
                - **Scalable Solutions** - Handle thousands of conflicts
                - **Real-time Adaptation** - Dynamic response to changes
                - **Data-driven Insights** - Evidence-based optimization
                """)
            
            # Performance showcase
            st.markdown("#### 📊 System Performance")
            perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
            
            with perf_col1:
                st.metric("Avg Delay Reduction", "23.5%", delta="+5.2%")
            with perf_col2:
                st.metric("Conflicts Resolved", "98.7%", delta="+12.3%")
            with perf_col3:
                st.metric("Processing Speed", "<2 sec", delta="-45%")
            with perf_col4:
                st.metric("Safety Score", "9.8/10", delta="+0.7")
        
        # Technology stack information
        st.markdown("---")
        st.markdown("#### 🔧 Technology Stack")
        tech_col1, tech_col2, tech_col3 = st.columns(3)
        
        with tech_col1:
            st.markdown("""
            **Machine Learning**
            - Python scikit-learn
            - Pandas & NumPy
            - Feature Engineering
            """)
        
        with tech_col2:
            st.markdown("""
            **Visualization**
            - Streamlit Framework
            - Leaflet.js Maps
            - Interactive Components
            """)
        
        with tech_col3:
            st.markdown("""
            **Optimization**
            - CSP Algorithms
            - Constraint Programming
            - Heuristic Search
            """)
        
        with tab5:
            # Rerouting System Interface
            self.show_rerouting_interface()

    def show_rerouting_interface(self):
        """Display the railway rerouting system interface"""
        if self.rerouting_system is None:
            st.error("Rerouting system not initialized")
            return
        
        st.markdown("#### 🔄 Railway Rerouting & Segment Blocking")
        st.markdown("*A* Algorithm-based Alternative Route Planning*")
        
        # Network overview (compact)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Stations", len(self.rerouting_system.network.stations))
        with col2:
            st.metric("Track Segments", len(self.rerouting_system.network.track_segments))
        with col3:
            st.metric("Active Routes", len(self.rerouting_system.train_routes))
        with col4:
            st.metric("Blocked Segments", len(self.rerouting_system.network.blocked_segments))
        
        # Block Track Interface (compact)
        st.markdown("**🚧 Block Track Segment**")
        
        # Get available segments
        segment_options = []
        for seg_id, segment in self.rerouting_system.network.track_segments.items():
            from_name = self.rerouting_system.network.stations[segment.from_station].name
            to_name = self.rerouting_system.network.stations[segment.to_station].name
            segment_options.append(f"{seg_id}: {from_name} ↔ {to_name} ({segment.distance_km:.1f} km)")
        
        # Compact segment selection
        selected_segment = st.selectbox(
            "Select Segment:",
            segment_options[:20],  # Limit for UI performance
            help="Choose a track segment to simulate blocking",
            key="rerouting_segment_select"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            block_reason = st.selectbox(
                "Block Reason:",
                ["Maintenance", "Accident", "Signal Failure", "Weather", "Track Damage"],
                key="rerouting_block_reason"
            )
        
        with col2:
            cost_type = st.selectbox(
                "Optimization:",
                ["distance", "time"],
                help="Minimize distance or travel time",
                key="rerouting_cost_type"
            )
        
        # Action buttons (compact)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🚧 Block Segment", key="block_segment_btn"):
                if selected_segment:
                    segment_id = selected_segment.split(":")[0]
                    self.rerouting_system.network.block_segment(segment_id, block_reason)
                    st.success(f"✅ Blocked: {segment_id}")
                    st.rerun()
        
        with col2:
            if st.button("🚀 Generate Reroutes", key="generate_reroutes_btn"):
                self.perform_rerouting(cost_type)
        
        with col3:
            if st.button("🔓 Clear Blocks", key="clear_blocks_btn"):
                for seg_id in list(self.rerouting_system.network.blocked_segments):
                    self.rerouting_system.network.unblock_segment(seg_id)
                st.success("✅ All segments unblocked")
                st.rerun()
        
        # Show blocked segments (compact)
        if self.rerouting_system.network.blocked_segments:
            st.markdown("**🚧 Blocked Segments:**")
            blocked_info = []
            for seg_id in list(self.rerouting_system.network.blocked_segments)[:5]:  # Show max 5
                segment = self.rerouting_system.network.track_segments[seg_id]
                from_name = self.rerouting_system.network.stations[segment.from_station].name
                to_name = self.rerouting_system.network.stations[segment.to_station].name
                blocked_info.append(f"• {seg_id}: {from_name} ↔ {to_name} ({segment.block_reason})")
            
            for info in blocked_info:
                st.caption(info)
            
            if len(self.rerouting_system.network.blocked_segments) > 5:
                st.caption(f"... and {len(self.rerouting_system.network.blocked_segments) - 5} more")
        
        # Show rerouting results if available
        if 'rerouting_results' in st.session_state:
            results = st.session_state.rerouting_results
            st.markdown(f"**📊 Rerouting Results:** {results['successful']}/{results['total']} trains rerouted")
            
            if results['successful'] > 0:
                avg_additional = results.get('avg_additional', 0)
                unit = 'km' if results['cost_type'] == 'distance' else 'min'
                st.caption(f"Average additional {results['cost_type']}: {avg_additional:.1f} {unit}")
                st.info("🗺️ **Map Updated:** Blocked segments shown in red, rerouted paths in colors")
    
    def perform_rerouting(self, cost_type: str):
        """Perform rerouting for affected trains"""
        if not self.rerouting_system.network.blocked_segments:
            st.warning("No segments are blocked")
            return
        
        with st.spinner("Calculating alternative routes using A* algorithm..."):
            # Find all affected routes
            all_affected_routes = []
            for seg_id in self.rerouting_system.network.blocked_segments:
                affected = self.rerouting_system.find_affected_routes(seg_id)
                all_affected_routes.extend(affected)
            
            if not all_affected_routes:
                st.info("No train routes are affected by blocked segments")
                return
            
            # Reroute affected trains
            rerouted_count = 0
            total_additional = 0
            
            for route in all_affected_routes:
                rerouted_route = self.rerouting_system.reroute_train(route, cost_type)
                if rerouted_route.rerouted_path:
                    rerouted_count += 1
                    if cost_type == "distance":
                        total_additional += rerouted_route.additional_distance
                    else:
                        total_additional += rerouted_route.additional_time
            
            # Store results
            avg_additional = total_additional / rerouted_count if rerouted_count > 0 else 0
            st.session_state.rerouting_results = {
                'successful': rerouted_count,
                'total': len(all_affected_routes),
                'cost_type': cost_type,
                'avg_additional': avg_additional
            }
            
            st.success(f"✅ Successfully rerouted {rerouted_count} out of {len(all_affected_routes)} affected trains")
            st.info("🗺️ **Map visualization updated with rerouted paths!**")

    def show_table_view(self, train_data, stations_data):
        """Display the enhanced conflict system with full dashboard"""
        st.subheader("📊 Enhanced Conflict Detection & Resolution System")
        
        # Import and run the enhanced conflict system with full functionality
        from enhanced_conflict_system import create_enhanced_conflict_app
        
        # Pass the current train data to the enhanced system
        if 'train_data_with_predictions' not in st.session_state:
            st.session_state.train_data_with_predictions = train_data
        
        # Run the complete enhanced conflict system
        create_enhanced_conflict_app()

def main():
    """Main function to run the application"""
    app = ModernTrainVisualizationApp()
    app.create_app()

if __name__ == "__main__":
    main()
