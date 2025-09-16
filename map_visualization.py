import json

def generate_map_html(stations, train_data):
    return f"""
<!DOCTYPE html>
<html>
<head>
    <title>Indian Railways Real-Time Schedule Visualization</title>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
    <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>
    <style>
        #map {{ height: 600px; width: 100%; }}
        .control-panel {{ 
            position: absolute; 
            top: 10px; 
            left: 10px; 
            z-index: 1000; 
            background: white; 
            padding: 10px; 
            border-radius: 5px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        }}
        .control-panel input[type="time"] {{
            margin: 2px;
            padding: 5px;
            border: 1px solid #ccc;
            border-radius: 3px;
        }}
        .control-panel button {{
            margin: 2px;
            padding: 5px 10px;
            background: #007cba;
            color: white;
            border: none;
            border-radius: 3px;
            cursor: pointer;
        }}
        .control-panel button:hover {{
            background: #005a87;
        }}
        #info {{ margin-top: 10px; font-size: 12px; }}
    </style>
</head>
<body>
    <div id="map"></div>
    <div class="control-panel">
        <div>
            <input type="time" id="timePicker" onchange="setDebugTime(this.value)">
            <button onclick="useRealTime()">Real Time</button>
        </div>
        <div id="info">Loading...</div>
    </div>

    <script>
        var map = L.map('map').setView([20.5937, 78.9629], 5);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        }}).addTo(map);

        var trainIcon = L.divIcon({{
            html: '🚆',
            iconSize: [30, 30],
            className: 'train-icon'
        }});

        var stations = {json.dumps(stations)};
        var trainData = {json.dumps(train_data)};
        
        var stationLayer = L.markerClusterGroup({{ maxClusterRadius: 30 }});
        var trainLayer = L.layerGroup();
        var trackLayer = L.layerGroup();
        
        map.addLayer(stationLayer);
        map.addLayer(trainLayer);
        map.addLayer(trackLayer);
        
        Object.entries(stations).forEach(([code, coords]) => {{
            var marker = L.marker(coords)
                .bindPopup(`<b>${{code}}</b>`);
            stationLayer.addLayer(marker);
        }});

        var trainMarkers = {{}};
        var currentTime = null;

        function setDebugTime(timeStr) {{ 
            currentTime = timeStr + ':00'; // Append seconds for consistency
            updateInfo(`Debug time set to: ${{timeStr}}`);
        }}
        
        function useRealTime() {{ 
            currentTime = null; 
            updateInfo('Using real time');
            document.getElementById('timePicker').value = '';
        }}

        function updateInfo(message) {{
            document.getElementById('info').innerHTML = message;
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
                
                for (var i = 0; i < route.length - 1; i++) {{
                    var currentStation = route[i];
                    var nextStation = route[i + 1];
                    
                    var depTime = timeToSeconds(currentStation.departure);
                    var arrTime = timeToSeconds(nextStation.arrival);
                    
                    if (currentSeconds >= depTime && currentSeconds <= arrTime && arrTime > depTime) {{
                        var fraction = (currentSeconds - depTime) / (arrTime - depTime);
                        var startCoord = stations[currentStation.station];
                        var endCoord = stations[nextStation.station];
                        
                        if (startCoord && endCoord) {{
                            var position = getInterpolatedPosition(startCoord, endCoord, fraction);
                            updateTrainMarker(train.trainNo, position, train, currentStation, nextStation);
                            trainActive = true;
                            activeTrains++;
                        }}
                        break;
                    }}
                }}
                
                if (!trainActive && trainMarkers[train.trainNo]) {{
                    trainLayer.removeLayer(trainMarkers[train.trainNo]);
                    delete trainMarkers[train.trainNo];
                }}
            }});
            
            updateInfo(`Active trains: ${{activeTrains}} | Time: ${{Math.floor(currentSeconds/3600).toString().padStart(2,'0')}}:${{Math.floor((currentSeconds%3600)/60).toString().padStart(2,'0')}}:${{(currentSeconds%60).toString().padStart(2,'0')}}`);
        }}

        function updateTrainMarker(trainNo, position, train, fromStation, toStation) {{
            var popupContent = `
                <b>${{train.trainName}} (${{trainNo}})</b><br>
                From: ${{fromStation.station}} (${{fromStation.departure}})<br>
                To: ${{toStation.station}} (${{toStation.arrival}})<br>
                Status: Moving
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

        function animate() {{
            var now;
            if (currentTime) {{
                var [hours, minutes, seconds] = currentTime.split(":");
                now = new Date();
                now.setHours(parseInt(hours), parseInt(minutes), parseInt(seconds || 0));
            }} else {{
                now = new Date();
            }}
            
            var currentSeconds = now.getHours() * 3600 + now.getMinutes() * 60 + now.getSeconds();
            updateTrainPositions(currentSeconds);
            
            setTimeout(animate, 1000);
        }}

        var overlayMaps = {{
            "Stations": stationLayer,
            "Trains": trainLayer,
            "Tracks": trackLayer
        }};
        
        L.control.layers(null, overlayMaps).addTo(map);
        
        animate();
        
        updateInfo('Map loaded successfully');
    </script>
</body>
</html>
"""