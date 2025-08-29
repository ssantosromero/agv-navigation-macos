import os
import cv2
import numpy as np
import base64
import threading
import time
import json
from ultralytics import YOLO
from flask import Flask, render_template, request, jsonify, Response
import webbrowser
from datetime import datetime

app = Flask(__name__)

# --- CLASE CONTROLADOR AGV ---
class SimpleAGVController:
    def __init__(self):
        self.kp = 0.6
        self.ki = 0.01
        self.kd = 0.08
        self.max_steering_angle = 25
        self.smoothing_window = 5
        
        # Variables PID
        self.integral_error = 0.0
        self.previous_error = 0.0
        self.steering_history = []
        
        # Variables para suavizado avanzado
        self.alpha = 0.3
        self.last_smooth_steering = 0.0
        self.velocity_limit = 5.0
        
        print("✅ Controlador AGV inicializado correctamente")
    
    def reset(self):
        self.integral_error = 0.0
        self.previous_error = 0.0
        self.steering_history = []
        self.last_smooth_steering = 0.0
    
    def update_params(self, kp, ki, kd, max_angle, alpha, vel_limit):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_steering_angle = max_angle
        self.alpha = alpha
        self.velocity_limit = vel_limit
        self.reset()
    
    def smooth_steering(self, raw_steering):
        exponential_smooth = self.alpha * raw_steering + (1 - self.alpha) * self.last_smooth_steering
        
        max_change = self.velocity_limit
        change = exponential_smooth - self.last_smooth_steering
        
        if abs(change) > max_change:
            limited_steering = self.last_smooth_steering + np.sign(change) * max_change
        else:
            limited_steering = exponential_smooth
        
        self.steering_history.append(limited_steering)
        if len(self.steering_history) > self.smoothing_window:
            self.steering_history.pop(0)
        
        moving_average = np.mean(self.steering_history) if self.steering_history else limited_steering
        final_steering = 0.7 * limited_steering + 0.3 * moving_average
        
        self.last_smooth_steering = final_steering
        return final_steering
    
    def compute_steering(self, image, results):
        try:
            if not results.boxes or len(results.boxes) == 0:
                return 0, None, {"error": "No detections", "confidence": 0}
            
            # Mejor detección
            best_box = None
            best_conf = 0
            
            for box in results.boxes:
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    best_box = box
            
            if best_box is None or best_conf < 0.5:
                return 0, None, {"error": f"Low confidence: {best_conf:.2f}", "confidence": best_conf}
            
            # Coordenadas de la caja
            x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Error lateral
            img_center = image.shape[1] // 2
            lateral_error = center_x - img_center
            normalized_error = lateral_error / (image.shape[1] / 2)
            
            # Control PID
            proportional = self.kp * normalized_error
            self.integral_error += normalized_error
            integral = self.ki * self.integral_error
            derivative = self.kd * (normalized_error - self.previous_error)
            self.previous_error = normalized_error
            
            # Anti-windup
            if abs(self.integral_error) > 50:
                self.integral_error = 50 * np.sign(self.integral_error)
            
            # Salida PID
            pid_output = proportional + integral + derivative
            raw_steering = np.clip(pid_output * self.max_steering_angle, 
                                 -self.max_steering_angle, 
                                 self.max_steering_angle)
            
            # Suavizar
            smooth_steering = self.smooth_steering(raw_steering)
            
            # Línea central
            h, w = image.shape[:2]
            centerline = [(center_x, y1), (center_x, center_y), (center_x, y2)]
            
            # Info de debugging
            debug_info = {
                "confidence": best_conf,
                "center_x": center_x,
                "img_center": img_center,
                "lateral_error": lateral_error,
                "raw_steering": raw_steering,
                "smooth_steering": smooth_steering,
                "box_size": f"{x2-x1}x{y2-y1}",
                "pid_components": {
                    "proportional": proportional,
                    "integral": integral,
                    "derivative": derivative
                }
            }
            
            return smooth_steering, centerline, debug_info
            
        except Exception as e:
            return 0, None, {"error": str(e), "confidence": 0}

# Variables globales
model = None
agv_controller = SimpleAGVController()
agv_mode = False
current_frame = None
current_steering = 0
current_debug = {}

# Inicializar modelo
try:
    model = YOLO('yolov8n.pt')
    print("✅ Modelo YOLO cargado")
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")

def visualize_agv_control(image, centerline, steering_angle):
    """Visualiza el control del AGV"""
    if centerline is None:
        return image
    
    try:
        overlay = image.copy()
        h, w = overlay.shape[:2]
        
        # Línea central (verde)
        for i in range(len(centerline) - 1):
            cv2.line(overlay, centerline[i], centerline[i+1], (0, 255, 0), 4)
        
        # Centro de imagen (azul)
        cv2.line(overlay, (w//2, 0), (w//2, h), (255, 0, 0), 2)
        
        # Dirección steering (rojo)
        center_bottom = (w//2, h - 60)
        steering_length = 80
        angle_rad = np.radians(steering_angle)
        steering_x = int(center_bottom[0] + steering_length * np.sin(angle_rad))
        steering_y = int(center_bottom[1] - steering_length * np.cos(angle_rad))
        
        cv2.arrowedLine(overlay, center_bottom, (steering_x, steering_y), (0, 0, 255), 5)
        
        # Textos
        cv2.putText(overlay, f'Steering: {steering_angle:.1f}°', 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        left_speed = 0.5 - (steering_angle / 30.0) * 0.3
        right_speed = 0.5 + (steering_angle / 30.0) * 0.3
        cv2.putText(overlay, f'L:{left_speed:.2f} R:{right_speed:.2f}', 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return overlay
    except:
        return image

def frame_to_base64(frame):
    """Convierte frame a base64 para web"""
    try:
        _, buffer = cv2.imencode('.jpg', frame)
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{jpg_as_text}"
    except:
        return ""

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_image', methods=['POST'])
def upload_image():
    global current_frame, current_steering, current_debug
    
    try:
        file = request.files['image']
        
        # Leer imagen
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({"error": "No se pudo leer la imagen"})
        
        # Procesar con YOLO
        results = model(img)[0]
        
        if agv_mode:
            # Procesar con AGV
            steering_angle, centerline, debug_info = agv_controller.compute_steering(img, results)
            current_steering = steering_angle
            current_debug = debug_info
            
            # Crear visualización
            annotated = results.plot()
            output = visualize_agv_control(annotated, centerline, steering_angle)
        else:
            output = results.plot()
            current_debug = {"mode": "detection_only"}
        
        current_frame = output
        
        # Convertir a base64
        img_b64 = frame_to_base64(output)
        
        return jsonify({
            "success": True,
            "image": img_b64,
            "steering": current_steering,
            "debug": current_debug
        })
        
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route('/process_webcam')
def process_webcam():
    global current_frame, current_steering, current_debug
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return jsonify({"error": "No se pudo abrir la webcam"})
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return jsonify({"error": "No se pudo capturar frame"})
        
        # Procesar con YOLO
        results = model(frame)[0]
        
        if agv_mode:
            steering_angle, centerline, debug_info = agv_controller.compute_steering(frame, results)
            current_steering = steering_angle
            current_debug = debug_info
            
            annotated = results.plot()
            output = visualize_agv_control(annotated, centerline, steering_angle)
        else:
            output = results.plot()
            current_debug = {"mode": "detection_only"}
        
        current_frame = output
        img_b64 = frame_to_base64(output)
        
        return jsonify({
            "success": True,
            "image": img_b64,
            "steering": current_steering,
            "debug": current_debug
        })
        
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route('/toggle_agv_mode')
def toggle_agv_mode():
    global agv_mode
    agv_mode = not agv_mode
    agv_controller.reset()
    return jsonify({
        "agv_mode": agv_mode,
        "message": "Modo AGV activado" if agv_mode else "Modo detección normal"
    })

@app.route('/update_params', methods=['POST'])
def update_params():
    try:
        data = request.get_json()
        agv_controller.update_params(
            kp=float(data.get('kp', 0.6)),
            ki=float(data.get('ki', 0.01)),
            kd=float(data.get('kd', 0.08)),
            max_angle=float(data.get('max_angle', 25)),
            alpha=float(data.get('alpha', 0.3)),
            vel_limit=float(data.get('vel_limit', 5.0))
        )
        return jsonify({"success": True, "message": "Parámetros actualizados"})
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route('/get_status')
def get_status():
    return jsonify({
        "agv_mode": agv_mode,
        "steering": current_steering,
        "debug": current_debug,
        "timestamp": datetime.now().isoformat()
    })

# HTML Template
html_template = '''
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🚗 AGV Navigation Control</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            font-weight: 700;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .controls {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            padding: 30px;
            background: #f8f9fa;
        }
        
        .control-group {
            flex: 1;
            min-width: 300px;
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }
        
        .control-group h3 {
            margin-bottom: 20px;
            color: #333;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 25px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            transition: transform 0.2s, box-shadow 0.2s;
            margin: 10px 5px;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        
        .btn.active {
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        }
        
        .btn:disabled {
            background: #6c757d;
            cursor: not-allowed;
            transform: none;
        }
        
        .image-container {
            text-align: center;
            padding: 30px;
        }
        
        #result-image {
            max-width: 100%;
            max-height: 500px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin: 20px 0;
        }
        
        .status-panel {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            padding: 0 30px 30px;
        }
        
        .status-card {
            background: white;
            border-radius: 15px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }
        
        .status-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
            margin: 10px 0;
        }
        
        .params-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 15px;
        }
        
        .param-input {
            display: flex;
            flex-direction: column;
        }
        
        .param-input label {
            font-weight: 600;
            margin-bottom: 5px;
            color: #555;
        }
        
        .param-input input {
            padding: 10px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.2s;
        }
        
        .param-input input:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .debug-info {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 15px;
            margin-top: 20px;
            font-family: 'Monaco', 'Consolas', monospace;
            font-size: 14px;
            max-height: 200px;
            overflow-y: auto;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .file-input-wrapper {
            position: relative;
            overflow: hidden;
            display: inline-block;
        }
        
        .file-input-wrapper input[type=file] {
            position: absolute;
            left: -9999px;
        }
        
        .file-input-label {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 25px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            transition: transform 0.2s, box-shadow 0.2s;
            display: inline-block;
        }
        
        .file-input-label:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        
        @media (max-width: 768px) {
            .controls {
                flex-direction: column;
            }
            
            .params-grid {
                grid-template-columns: 1fr;
            }
            
            .status-panel {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚗 AGV Navigation Control</h1>
            <p>Sistema de navegación autónoma para vehículos terrestres</p>
        </div>
        
        <div class="controls">
            <div class="control-group">
                <h3>📷 Captura y Procesamiento</h3>
                
                <div class="file-input-wrapper">
                    <input type="file" id="image-input" accept="image/*">
                    <label for="image-input" class="file-input-label">📷 Cargar Imagen</label>
                </div>
                
                <button class="btn" onclick="captureWebcam()">📹 Capturar Webcam</button>
                <button class="btn" id="agv-toggle" onclick="toggleAGVMode()">🤖 Modo AGV: OFF</button>
            </div>
            
            <div class="control-group">
                <h3>⚙️ Parámetros PID</h3>
                <div class="params-grid">
                    <div class="param-input">
                        <label>Kp (Proporcional)</label>
                        <input type="number" id="kp" value="0.6" step="0.1" min="0" max="2">
                    </div>
                    <div class="param-input">
                        <label>Ki (Integral)</label>
                        <input type="number" id="ki" value="0.01" step="0.001" min="0" max="0.1">
                    </div>
                    <div class="param-input">
                        <label>Kd (Derivativo)</label>
                        <input type="number" id="kd" value="0.08" step="0.01" min="0" max="0.5">
                    </div>
                    <div class="param-input">
                        <label>Max Angle (°)</label>
                        <input type="number" id="max_angle" value="25" step="1" min="5" max="45">
                    </div>
                    <div class="param-input">
                        <label>Alpha (Suavizado)</label>
                        <input type="number" id="alpha" value="0.3" step="0.1" min="0.1" max="0.9">
                    </div>
                    <div class="param-input">
                        <label>Vel Limit (°/frame)</label>
                        <input type="number" id="vel_limit" value="5" step="1" min="1" max="20">
                    </div>
                </div>
                <button class="btn" onclick="updateParams()" style="width: 100%; margin-top: 20px;">
                    ✅ Actualizar Parámetros
                </button>
            </div>
        </div>
        
        <div class="image-container">
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Procesando...</p>
            </div>
            <img id="result-image" style="display: none;" alt="Resultado">
        </div>
        
        <div class="status-panel">
            <div class="status-card">
                <h4>🎯 Steering Angle</h4>
                <div class="status-value" id="steering-value">0.0°</div>
            </div>
            <div class="status-card">
                <h4>🎮 Modo</h4>
                <div class="status-value" id="mode-value">Detección</div>
            </div>
            <div class="status-card">
                <h4>📊 Confianza</h4>
                <div class="status-value" id="confidence-value">0%</div>
            </div>
            <div class="status-card">
                <h4>⚡ Estado</h4>
                <div class="status-value" id="status-value">Listo</div>
            </div>
        </div>
        
        <div class="controls">
            <div class="control-group" style="width: 100%;">
                <h3>🔍 Debug Info</h3>
                <div class="debug-info" id="debug-info">
                    Información de debugging aparecerá aquí...
                </div>
            </div>
        </div>
    </div>

    <script>
        let agvMode = false;
        
        // Cargar imagen
        document.getElementById('image-input').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                uploadImage(file);
            }
        });
        
        function uploadImage(file) {
            showLoading(true);
            
            const formData = new FormData();
            formData.append('image', file);
            
            fetch('/upload_image', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                showLoading(false);
                if (data.success) {
                    document.getElementById('result-image').src = data.image;
                    document.getElementById('result-image').style.display = 'block';
                    updateStatus(data);
                } else {
                    alert('Error: ' + data.error);
                }
            })
            .catch(error => {
                showLoading(false);
                alert('Error: ' + error);
            });
        }
        
        function captureWebcam() {
            showLoading(true);
            
            fetch('/process_webcam')
            .then(response => response.json())
            .then(data => {
                showLoading(false);
                if (data.success) {
                    document.getElementById('result-image').src = data.image;
                    document.getElementById('result-image').style.display = 'block';
                    updateStatus(data);
                } else {
                    alert('Error: ' + data.error);
                }
            })
            .catch(error => {
                showLoading(false);
                alert('Error: ' + error);
            });
        }
        
        function toggleAGVMode() {
            fetch('/toggle_agv_mode')
            .then(response => response.json())
            .then(data => {
                agvMode = data.agv_mode;
                const btn = document.getElementById('agv-toggle');
                btn.textContent = agvMode ? '🤖 Modo AGV: ON' : '🤖 Modo AGV: OFF';
                btn.classList.toggle('active', agvMode);
                document.getElementById('mode-value').textContent = agvMode ? 'AGV Control' : 'Detección';
                document.getElementById('status-value').textContent = data.message;
            });
        }
        
        function updateParams() {
            const params = {
                kp: document.getElementById('kp').value,
                ki: document.getElementById('ki').value,
                kd: document.getElementById('kd').value,
                max_angle: document.getElementById('max_angle').value,
                alpha: document.getElementById('alpha').value,
                vel_limit: document.getElementById('vel_limit').value
            };
            
            fetch('/update_params', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(params)
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('status-value').textContent = 'Parámetros OK';
                    setTimeout(() => {
                        document.getElementById('status-value').textContent = 'Listo';
                    }, 2000);
                } else {
                    alert('Error: ' + data.error);
                }
            });
        }
        
        function updateStatus(data) {
            if (data.steering !== undefined) {
                document.getElementById('steering-value').textContent = data.steering.toFixed(1) + '°';
            }
            
            if (data.debug) {
                if (data.debug.confidence) {
                    document.getElementById('confidence-value').textContent = 
                        Math.round(data.debug.confidence * 100) + '%';
                }
                
                document.getElementById('debug-info').textContent = 
                    JSON.stringify(data.debug, null, 2);
            }
        }
        
        function showLoading(show) {
            document.getElementById('loading').style.display = show ? 'block' : 'none';
        }
        
        // Actualizar estado cada segundo
        setInterval(() => {
            fetch('/get_status')
            .then(response => response.json())
            .then(data => {
                if (data.agv_mode !== agvMode) {
                    agvMode = data.agv_mode;
                    const btn = document.getElementById('agv-toggle');
                    btn.textContent = agvMode ? '🤖 Modo AGV: ON' : '🤖 Modo AGV: OFF';
                    btn.classList.toggle('active', agvMode);
                    document.getElementById('mode-value').textContent = 
                        agvMode ? 'AGV Control' : 'Detección';
                }
            })
            .catch(() => {}); // Ignore errors for status updates
        }, 1000);
    </script>
</body>
</html>
'''

# Crear directorio de templates
if not os.path.exists('templates'):
    os.makedirs('templates')

# Guardar template
with open('templates/index.html', 'w', encoding='utf-8') as f:
    f.write(html_template)

def open_browser():
    """Abrir navegador después de un delay"""
    time.sleep(1)
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    print("🚀 Iniciando interfaz web AGV...")
    print("📱 Abriendo en el navegador...")
    
    # Abrir navegador en un hilo separado
    threading.Thread(target=open_browser, daemon=True).start()
    
    try:
        app.run(debug=False, host='localhost', port=5000, use_reloader=False)
    except KeyboardInterrupt:
        print("\n👋 Cerrando aplicación...")