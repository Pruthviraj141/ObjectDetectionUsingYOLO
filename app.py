# =================================================================
# FINAL HTTPS Real-Time YOLOv10 Detection on ANY Device Camera
#
# v5.0 Features:
# - Runs a secure HTTPS server to enable camera access on all devices.
# - Automatically generates a self-signed SSL certificate.
# - Uses the high-accuracy yolov10m.pt model.
# - Optimized with frame resizing for high speed.
# =================================================================

import cv2
import torch
from ultralytics import YOLO
import numpy as np
from flask import Flask, render_template_string, request, jsonify
import socket
import base64
import os
from OpenSSL import crypto

# --- Configuration ---
MODEL_NAME = 'yolov10m.pt' 
CONFIDENCE = 0.40
PROCESSING_WIDTH = 640 

# --- Initialize Flask App ---
app = Flask(__name__)

# --- SSL Certificate Generation ---
def generate_self_signed_cert():
    """
    Generates a self-signed SSL certificate and key if they don't exist.
    """
    cert_path = "cert.pem"
    key_path = "key.pem"
    if not os.path.exists(cert_path) or not os.path.exists(key_path):
        print("🔐 Generating self-signed SSL certificate...")
        # Create a key pair
        k = crypto.PKey()
        k.generate_key(crypto.TYPE_RSA, 4096)

        # Create a self-signed certificate
        cert = crypto.X509()
        cert.get_subject().C = "IN"
        cert.get_subject().ST = "Maharashtra"
        cert.get_subject().L = "Pune"
        cert.get_subject().O = "YOLOv10 Project"
        cert.get_subject().OU = "Development"
        cert.get_subject().CN = "localhost"
        cert.set_serial_number(1000)
        cert.gmtime_adj_notBefore(0)
        cert.gmtime_adj_notAfter(10*365*24*60*60) # Valid for 10 years
        cert.set_issuer(cert.get_subject())
        cert.set_pubkey(k)
        cert.sign(k, 'sha512')

        with open(cert_path, "wt") as f:
            f.write(crypto.dump_certificate(crypto.FILETYPE_PEM, cert).decode("utf-8"))
        with open(key_path, "wt") as f:
            f.write(crypto.dump_privatekey(crypto.FILETYPE_PEM, k).decode("utf-8"))
        print(f"✅ Certificate '{cert_path}' and key '{key_path}' created.")
    
    return cert_path, key_path

# --- Load Model ---
print(f"🧠 Loading HIGH-ACCURACY YOLOv10 model ({MODEL_NAME})...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
try:
    model = YOLO(MODEL_NAME)
    model.to(device)
    print(f"✅ Model '{MODEL_NAME}' loaded successfully on device: {device.upper()}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# --- Helper Functions & Variables ---
class_names = model.names if model else {}
np.random.seed(42)
colors = {name: tuple(np.random.randint(100, 256, 3).tolist()) for name in class_names.values()}

def draw_detections(frame, boxes):
    """Draws detection boxes and labels on the original frame."""
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        conf, cls_id = float(box[4]), int(box[5])
        label = class_names.get(cls_id, 'Unknown')
        color = colors.get(label, (0, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        y = y1 - 10 if y1 - 10 > h else y1 + h + 10
        cv2.rectangle(frame, (x1, y - h - 5), (x1 + w, y), color, -1)
        cv2.putText(frame, text, (x1, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return frame

# --- Flask Routes ---
@app.route('/')
def index():
    return render_template_string('''
    <html><head><title>High-Accuracy Live YOLOv10 Detection</title><style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background-color:#1c1c1e;color:#f2f2f7;display:flex;flex-direction:column;justify-content:center;align-items:center;height:100vh;margin:0;overflow:hidden;text-align:center;}h1{color:#0a84ff;}p{color:#8e8e93;max-width:600px;}#container{position:relative;border-radius:12px;overflow:hidden;border:2px solid #3a3a3c;display:none;}#processedImage{display:block;max-width:90vw;max-height:70vh;}#status{margin-top:15px;font-size:1.2em;min-height:1.5em;}#startButton{background-color:#0a84ff;color:white;font-size:1.5em;padding:15px 30px;border:none;border-radius:12px;cursor:pointer;transition:background-color .2s;}#startButton:hover{background-color:#339aff;}.error-text{color:#ff453a;}</style></head>
    <body><h1>High-Accuracy Live YOLOv10 Detection</h1><p>This uses your device's camera. Your browser will ask for permission after you accept the security warning.</p><div id="container"><video id="video" autoplay playsinline style="display:none;"></video><img id="processedImage"/></div><p id="status" class="status-text">Click the button to start your camera.</p><button id="startButton">Start Camera</button>
    <script>
        const video=document.getElementById('video'),processedImage=document.getElementById('processedImage'),statusText=document.getElementById('status'),startButton=document.getElementById('startButton'),container=document.getElementById('container');let isProcessing=!1;startButton.onclick=async()=>{try{statusText.innerText="Requesting camera access...";if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){statusText.innerHTML=`<span class="error-text">Error: Camera access is not supported. Please use a modern browser and a secure connection.</span>`;return}const t=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}});video.srcObject=t,startButton.style.display="none",container.style.display="block",statusText.innerText="Camera active. Starting detection...",video.onloadedmetadata=()=>{isProcessing=!0,requestAnimationFrame(processFrame)}}catch(t){console.error("Camera Error:",t),"NotAllowedError"===t.name?statusText.innerHTML=`<span class="error-text">Error: Camera permission denied. Please allow camera access and refresh.</span>`:statusText.innerHTML=`<span class="error-text">Error: Could not access camera. Is it in use by another app?</span>`}};async function processFrame(){if(!isProcessing)return;const t=document.createElement('canvas');t.width=video.videoWidth,t.height=video.videoHeight,t.getContext('2d').drawImage(video,0,0);const e=t.toDataURL('image/jpeg',.8);try{const t=await fetch('/process_frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:e})});if(!t.ok)throw new Error('Server processing failed');const a=await t.json();processedImage.src=a.image}catch(t){console.error('Error processing frame:',t),statusText.innerHTML=`<span class="error-text">Connection to server lost. Retrying...</span>`}requestAnimationFrame(processFrame)}
    </script></body></html>''')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    if not model: return jsonify({'error': 'Model not loaded'}), 500
    data = request.json
    original_frame = cv2.imdecode(np.frombuffer(base64.b64decode(data['image'].split(',')[1]), np.uint8), cv2.IMREAD_COLOR)
    original_height, original_width, _ = original_frame.shape
    scale = PROCESSING_WIDTH / original_width
    resized_frame = cv2.resize(original_frame, (int(original_width*scale), int(original_height*scale)))
    results = model(resized_frame, conf=CONFIDENCE, verbose=False, device=device)[0]
    scaled_boxes = [torch.cat((box.xyxy[0]/scale, box.conf, box.cls)) for box in results.boxes] if results.boxes is not None else []
    processed_frame = draw_detections(original_frame, scaled_boxes)
    _, buffer = cv2.imencode('.jpg', processed_frame)
    return jsonify({'image': 'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('utf-8')})

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('10.255.255.255', 1)); IP = s.getsockname()[0]; s.close(); return IP

if __name__ == '__main__':
    if model:
        cert_file, key_file = generate_self_signed_cert()
        ssl_context = (cert_file, key_file)
        local_ip = get_local_ip()
        print("\n🚀 Secure HTTPS server is running! Access it from your browser:")
        print(f"   - On this PC: https://127.0.0.1:5000")
        print(f"   - On your Network (Phone/Other PC): https://{local_ip}:5000")
        print("\n⚠️ Your browser will show a security warning. This is NORMAL.")
        print("   Click 'Advanced', then 'Proceed to...' to continue.")
        app.run(host='0.0.0.0', port=5000, debug=False, ssl_context=ssl_context)