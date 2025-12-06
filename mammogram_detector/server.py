"""
Mammogram Detector HTTP Server
==============================
Simple HTTP API for lesion detection.

Endpoints:
  POST /detect - Upload image, get detections
  POST /video  - Upload image, get exploration video
  GET  /health - Health check
"""

import os
import io
import json
import base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse
import numpy as np
import cv2

from pipeline import MammogramDetector

# Initialize detector
print("Initializing detector...")
detector = MammogramDetector()
print("Server ready!")


class DetectorHandler(BaseHTTPRequestHandler):
    
    def _send_response(self, status, content_type, data):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        if isinstance(data, str):
            self.wfile.write(data.encode())
        else:
            self.wfile.write(data)
    
    def _send_json(self, data, status=200):
        self._send_response(status, 'application/json', json.dumps(data))
    
    def do_GET(self):
        path = urlparse(self.path).path
        
        if path == '/health':
            self._send_json({'status': 'ok', 'model': 'RL+CNN'})
        
        elif path == '/':
            html = '''
            <html>
            <head><title>Mammogram Detector</title></head>
            <body>
            <h1>Mammogram Lesion Detector API</h1>
            <h2>Endpoints:</h2>
            <ul>
                <li><b>POST /detect</b> - Upload image (multipart/form-data), get JSON detections</li>
                <li><b>POST /video</b> - Upload image, get MP4 exploration video</li>
                <li><b>GET /health</b> - Health check</li>
            </ul>
            <h2>Test:</h2>
            <form action="/detect" method="post" enctype="multipart/form-data">
                <input type="file" name="image" accept="image/*,.dcm">
                <button type="submit">Detect</button>
            </form>
            </body>
            </html>
            '''
            self._send_response(200, 'text/html', html)
        
        else:
            self._send_json({'error': 'Not found'}, 404)
    
    def do_POST(self):
        path = urlparse(self.path).path
        
        # Read body
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        
        # Parse multipart form data (simple parser)
        content_type = self.headers.get('Content-Type', '')
        
        image_data = None
        
        if 'multipart/form-data' in content_type:
            # Extract boundary
            boundary = content_type.split('boundary=')[1].encode()
            parts = body.split(b'--' + boundary)
            
            for part in parts:
                if b'filename=' in part:
                    # Find the start of binary data (after double newline)
                    header_end = part.find(b'\r\n\r\n')
                    if header_end != -1:
                        image_data = part[header_end + 4:]
                        # Remove trailing boundary markers
                        if image_data.endswith(b'--\r\n'):
                            image_data = image_data[:-4]
                        elif image_data.endswith(b'\r\n'):
                            image_data = image_data[:-2]
                        break
        
        elif 'application/octet-stream' in content_type or 'image/' in content_type:
            image_data = body
        
        if image_data is None:
            self._send_json({'error': 'No image provided'}, 400)
            return
        
        try:
            # Decode image
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            
            if image is None:
                # Try as DICOM
                import pydicom
                from pydicom.pixel_data_handlers.util import apply_voi_lut
                
                dcm = pydicom.dcmread(io.BytesIO(image_data))
                image = apply_voi_lut(dcm.pixel_array, dcm)
                image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
            
            if path == '/detect':
                # Run detection
                result = detector.detect(image)
                
                # Create visualization
                viz = detector.visualize(result, image=image)
                _, viz_encoded = cv2.imencode('.png', viz)
                viz_b64 = base64.b64encode(viz_encoded).decode()
                
                response = {
                    'count': result.count,
                    'detections': [{'x': d.x, 'y': d.y, 'confidence': round(d.confidence, 3)} 
                                  for d in result.detections],
                    'high_confidence': len(result.high_confidence()),
                    'positions_explored': len(result.trajectory),
                    'visualization': viz_b64
                }
                self._send_json(response)
            
            elif path == '/video':
                # Generate video
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
                    video_path = f.name
                
                detector.generate_video(image, video_path)
                
                with open(video_path, 'rb') as f:
                    video_data = f.read()
                
                os.unlink(video_path)
                
                self._send_response(200, 'video/mp4', video_data)
            
            else:
                self._send_json({'error': 'Unknown endpoint'}, 404)
        
        except Exception as e:
            self._send_json({'error': str(e)}, 500)
    
    def log_message(self, format, *args):
        print(f"[{self.address_string()}] {args[0]}")


def run_server(port=8000):
    server = HTTPServer(('0.0.0.0', port), DetectorHandler)
    print(f"Server running on http://0.0.0.0:{port}")
    print("Endpoints:")
    print("  GET  /        - Web interface")
    print("  GET  /health  - Health check")
    print("  POST /detect  - Detect lesions")
    print("  POST /video   - Get exploration video")
    server.serve_forever()


if __name__ == '__main__':
    run_server()

