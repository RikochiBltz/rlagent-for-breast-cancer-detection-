"""
Mammogram Lesion Detection - RL Only Pipeline
==============================================
Uses ONLY the RL agent for exploration - no grid fallback.
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Detection:
    x: int
    y: int
    confidence: float


@dataclass
class Result:
    detections: List[Detection]
    heatmap: np.ndarray
    n_patches: int
    trajectory: List[Tuple[int, int]]
    
    @property
    def count(self):
        return len(self.detections)
    
    def high_confidence(self, threshold=0.75):
        return [d for d in self.detections if d.confidence >= threshold]


class RLPolicy(nn.Module):
    """RL exploration policy"""
    def __init__(self):
        super().__init__()
        self.cnn_0 = nn.Conv2d(3, 32, 8, stride=4)
        self.cnn_2 = nn.Conv2d(32, 64, 4, stride=2)
        self.cnn_4 = nn.Conv2d(64, 64, 3, stride=1)
        self.linear_0 = nn.Linear(1024, 256)
        self.linear_2 = nn.Linear(256, 128)
        self.policy_0 = nn.Linear(128, 128)
        self.policy_2 = nn.Linear(128, 64)
        self.action = nn.Linear(64, 8)
    
    def forward(self, x):
        x = torch.relu(self.cnn_0(x))
        x = torch.relu(self.cnn_2(x))
        x = torch.relu(self.cnn_4(x))
        x = x.flatten(1)
        x = torch.relu(self.linear_0(x))
        x = torch.relu(self.linear_2(x))
        x = torch.relu(self.policy_0(x))
        x = torch.relu(self.policy_2(x))
        return x
    
    def get_action(self, obs):
        return torch.argmax(self.action(self.forward(obs)), dim=1)
    
    def load_weights(self, path):
        state = torch.load(path, map_location='cpu')
        mapping = {
            'features_extractor.cnn.0': 'cnn_0', 'features_extractor.cnn.2': 'cnn_2',
            'features_extractor.cnn.4': 'cnn_4', 'features_extractor.linear.0': 'linear_0',
            'features_extractor.linear.2': 'linear_2', 'mlp_extractor.policy_net.0': 'policy_0',
            'mlp_extractor.policy_net.2': 'policy_2', 'action_net': 'action'
        }
        new_state = {}
        for old, new in mapping.items():
            for suffix in ['.weight', '.bias']:
                if old + suffix in state:
                    new_state[new + suffix] = state[old + suffix]
        self.load_state_dict(new_state)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx = self.fc(self.max_pool(x).view(b, c))
        return self.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()
    
    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class LesionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.cbam1 = CBAM(32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.cbam2 = CBAM(64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.cbam3 = CBAM(128)
        self.pool3 = nn.MaxPool2d(2)
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU()
        )
        self.cbam4 = CBAM(256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 2)
        )
    
    def forward(self, x):
        x = self.cbam1(self.conv1(x))
        x = self.pool1(x)
        x = self.cbam2(self.conv2(x))
        x = self.pool2(x)
        x = self.cbam3(self.conv3(x))
        x = self.pool3(x)
        x = self.cbam4(self.conv4(x))
        x = self.global_pool(x)
        return self.classifier(x)
    
    def predict_proba(self, x):
        return torch.softmax(self.forward(x), dim=1)[:, 1]


class MammogramDetector:
    """RL-Only Mammogram Lesion Detector"""
    
    def __init__(self, model_dir=None, device='auto'):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), 'models')
        
        self.device = 'cuda' if device == 'auto' and torch.cuda.is_available() else 'cpu'
        self.patch_size = 64
        self.step_size = 32
        
        # Load CNN
        self.cnn = LesionCNN().to(self.device)
        self.cnn.load_state_dict(torch.load(os.path.join(model_dir, 'cnn_model.pth'), map_location=self.device))
        self.cnn.eval()
        print(f"CNN loaded on {self.device}")
        
        # Load RL - REQUIRED
        rl_path = os.path.join(model_dir, 'rl_policy.pth')
        if not os.path.exists(rl_path):
            raise FileNotFoundError(f"RL policy not found: {rl_path}")
        
        self.rl = RLPolicy().to(self.device)
        self.rl.load_weights(rl_path)
        self.rl.eval()
        print("RL Policy loaded")
    
    def _preprocess(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (512, 512)).astype(np.float32)
        if image.max() > 1:
            image = image / 255.0
        
        img_u8 = (image * 255).astype(np.uint8)
        _, binary = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary = cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(binary)
        if contours:
            cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, -1)
        return image, (mask > 127).astype(np.uint8)
    
    def _extract_patch(self, img, x, y):
        h = self.patch_size // 2
        patch = img[max(0,y-h):min(512,y+h), max(0,x-h):min(512,x+h)]
        if patch.shape != (64, 64):
            p = np.zeros((64, 64), dtype=np.float32)
            p[:patch.shape[0], :patch.shape[1]] = patch
            patch = p
        return patch
    
    def _run_rl_exploration(self, image, mask):
        """Run RL agent to explore the mammogram"""
        trajectory = []
        coverage = np.zeros((512, 512), dtype=np.float32)
        
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return []
        
        # Multiple starting points for better coverage
        starts = []
        cx, cy = int(np.mean(xs)), int(np.mean(ys))
        starts.append((cx, cy))
        
        # Add upper and lower region starts
        upper = ys < cy
        if upper.sum() > 0:
            starts.append((int(np.mean(xs[upper])), int(np.mean(ys[upper]))))
        lower = ys >= cy
        if lower.sum() > 0:
            starts.append((int(np.mean(xs[lower])), int(np.mean(ys[lower]))))
        
        # Add left and right starts
        left = xs < cx
        if left.sum() > 0:
            starts.append((int(np.mean(xs[left])), int(np.mean(ys[left]))))
        right = xs >= cx
        if right.sum() > 0:
            starts.append((int(np.mean(xs[right])), int(np.mean(ys[right]))))
        
        actions = {0:(0,-1), 1:(0,1), 2:(-1,0), 3:(1,0), 4:(-1,-1), 5:(-1,1), 6:(1,-1), 7:(1,1)}
        
        for sx, sy in starts:
            x, y = max(32, min(479, sx)), max(32, min(479, sy))
            
            for _ in range(300):  # More steps per start
                trajectory.append((x, y))
                coverage[max(0,y-32):min(512,y+32), max(0,x-32):min(512,x+32)] = 1
                
                # Create observation
                img_p = self._extract_patch(image, x, y)
                unexp = self._extract_patch((1-coverage)*mask, x, y)
                obs = np.stack([img_p, unexp, np.ones((64,64))*0.5])
                obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    action = self.rl.get_action(obs_t).item()
                
                dx, dy = actions[action]
                nx, ny = max(32, min(479, x+dx*32)), max(32, min(479, y+dy*32))
                
                if nx == x and ny == y:
                    break
                x, y = nx, ny
                
                # Check coverage
                if (coverage * mask).sum() / max(mask.sum(), 1) > 0.95:
                    break
        
        return trajectory
    
    def detect(self, image, threshold=0.6):
        """Detect lesions using RL exploration (minimum 60% confidence)"""
        if isinstance(image, str):
            image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        
        image, mask = self._preprocess(image)
        
        # RL exploration ONLY
        positions = self._run_rl_exploration(image, mask)
        
        # Detect lesions at explored positions
        heatmap = np.zeros((512, 512), dtype=np.float32)
        raw = []
        analyzed = set()
        
        with torch.no_grad():
            for x, y in positions:
                key = (x//32, y//32)
                if key in analyzed:
                    continue
                analyzed.add(key)
                
                patch = self._extract_patch(image, x, y)
                if patch.mean() < 0.1:
                    continue
                
                t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(self.device)
                prob = self.cnn.predict_proba(t).item()
                
                # Build heatmap ONLY for > 60% confidence with feathered edges
                if prob > threshold:
                    sigma = 30 + (prob - 0.6) * 40  # Larger sigma for smoother falloff
                    radius = int(sigma * 3)
                    intensity = (prob - 0.5) * 2
                    for dy in range(-radius, radius + 1):
                        for dx in range(-radius, radius + 1):
                            ny, nx = y+dy, x+dx
                            if 0 <= ny < 512 and 0 <= nx < 512:
                                dist_sq = dx*dx + dy*dy
                                heat_val = intensity * np.exp(-dist_sq / (2 * sigma**2))
                                heatmap[ny,nx] = max(heatmap[ny,nx], heat_val)
                
                # Only accept detections with >= 60% confidence
                if prob >= threshold:
                    raw.append({'x': x, 'y': y, 'c': prob})
        
        # Merge nearby detections
        detections = []
        if raw:
            raw = sorted(raw, key=lambda d: d['c'], reverse=True)
            used = set()
            for i, d in enumerate(raw):
                if i in used:
                    continue
                cluster = [d]
                for j, o in enumerate(raw):
                    if j > i and j not in used:
                        if np.sqrt((d['x']-o['x'])**2 + (d['y']-o['y'])**2) < 40:
                            cluster.append(o)
                            used.add(j)
                tc = sum(c['c'] for c in cluster)
                cx = sum(c['x']*c['c'] for c in cluster) / tc
                cy = sum(c['y']*c['c'] for c in cluster) / tc
                detections.append(Detection(int(cx), int(cy), max(c['c'] for c in cluster)))
        
        return Result(detections, heatmap, len(analyzed), positions)
    
    def visualize(self, result, output_path=None, image=None):
        """Create visualization with feathered heatmap and RL trajectory"""
        if image is not None:
            if isinstance(image, str):
                image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
            image, _ = self._preprocess(image)
        else:
            image = np.zeros((512, 512), dtype=np.float32)
        
        img = cv2.cvtColor((image*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        # Overlay confidence heatmap with feathered/fading edges
        if result.heatmap.max() > 0:
            # Apply Gaussian blur for smooth feathering
            heatmap_smooth = cv2.GaussianBlur(result.heatmap, (21, 21), 0)
            
            heatmap_norm = heatmap_smooth / heatmap_smooth.max()
            heatmap_u8 = (heatmap_norm * 255).astype(np.uint8)
            hm_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_HOT)
            
            # Smooth alpha with power curve for feathered edges
            alpha = heatmap_norm ** 0.7
            alpha = np.clip(alpha * 0.9, 0, 0.9)
            alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
            
            # Blend with very low threshold for smooth transition
            blended = (img * (1 - alpha_3ch) + hm_color * alpha_3ch).astype(np.uint8)
            heat_mask = heatmap_smooth > 0.01
            img = np.where(np.stack([heat_mask]*3, axis=-1), blended, img)
        
        # Draw RL agent trajectory (fading line)
        if result.trajectory and len(result.trajectory) > 1:
            n_points = len(result.trajectory)
            for i in range(1, n_points):
                progress = i / n_points
                color = (int(200 * (1-progress)), int(150 + 50*progress), int(100 + 155*(1-progress)))
                thickness = max(1, int(2 * (1 - progress * 0.5)))
                cv2.line(img, result.trajectory[i-1], result.trajectory[i], color, thickness)
            
            cv2.circle(img, result.trajectory[0], 6, (0, 255, 0), -1)
            cv2.circle(img, result.trajectory[-1], 5, (255, 255, 0), -1)
        
        # Info panel
        cv2.rectangle(img, (5, 5), (230, 55), (0, 0, 0), -1)
        cv2.rectangle(img, (5, 5), (230, 55), (100, 100, 100), 1)
        cv2.putText(img, f"Predictions: {result.count} (>60%)", (10, 28), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
        cv2.putText(img, f"Path: {len(result.trajectory)} steps", (10, 48), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        if output_path:
            cv2.imwrite(output_path, img)
        return img
    
    def generate_video(self, image, output_path, fps=15):
        """Generate exploration video"""
        if isinstance(image, str):
            image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        
        image, mask = self._preprocess(image)
        base = cv2.cvtColor((image*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (512, 512))
        
        coverage = np.zeros((512, 512), dtype=np.float32)
        trajectory = []
        
        ys, xs = np.where(mask > 0)
        x, y = max(32, min(479, int(np.mean(xs)))), max(32, min(479, int(np.mean(ys))))
        
        actions = {0:(0,-1), 1:(0,1), 2:(-1,0), 3:(1,0), 4:(-1,-1), 5:(-1,1), 6:(1,-1), 7:(1,1)}
        
        for step in range(400):
            trajectory.append((x, y))
            coverage[max(0,y-32):min(512,y+32), max(0,x-32):min(512,x+32)] = 1
            
            # Draw frame
            frame = base.copy()
            overlay = np.zeros_like(frame)
            overlay[coverage > 0] = [0, 100, 0]
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            for i in range(1, len(trajectory)):
                cv2.line(frame, trajectory[i-1], trajectory[i], (255,200,0), 2)
            
            cv2.circle(frame, (x, y), 8, (0,255,255), -1)
            cv2.rectangle(frame, (x-32, y-32), (x+32, y+32), (0,255,255), 2)
            
            pct = (coverage * mask).sum() / max(mask.sum(), 1) * 100
            cv2.putText(frame, f"Step: {step} | Coverage: {pct:.0f}%", (10,25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
            out.write(frame)
            
            # Get next action
            img_p = self._extract_patch(image, x, y)
            unexp = self._extract_patch((1-coverage)*mask, x, y)
            obs = np.stack([img_p, unexp, np.ones((64,64))*0.5])
            obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action = self.rl.get_action(obs_t).item()
            
            dx, dy = actions[action]
            nx, ny = max(32, min(479, x+dx*32)), max(32, min(479, y+dy*32))
            
            if (nx == x and ny == y) or pct > 95:
                break
            x, y = nx, ny
        
        # Final frame with detections
        result = self.detect(image)
        final = self.visualize(result, image=image)
        for _ in range(fps * 2):
            out.write(final)
        
        out.release()
        print(f"Video saved: {output_path}")
        return True


if __name__ == '__main__':
    print("MammogramDetector (RL Only) ready")

