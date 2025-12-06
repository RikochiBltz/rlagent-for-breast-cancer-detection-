"""Test V3 - Lower threshold, better recall"""
import sys
import os

# Get project root directory (where this script is located)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

import numpy as np
import cv2
import torch
from stable_baselines3 import PPO

from data_loader import INbreastDataset
from mammogram_env_v4 import MammogramExplorerEnvV4
from lesion_detector_v2 import ImprovedLesionDetector

# ============== CONFIGURATION ==============
# Update these paths if needed:
DATA_DIR = r"D:\RL inbreast\INbreast Release 1.0"  # Path to INbreast dataset
CNN_MODEL = os.path.join(PROJECT_ROOT, 'outputs', 'lesion_cnn_v2', 'best_lesion_cnn_v2.pth')
RL_MODEL = os.path.join(PROJECT_ROOT, 'outputs', 'models', 'curiosity_v4_20251205_183931', 'best_model.zip')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'pipeline_v3_results')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ===========================================

print("="*70)
print("RL + CNN PIPELINE V3 (Optimized Threshold)")
print("="*70)
print(f"Device: {DEVICE}")
print(f"Dataset: {DATA_DIR}")

dataset = INbreastDataset(DATA_DIR, target_size=(512, 512), crop_to_breast=True)
print(f"Loaded {len(dataset)} samples")

detector = ImprovedLesionDetector(CNN_MODEL, device=DEVICE)

env = MammogramExplorerEnvV4(dataset, window_size=64, step_size=48, max_steps=300, target_coverage=0.85, verbose=False)
rl_model = PPO.load(RL_MODEL, env=env, device=DEVICE)

output_dir = OUTPUT_DIR
os.makedirs(output_dir, exist_ok=True)

# Separate evaluation for Mass vs Calcification
n_samples = 30
results_by_type = {'Mass': [], 'Calcification': [], 'All': []}

THRESHOLD = 0.6  # Minimum confidence threshold

print(f"\nProcessing {n_samples} samples (threshold={THRESHOLD})...")

for i in range(min(n_samples, len(dataset))):
    sample = dataset[i]
    
    # Count lesion types
    n_mass = sum(1 for l in sample.lesions if 'Mass' in l.name)
    n_calc = sum(1 for l in sample.lesions if 'Calc' in l.name)
    
    # Reset environment
    obs, _ = env.reset()
    env.current_sample = sample
    env.breast_pixels = sample.breast_mask.sum()
    
    mask = sample.breast_mask
    ys, xs = np.where(mask > 0)
    if len(xs) > 0:
        cx, cy = int(np.mean(xs)), int(np.mean(ys))
        env.agent_state.x = max(32, min(479, cx))
        env.agent_state.y = max(32, min(479, cy))
    
    env.agent_state.trajectory = [(env.agent_state.x, env.agent_state.y)]
    env.agent_state.coverage_map = np.zeros((512, 512), dtype=np.uint8)
    obs = env._get_observation()
    
    # Run RL + CNN
    detections = []
    all_predictions = []  # Store all predictions for heatmap
    visited_positions = set()
    done = False
    
    while not done:
        x, y = env.agent_state.x, env.agent_state.y
        
        # Avoid duplicate analysis
        grid_pos = (x // 32, y // 32)
        if grid_pos not in visited_positions:
            visited_positions.add(grid_pos)
            
            half = 32
            x1, y1 = max(0, x-half), max(0, y-half)
            x2, y2 = min(512, x+half), min(512, y+half)
            patch = sample.image[y1:y2, x1:x2]
            
            if patch.shape != (64, 64):
                padded = np.zeros((64, 64), dtype=np.float32)
                padded[:patch.shape[0], :patch.shape[1]] = patch
                patch = padded
            
            patch_mask = sample.breast_mask[y1:y2, x1:x2]
            has_lesion, conf = detector.predict_patch(patch, patch_mask, use_tta=False)
            
            # Store all predictions for heatmap visualization
            all_predictions.append({'position': (x, y), 'confidence': conf})
            
            # Only accept detections with confidence >= THRESHOLD (0.6)
            if has_lesion and conf >= THRESHOLD:
                detections.append({'position': (x, y), 'confidence': conf})
        
        action, _ = rl_model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    
    # Merge nearby detections  
    merged = []
    used = set()
    for j, det in enumerate(detections):
        if j in used:
            continue
        cluster = [det]
        for k, other in enumerate(detections):
            if k <= j or k in used:
                continue
            dist = np.sqrt((det['position'][0] - other['position'][0])**2 + 
                          (det['position'][1] - other['position'][1])**2)
            if dist < 50:
                cluster.append(other)
                used.add(k)
        
        cx = np.mean([d['position'][0] for d in cluster])
        cy = np.mean([d['position'][1] for d in cluster])
        max_conf = max(d['confidence'] for d in cluster)
        merged.append({'position': (int(cx), int(cy)), 'confidence': max_conf})
    
    # Compute metrics
    tp, fp = 0, 0
    matched_gt = set()
    
    for det in merged:
        dx, dy = det['position']
        matched = False
        
        for k, lesion in enumerate(sample.lesions):
            if k in matched_gt:
                continue
            lx, ly = lesion.center
            dist = np.sqrt((dx - lx)**2 + (dy - ly)**2)
            
            in_bbox = (lesion.bbox[0] <= dx <= lesion.bbox[2] and
                       lesion.bbox[1] <= dy <= lesion.bbox[3])
            
            if dist < 50 or in_bbox:
                tp += 1
                matched_gt.add(k)
                matched = True
                break
        
        if not matched:
            fp += 1
    
    fn = len(sample.lesions) - len(matched_gt)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    results_by_type['All'].append({'p': precision, 'r': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn})
    
    coverage = env._get_coverage()
    
    print(f"[{i+1:2d}] {sample.file_id} | Cov: {coverage*100:.0f}% | "
          f"Det: {len(merged):2d}/{len(sample.lesions):3d} | "
          f"Mass:{n_mass:2d} Calc:{n_calc:3d} | "
          f"P:{precision:.2f} R:{recall:.2f} F1:{f1:.2f}")
    
    # Save visualization with confidence heatmap
    img = (sample.image * 255).astype(np.uint8)
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Create confidence heatmap ONLY from predictions > 60%
    # Feathered/fading edges using smooth Gaussian
    heatmap = np.zeros((512, 512), dtype=np.float32)
    for pred in all_predictions:
        conf = pred['confidence']
        if conf > THRESHOLD:
            px, py = pred['position']
            # Larger sigma for smoother feathered edges
            sigma = 30 + (conf - 0.6) * 40
            radius = int(sigma * 3)  # 3-sigma radius for smooth falloff
            intensity = (conf - 0.5) * 2  # Scale intensity by confidence
            
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < 512 and 0 <= nx < 512:
                        dist_sq = dx**2 + dy**2
                        # Smooth Gaussian falloff - feathered edges
                        heat_val = intensity * np.exp(-dist_sq / (2 * sigma**2))
                        heatmap[ny, nx] = max(heatmap[ny, nx], heat_val)
    
    # Apply Gaussian blur for extra smooth feathering
    if heatmap.max() > 0:
        heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
        
        # Normalize and apply colormap (HOT: black -> red -> yellow -> white)
        heatmap_norm = heatmap / heatmap.max()
        heatmap_u8 = (heatmap_norm * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_HOT)
        
        # Smooth alpha blending - feathered transparency
        alpha = heatmap_norm ** 0.7  # Power curve for smoother falloff
        alpha = np.clip(alpha * 0.9, 0, 0.9)
        alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
        
        # Blend everywhere there's any heat (smooth transition)
        blended = (img_color * (1 - alpha_3ch) + heatmap_color * alpha_3ch).astype(np.uint8)
        heat_mask = heatmap > 0.01  # Very low threshold for smooth edges
        img_color = np.where(np.stack([heat_mask]*3, axis=-1), blended, img_color)
    
    # Draw RL agent trajectory (fading line)
    trajectory = env.agent_state.trajectory
    if len(trajectory) > 1:
        n_points = len(trajectory)
        for idx in range(1, n_points):
            progress = idx / n_points
            color = (int(200 * (1-progress)), int(150 + 50*progress), int(100 + 155*(1-progress)))
            thickness = max(1, int(2 * (1 - progress * 0.5)))
            cv2.line(img_color, trajectory[idx-1], trajectory[idx], color, thickness)
        
        # Start (green) and end (cyan) markers
        cv2.circle(img_color, trajectory[0], 6, (0, 255, 0), -1)
        cv2.circle(img_color, trajectory[-1], 5, (255, 255, 0), -1)
    
    # Draw ground truth as hollow circles (outline only), very transparent
    overlay = img_color.copy()
    for lesion in sample.lesions:
        cx, cy = int(lesion.center[0]), int(lesion.center[1])
        # Hollow circle - outline only, thicker line
        cv2.circle(overlay, (cx, cy), 28, (0, 255, 0), 3)
    # Blend with 30% opacity (very transparent)
    img_color = cv2.addWeighted(overlay, 0.3, img_color, 0.7, 0)
    
    # Info panel
    cv2.rectangle(img_color, (5, 5), (220, 85), (0, 0, 0), -1)
    cv2.rectangle(img_color, (5, 5), (220, 85), (100, 100, 100), 1)
    cv2.putText(img_color, f"Predictions: {len(merged)} (>{THRESHOLD:.0%})", (10, 28), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
    cv2.putText(img_color, f"Ground Truth: {len(sample.lesions)}", (10, 52), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(img_color, f"Coverage: {coverage*100:.0f}%", (10, 76), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    cv2.imwrite(os.path.join(output_dir, f"det_{sample.file_id}.png"), img_color)

# Summary
print("\n" + "="*70)
print("FINAL SUMMARY V3")
print("="*70)

metrics = results_by_type['All']
avg_p = np.mean([m['p'] for m in metrics])
avg_r = np.mean([m['r'] for m in metrics])
avg_f1 = np.mean([m['f1'] for m in metrics])
total_tp = sum(m['tp'] for m in metrics)
total_fp = sum(m['fp'] for m in metrics)
total_fn = sum(m['fn'] for m in metrics)

global_p = total_tp / (total_tp + total_fp + 1e-8)
global_r = total_tp / (total_tp + total_fn + 1e-8)
global_f1 = 2 * global_p * global_r / (global_p + global_r + 1e-8)

print(f"Threshold: {THRESHOLD}")
print(f"\nPer-Image Average:")
print(f"  Precision: {avg_p:.3f}")
print(f"  Recall: {avg_r:.3f}")
print(f"  F1: {avg_f1:.3f}")
print(f"\nGlobal Metrics:")
print(f"  TP: {total_tp} | FP: {total_fp} | FN: {total_fn}")
print(f"  Precision: {global_p:.3f}")
print(f"  Recall: {global_r:.3f}")
print(f"  F1: {global_f1:.3f}")
print("="*70)

env.close()

