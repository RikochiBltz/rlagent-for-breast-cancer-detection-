"""
Simple Test Script for Mammogram Lesion Detection
==================================================
This script tests the RL + CNN pipeline on sample images.

Usage:
    python run_test.py                    # Test with sample image
    python run_test.py --dataset          # Test with INbreast dataset
    python run_test.py --image path.png   # Test with custom image
"""

import os
import sys
import argparse

# Get project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'mammogram_detector'))

# ============== CONFIGURATION ==============
# Update this path to your INbreast dataset location:
DATA_DIR = r"D:\RL inbreast\INbreast Release 1.0"

# Model paths (relative to project root)
CNN_MODEL = os.path.join(PROJECT_ROOT, 'outputs', 'lesion_cnn_v2', 'best_lesion_cnn_v2.pth')
RL_MODEL = os.path.join(PROJECT_ROOT, 'outputs', 'models', 'curiosity_v4_20251205_183931', 'best_model.zip')

# Alternative: Use mammogram_detector models (already exported)
DETECTOR_MODELS = os.path.join(PROJECT_ROOT, 'mammogram_detector', 'models')
# ===========================================


def test_with_detector_pipeline(image_path, output_path=None):
    """Test using the standalone MammogramDetector (easiest method)"""
    print("\n" + "="*60)
    print("MAMMOGRAM DETECTOR TEST (RL + CNN)")
    print("="*60)
    
    # Import the detector
    from pipeline import MammogramDetector
    
    # Initialize
    print(f"\nLoading models from: {DETECTOR_MODELS}")
    detector = MammogramDetector(model_dir=DETECTOR_MODELS)
    
    # Run detection
    print(f"\nProcessing: {image_path}")
    result = detector.detect(image_path)
    
    # Print results
    print(f"\n--- RESULTS ---")
    print(f"Total detections: {result.count}")
    print(f"High confidence (>75%): {len(result.high_confidence())}")
    print(f"Patches analyzed: {result.n_patches}")
    print(f"Trajectory length: {len(result.trajectory)} positions")
    
    if result.detections:
        print(f"\nDetections:")
        for i, d in enumerate(result.detections[:10], 1):  # Show top 10
            print(f"  {i}. Position: ({d.x}, {d.y}) - Confidence: {d.confidence:.1%}")
        if len(result.detections) > 10:
            print(f"  ... and {len(result.detections) - 10} more")
    
    # Save visualization
    if output_path is None:
        output_path = os.path.join(PROJECT_ROOT, 'test_result.png')
    
    detector.visualize(result, output_path, image_path)
    print(f"\nVisualization saved: {output_path}")
    
    return result


def test_with_dataset(n_samples=5):
    """Test on INbreast dataset samples"""
    print("\n" + "="*60)
    print("DATASET TEST (INbreast)")
    print("="*60)
    
    import numpy as np
    import cv2
    import torch
    from stable_baselines3 import PPO
    from data_loader import INbreastDataset
    from mammogram_env_v4 import MammogramExplorerEnvV4
    from lesion_detector_v2 import ImprovedLesionDetector
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Check paths
    if not os.path.exists(DATA_DIR):
        print(f"\nERROR: Dataset not found at {DATA_DIR}")
        print("Please update DATA_DIR in this script to point to your INbreast dataset.")
        return
    
    if not os.path.exists(CNN_MODEL):
        print(f"\nERROR: CNN model not found at {CNN_MODEL}")
        return
    
    if not os.path.exists(RL_MODEL):
        print(f"\nERROR: RL model not found at {RL_MODEL}")
        return
    
    # Load dataset
    print(f"\nLoading dataset from: {DATA_DIR}")
    dataset = INbreastDataset(DATA_DIR, target_size=(512, 512), crop_to_breast=True)
    print(f"Loaded {len(dataset)} samples with lesions")
    
    # Load models
    print(f"\nLoading CNN model: {CNN_MODEL}")
    detector = ImprovedLesionDetector(CNN_MODEL, device=device)
    
    print(f"Loading RL model: {RL_MODEL}")
    env = MammogramExplorerEnvV4(dataset, window_size=64, step_size=48, max_steps=300, verbose=False)
    rl_model = PPO.load(RL_MODEL, env=env, device=device)
    
    # Output directory
    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'test_results')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nTesting on {n_samples} samples...")
    print("-" * 60)
    
    results = []
    
    for i in range(min(n_samples, len(dataset))):
        sample = dataset[i]
        
        # Reset environment with this sample
        obs, _ = env.reset()
        env.current_sample = sample
        env.breast_pixels = sample.breast_mask.sum()
        
        # Start from breast center
        mask = sample.breast_mask
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            env.agent_state.x = max(32, min(479, int(np.mean(xs))))
            env.agent_state.y = max(32, min(479, int(np.mean(ys))))
        
        env.agent_state.trajectory = [(env.agent_state.x, env.agent_state.y)]
        env.agent_state.coverage_map = np.zeros((512, 512), dtype=np.uint8)
        obs = env._get_observation()
        
        # Run RL exploration + CNN detection
        detections = []
        all_preds = []  # Store all predictions for heatmap
        visited = set()
        done = False
        
        while not done:
            x, y = env.agent_state.x, env.agent_state.y
            grid_pos = (x // 32, y // 32)
            
            if grid_pos not in visited:
                visited.add(grid_pos)
                
                # Extract patch
                half = 32
                x1, y1 = max(0, x-half), max(0, y-half)
                x2, y2 = min(512, x+half), min(512, y+half)
                patch = sample.image[y1:y2, x1:x2]
                
                if patch.shape != (64, 64):
                    padded = np.zeros((64, 64), dtype=np.float32)
                    padded[:patch.shape[0], :patch.shape[1]] = patch
                    patch = padded
                
                # CNN prediction
                patch_mask = sample.breast_mask[y1:y2, x1:x2]
                has_lesion, conf = detector.predict_patch(patch, patch_mask, use_tta=False)
                
                # Store all predictions for heatmap
                all_preds.append({'x': x, 'y': y, 'conf': conf})
                
                # Only accept predictions with >= 60% confidence
                if has_lesion and conf >= 0.6:
                    detections.append({'x': x, 'y': y, 'conf': conf})
            
            # RL agent decides next move
            action, _ = rl_model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        
        # Calculate metrics
        coverage = env._get_coverage() * 100
        n_gt = len(sample.lesions)
        n_det = len(detections)
        
        # Count true positives
        tp = 0
        for det in detections:
            for les in sample.lesions:
                dist = np.sqrt((det['x'] - les.center[0])**2 + (det['y'] - les.center[1])**2)
                if dist < 50:
                    tp += 1
                    break
        
        recall = tp / n_gt if n_gt > 0 else 1.0
        
        print(f"[{i+1}] {sample.file_id}: Coverage={coverage:.0f}%, "
              f"Detections={n_det}, GT={n_gt}, Recall={recall:.0%}")
        
        results.append({'coverage': coverage, 'detections': n_det, 'gt': n_gt, 'recall': recall})
        
        # Save visualization with confidence heatmap
        img = (sample.image * 255).astype(np.uint8)
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Create heatmap ONLY from predictions > 60% confidence
        # Feathered/fading edges using smooth Gaussian
        heatmap = np.zeros((512, 512), dtype=np.float32)
        for pred in all_preds:
            conf = pred['conf']
            if conf > 0.6:
                px, py = pred['x'], pred['y']
                sigma = 30 + (conf - 0.6) * 40
                radius = int(sigma * 3)
                intensity = (conf - 0.5) * 2
                
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        ny, nx = py + dy, px + dx
                        if 0 <= ny < 512 and 0 <= nx < 512:
                            dist_sq = dx**2 + dy**2
                            heat_val = intensity * np.exp(-dist_sq / (2 * sigma**2))
                            heatmap[ny, nx] = max(heatmap[ny, nx], heat_val)
        
        # Apply Gaussian blur for smooth feathering
        if heatmap.max() > 0:
            heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
            
            heatmap_norm = heatmap / heatmap.max()
            heatmap_u8 = (heatmap_norm * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_HOT)
            
            alpha = heatmap_norm ** 0.7
            alpha = np.clip(alpha * 0.9, 0, 0.9)
            alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
            
            blended = (img_color * (1 - alpha_3ch) + heatmap_color * alpha_3ch).astype(np.uint8)
            heat_mask = heatmap > 0.01
            img_color = np.where(np.stack([heat_mask]*3, axis=-1), blended, img_color)
        
        # Draw RL agent trajectory
        trajectory = env.agent_state.trajectory
        if len(trajectory) > 1:
            n_points = len(trajectory)
            for idx in range(1, n_points):
                progress = idx / n_points
                color = (int(200 * (1-progress)), int(150 + 50*progress), int(100 + 155*(1-progress)))
                thickness = max(1, int(2 * (1 - progress * 0.5)))
                cv2.line(img_color, trajectory[idx-1], trajectory[idx], color, thickness)
            
            cv2.circle(img_color, trajectory[0], 6, (0, 255, 0), -1)
            cv2.circle(img_color, trajectory[-1], 5, (255, 255, 0), -1)
        
        # Draw ground truth as hollow circles (outline only), very transparent
        overlay = img_color.copy()
        for les in sample.lesions:
            cx, cy = int(les.center[0]), int(les.center[1])
            cv2.circle(overlay, (cx, cy), 28, (0, 255, 0), 3)
        img_color = cv2.addWeighted(overlay, 0.3, img_color, 0.7, 0)
        
        # Info panel
        cv2.rectangle(img_color, (5, 5), (220, 85), (0, 0, 0), -1)
        cv2.rectangle(img_color, (5, 5), (220, 85), (100, 100, 100), 1)
        cv2.putText(img_color, f"Predictions: {n_det} (>60%)", (10, 28), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
        cv2.putText(img_color, f"Ground Truth: {n_gt}", (10, 52), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(img_color, f"Coverage: {coverage:.0f}%", (10, 76), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        cv2.imwrite(os.path.join(output_dir, f"test_{sample.file_id}.png"), img_color)
    
    # Summary
    print("-" * 60)
    avg_cov = np.mean([r['coverage'] for r in results])
    avg_recall = np.mean([r['recall'] for r in results])
    print(f"Average Coverage: {avg_cov:.1f}%")
    print(f"Average Recall: {avg_recall:.1%}")
    print(f"\nResults saved to: {output_dir}")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description='Test Mammogram Lesion Detection')
    parser.add_argument('--image', type=str, help='Path to mammogram image')
    parser.add_argument('--dataset', action='store_true', help='Test on INbreast dataset')
    parser.add_argument('--n_samples', type=int, default=5, help='Number of dataset samples to test')
    parser.add_argument('--output', type=str, help='Output path for visualization')
    args = parser.parse_args()
    
    print("="*60)
    print("MAMMOGRAM LESION DETECTION - TEST")
    print("="*60)
    print(f"Project root: {PROJECT_ROOT}")
    
    if args.dataset:
        # Test on INbreast dataset
        test_with_dataset(n_samples=args.n_samples)
    
    elif args.image:
        # Test on custom image
        if not os.path.exists(args.image):
            print(f"ERROR: Image not found: {args.image}")
            return
        test_with_detector_pipeline(args.image, args.output)
    
    else:
        # Default: test with sample image in mammogram_detector
        sample_image = os.path.join(PROJECT_ROOT, 'mammogram_detector', 'Mammographie.png')
        if os.path.exists(sample_image):
            test_with_detector_pipeline(sample_image)
        else:
            print(f"No sample image found at: {sample_image}")
            print("\nUsage:")
            print("  python run_test.py                    # Test with sample image")
            print("  python run_test.py --dataset          # Test with INbreast dataset")
            print("  python run_test.py --image path.png   # Test with custom image")


if __name__ == '__main__':
    main()

