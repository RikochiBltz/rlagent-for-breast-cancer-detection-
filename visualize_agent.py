"""
Visualize Agent Movement on Mammogram Images
Generates videos and trajectory visualizations
"""

import os
import sys
import numpy as np
import cv2
import torch
from datetime import datetime

# Get project root directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from stable_baselines3 import PPO
from data_loader import INbreastDataset
from mammogram_env_v4 import MammogramExplorerEnvV4

# ============== CONFIGURATION ==============
DATA_DIR = r"D:\RL inbreast\INbreast Release 1.0"
RL_MODEL = os.path.join(PROJECT_ROOT, 'outputs', 'models', 'curiosity_v4_20251205_183931', 'best_model.zip')
VIZ_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'visualizations')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ===========================================


def create_visualization_frame(env, step_num, total_reward):
    """Create a single visualization frame"""
    img = (env.current_sample.image * 255).astype(np.uint8)
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Draw explored area (green overlay)
    explored = env.agent_state.coverage_map * env.current_sample.breast_mask
    overlay = img_color.copy()
    overlay[:, :, 1] = np.clip(overlay[:, :, 1] + explored * 80, 0, 255).astype(np.uint8)
    img_color = cv2.addWeighted(img_color, 0.5, overlay, 0.5, 0)
    
    # Draw trajectory with gradient color (blue to red)
    traj = env.agent_state.trajectory
    if len(traj) > 1:
        for i in range(1, len(traj)):
            t = i / len(traj)
            color = (int(255 * (1 - t)), 50, int(255 * t))  # Blue -> Red
            thickness = max(1, int(3 * t))
            cv2.line(img_color, traj[i - 1], traj[i], color, thickness)
    
    # Draw all visited positions as small dots
    for i, pos in enumerate(traj):
        t = i / max(len(traj), 1)
        color = (int(255 * (1 - t)), 100, int(255 * t))
        cv2.circle(img_color, pos, 3, color, -1)
    
    # Draw current window
    x, y = env.agent_state.x, env.agent_state.y
    half = env.window_size // 2
    cv2.rectangle(img_color, (x - half, y - half), (x + half, y + half), (0, 255, 255), 2)
    
    # Draw agent position
    cv2.circle(img_color, (x, y), 8, (0, 255, 255), -1)
    cv2.circle(img_color, (x, y), 8, (0, 0, 0), 2)
    
    # Draw start position
    if traj:
        cv2.circle(img_color, traj[0], 10, (0, 255, 0), 3)
    
    # Info panel
    coverage = env._get_coverage() * 100
    
    texts = [
        f"Step: {step_num}",
        f"Coverage: {coverage:.1f}%",
        f"Reward: {total_reward:.1f}",
        f"Position: ({x}, {y})",
    ]
    
    y_offset = 25
    for text in texts:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_color, (8, y_offset - th - 5), (15 + tw, y_offset + 5), (0, 0, 0), -1)
        cv2.putText(img_color, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 28
    
    # Progress bar
    bar_width, bar_height = 200, 20
    bar_x, bar_y = 10, img_color.shape[0] - 40
    cv2.rectangle(img_color, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
    filled = int(bar_width * min(coverage / 100, 1.0))
    color = (0, 255, 0) if coverage >= 85 else (0, 200, 255)
    cv2.rectangle(img_color, (bar_x, bar_y), (bar_x + filled, bar_y + bar_height), color, -1)
    cv2.rectangle(img_color, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 1)
    cv2.putText(img_color, f"{coverage:.0f}%", (bar_x + bar_width + 10, bar_y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return img_color


def create_heatmap(env, trajectory):
    """Create trajectory heatmap"""
    heatmap = np.zeros((env.img_height, env.img_width), dtype=np.float32)
    
    for x, y in trajectory:
        for dy in range(-30, 31):
            for dx in range(-30, 31):
                ny, nx = y + dy, x + dx
                if 0 <= ny < env.img_height and 0 <= nx < env.img_width:
                    dist = np.sqrt(dx**2 + dy**2)
                    heatmap[ny, nx] += np.exp(-dist / 15)
    
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    return heatmap


def visualize_episode(model, env, output_dir, episode_num=0):
    """Run one episode and create visualization"""
    obs, info = env.reset()
    frames = []
    total_reward = 0
    done = False
    step = 0
    
    print(f"\n🎬 Recording Episode {episode_num + 1}...")
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step += 1
        
        frame = create_visualization_frame(env, step, total_reward)
        frames.append(frame)
        
        if step % 50 == 0:
            print(f"   Step {step}: Coverage = {env._get_coverage()*100:.1f}%")
    
    coverage = env._get_coverage() * 100
    success = "✅ SUCCESS" if coverage >= 85 else "⚠️ INCOMPLETE"
    print(f"   {success} | Final Coverage: {coverage:.1f}% | Steps: {step}")
    
    # Save video
    if frames:
        os.makedirs(output_dir, exist_ok=True)
        
        video_path = os.path.join(output_dir, f"episode_{episode_num + 1}.mp4")
        h, w = frames[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 15, (w, h))
        for frame in frames:
            out.write(frame)
        out.release()
        print(f"   📹 Video: {video_path}")
        
        # Save final frame
        final_path = os.path.join(output_dir, f"final_{episode_num + 1}.png")
        cv2.imwrite(final_path, frames[-1])
        print(f"   🖼️ Final: {final_path}")
        
        # Heatmap
        heatmap = create_heatmap(env, env.agent_state.trajectory)
        heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        img_gray = (env.current_sample.image * 255).astype(np.uint8)
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        blended = cv2.addWeighted(img_rgb, 0.4, heatmap_color, 0.6, 0)
        heatmap_path = os.path.join(output_dir, f"heatmap_{episode_num + 1}.png")
        cv2.imwrite(heatmap_path, blended)
        print(f"   🔥 Heatmap: {heatmap_path}")
    
    return {'coverage': coverage, 'steps': step, 'reward': total_reward}


def main():
    print("=" * 60)
    print("AGENT VISUALIZATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    
    # Load dataset
    print(f"\nLoading dataset from {DATA_DIR}...")
    dataset = INbreastDataset(DATA_DIR, target_size=(512, 512), crop_to_breast=True)
    print(f"   Loaded {len(dataset)} samples")
    
    # Create environment
    env = MammogramExplorerEnvV4(
        dataset,
        window_size=64,
        step_size=48,
        max_steps=300,
        target_coverage=0.85,
        curiosity_weight=0.5,
        verbose=False,
    )
    
    # Load model
    print(f"\nLoading model from {RL_MODEL}...")
    model = PPO.load(RL_MODEL, env=env, device=DEVICE)
    print("   Model loaded!")
    
    # Create visualizations
    viz_dir = VIZ_OUTPUT_DIR
    os.makedirs(viz_dir, exist_ok=True)
    print(f"\nOutput: {viz_dir}")
    
    # Run episodes
    n_episodes = 5
    results = []
    
    for i in range(n_episodes):
        result = visualize_episode(model, env, viz_dir, episode_num=i)
        results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    
    coverages = [r['coverage'] for r in results]
    successes = sum(1 for c in coverages if c >= 85)
    
    print(f"Mean Coverage: {np.mean(coverages):.1f}%")
    print(f"Success Rate: {successes}/{n_episodes}")
    print(f"\n📁 Files saved to: {viz_dir}")
    
    env.close()
    print("\n✅ Done!")


if __name__ == "__main__":
    main()

