"""
Mammogram Explorer V4 - CURIOSITY-DRIVEN EXPLORATION
Ultra-simplified rewards + Intrinsic curiosity bonus
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
from collections import deque

from data_loader import INbreastDataset, MammogramSample


@dataclass 
class AgentState:
    x: int
    y: int
    steps: int = 0
    coverage_map: np.ndarray = None
    trajectory: list = field(default_factory=list)
    visit_counts: np.ndarray = None  # For curiosity bonus


class MammogramExplorerEnvV4(gym.Env):
    """
    V4: Curiosity-Driven Exploration
    
    Key changes:
    - ULTRA-SIMPLE reward: Just coverage gain
    - Intrinsic curiosity bonus for visiting novel states
    - No penalties (only positive rewards)
    - Spiral initialization to teach exploration pattern
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        dataset: INbreastDataset,
        window_size: int = 64,
        step_size: int = 48,  # Even larger steps
        max_steps: int = 300,  # Fewer steps needed
        render_mode: Optional[str] = None,
        target_coverage: float = 0.85,  # Easier target
        curiosity_weight: float = 0.5,  # Intrinsic motivation weight
        verbose: bool = False,
    ):
        super().__init__()

        self.dataset = dataset
        self.window_size = window_size
        self.step_size = step_size
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.target_coverage = target_coverage
        self.curiosity_weight = curiosity_weight
        self.verbose = verbose

        self.img_height, self.img_width = dataset.target_size
        self.episode_count = 0
        
        # Grid for visit counting (for curiosity)
        self.grid_h = self.img_height // step_size
        self.grid_w = self.img_width // step_size

        # 8 directional actions
        self.action_space = spaces.Discrete(8)
        self.action_deltas = {
            0: (-1, 0),   # Up
            1: (1, 0),    # Down  
            2: (0, -1),   # Left
            3: (0, 1),    # Right
            4: (-1, -1),  # Up-Left
            5: (-1, 1),   # Up-Right
            6: (1, -1),   # Down-Left
            7: (1, 1),    # Down-Right
        }

        # Simple 3-channel observation
        # 1: Image window
        # 2: Unexplored map (1 = unexplored, 0 = explored)
        # 3: Visit count heatmap (for curiosity)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(3, window_size, window_size),
            dtype=np.float32
        )

        self.current_sample: Optional[MammogramSample] = None
        self.agent_state: Optional[AgentState] = None
        self.breast_pixels: int = 0

    def _get_window(self, data: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
        """Get window centered at agent position"""
        x, y = self.agent_state.x, self.agent_state.y
        half = self.window_size // 2
        
        y1, y2 = max(0, y - half), min(self.img_height, y + half)
        x1, x2 = max(0, x - half), min(self.img_width, x + half)
        
        window = data[y1:y2, x1:x2].copy()
        
        # Pad if at edges
        py1, py2 = half - (y - y1), half - (y2 - y)
        px1, px2 = half - (x - x1), half - (x2 - x)
        
        if any([py1 > 0, py2 > 0, px1 > 0, px2 > 0]):
            window = np.pad(window, ((max(0,py1), max(0,py2)), (max(0,px1), max(0,px2))),
                          mode='constant', constant_values=pad_val)
        
        if window.shape != (self.window_size, self.window_size):
            window = cv2.resize(window.astype(np.float32), (self.window_size, self.window_size))
        
        return window.astype(np.float32)

    def _get_observation(self) -> np.ndarray:
        """3-channel observation"""
        # Channel 1: Image
        img = self._get_window(self.current_sample.image)
        
        # Channel 2: Unexplored breast tissue
        unexplored = (1 - self.agent_state.coverage_map) * self.current_sample.breast_mask
        unexplored_window = self._get_window(unexplored.astype(np.float32), pad_val=0.0)
        
        # Channel 3: Novelty map (inverse of visit counts, normalized)
        visit_map = cv2.resize(self.agent_state.visit_counts.astype(np.float32), 
                               (self.img_width, self.img_height))
        max_visits = max(visit_map.max(), 1)
        novelty_map = 1.0 - (visit_map / max_visits)  # High = novel, Low = visited often
        novelty_window = self._get_window(novelty_map, pad_val=0.0)
        
        return np.stack([img, unexplored_window, novelty_window], axis=0)

    def _get_coverage(self) -> float:
        """Calculate breast tissue coverage"""
        if self.breast_pixels == 0:
            return 1.0
        explored = (self.agent_state.coverage_map * self.current_sample.breast_mask).sum()
        return explored / self.breast_pixels

    def _mark_explored(self) -> float:
        """Mark current window as explored, return new pixels covered"""
        x, y = self.agent_state.x, self.agent_state.y
        half = self.window_size // 2
        
        y1, y2 = max(0, y - half), min(self.img_height, y + half)
        x1, x2 = max(0, x - half), min(self.img_width, x + half)
        
        # Count NEW breast pixels being covered
        mask_region = self.current_sample.breast_mask[y1:y2, x1:x2]
        coverage_region = self.agent_state.coverage_map[y1:y2, x1:x2]
        new_pixels = ((1 - coverage_region) * mask_region).sum()
        
        # Mark as explored
        self.agent_state.coverage_map[y1:y2, x1:x2] = 1
        
        return new_pixels

    def _get_curiosity_bonus(self) -> float:
        """Intrinsic curiosity reward based on visit counts"""
        gx = min(self.agent_state.x // self.step_size, self.grid_w - 1)
        gy = min(self.agent_state.y // self.step_size, self.grid_h - 1)
        
        visit_count = self.agent_state.visit_counts[gy, gx]
        
        # Reward inversely proportional to visit count
        # First visit = 1.0, second = 0.5, third = 0.33, etc.
        curiosity = 1.0 / (visit_count + 1)
        
        # Update visit count
        self.agent_state.visit_counts[gy, gx] += 1
        
        return curiosity

    def _find_start(self) -> Tuple[int, int]:
        """Start at breast centroid"""
        mask = self.current_sample.breast_mask
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return self.img_width // 2, self.img_height // 2
        
        cx, cy = int(np.mean(xs)), int(np.mean(ys))
        half = self.window_size // 2
        return (max(half, min(self.img_width - half, cx)),
                max(half, min(self.img_height - half, cy)))

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        self.current_sample = self.dataset.get_random_sample()
        self.episode_count += 1
        self.breast_pixels = self.current_sample.breast_mask.sum()
        
        start_x, start_y = self._find_start()
        
        self.agent_state = AgentState(
            x=start_x,
            y=start_y,
            steps=0,
            coverage_map=np.zeros((self.img_height, self.img_width), dtype=np.uint8),
            trajectory=[(start_x, start_y)],
            visit_counts=np.zeros((self.grid_h, self.grid_w), dtype=np.float32),
        )
        
        # Mark initial position
        self._mark_explored()
        self._get_curiosity_bonus()
        
        if self.verbose:
            print(f"\n🎯 EP {self.episode_count} | {self.current_sample.file_id}")
        
        return self._get_observation(), {'coverage': self._get_coverage()}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        action = int(action)
        
        prev_cov = self._get_coverage()
        prev_x, prev_y = self.agent_state.x, self.agent_state.y
        
        # Move
        dy, dx = self.action_deltas[action]
        new_x = prev_x + dx * self.step_size
        new_y = prev_y + dy * self.step_size
        
        # Clamp
        half = self.window_size // 2
        new_x = max(half, min(self.img_width - half, new_x))
        new_y = max(half, min(self.img_height - half, new_y))
        
        moved = (new_x != prev_x or new_y != prev_y)
        
        # === ULTRA-SIMPLE REWARD ===
        reward = 0.0
        
        if moved:
            self.agent_state.x = new_x
            self.agent_state.y = new_y
            self.agent_state.trajectory.append((new_x, new_y))
            
            # 1. Coverage reward (main signal)
            new_pixels = self._mark_explored()
            new_cov = self._get_coverage()
            cov_gain = new_cov - prev_cov
            
            if cov_gain > 0:
                reward += cov_gain * 100.0  # +1 per 1% coverage
            
            # 2. Curiosity bonus (intrinsic motivation)
            curiosity = self._get_curiosity_bonus()
            reward += curiosity * self.curiosity_weight
            
        else:
            # Hit wall - small penalty
            reward = -0.1
        
        self.agent_state.steps += 1
        
        # Termination
        coverage = self._get_coverage()
        terminated = coverage >= self.target_coverage
        truncated = self.agent_state.steps >= self.max_steps
        
        if terminated:
            efficiency = 1.0 - (self.agent_state.steps / self.max_steps)
            reward += 50.0 + efficiency * 30.0  # Success bonus
            if self.verbose:
                print(f"  ✅ SUCCESS! {coverage*100:.1f}% in {self.agent_state.steps} steps")
        elif truncated:
            reward += coverage * 20.0  # Partial credit
            if self.verbose:
                print(f"  ⏱️ END: {coverage*100:.1f}%")
        
        info = {
            'coverage': coverage,
            'steps': self.agent_state.steps,
            'curiosity': reward,
        }
        
        return self._get_observation(), reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None
            
        img = (self.current_sample.image * 255).astype(np.uint8)
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Show explored in green
        explored = self.agent_state.coverage_map * self.current_sample.breast_mask
        img_color[:,:,1] = np.clip(img_color[:,:,1] + explored * 60, 0, 255).astype(np.uint8)
        
        # Draw trajectory
        if len(self.agent_state.trajectory) > 1:
            for i in range(1, len(self.agent_state.trajectory)):
                p1 = self.agent_state.trajectory[i-1]
                p2 = self.agent_state.trajectory[i]
                cv2.line(img_color, p1, p2, (255, 200, 0), 2)
        
        # Draw agent
        x, y = self.agent_state.x, self.agent_state.y
        half = self.window_size // 2
        cv2.rectangle(img_color, (x-half, y-half), (x+half, y+half), (0, 255, 255), 2)
        cv2.circle(img_color, (x, y), 6, (0, 255, 255), -1)
        
        # Text
        cov = self._get_coverage()
        cv2.putText(img_color, f"Coverage: {cov*100:.1f}%", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        
        if self.render_mode == "human":
            cv2.imshow("Explorer V4", img_color)
            cv2.waitKey(1)
        
        return img_color

    def close(self):
        cv2.destroyAllWindows()


# Aliases
MammogramExplorerEnv = MammogramExplorerEnvV4
MammogramLesionEnv = MammogramExplorerEnvV4

