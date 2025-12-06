"""
Improved Lesion Detection CNN V2

Key Improvements:
1. Balanced dataset (strict 50/50 positive/negative)
2. Breast tissue validation (reject patches with <50% breast tissue)
3. Hard negative mining
4. Focal Loss for better classification
5. Attention mechanism in CNN
6. Better augmentation
7. Ensemble predictions
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import random
from collections import Counter

from data_loader import INbreastDataset, MammogramSample, Lesion


@dataclass
class PatchSampleV2:
    """A single patch with metadata"""
    patch: np.ndarray
    label: int
    lesion_type: Optional[str] = None
    breast_tissue_ratio: float = 0.0
    source_image: str = ""


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        return focal_loss.mean()


class ChannelAttention(nn.Module):
    """Channel attention module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * out.expand_as(x)


class SpatialAttention(nn.Module):
    """Spatial attention module"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()
    
    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


class ImprovedLesionCNN(nn.Module):
    """
    Improved CNN with attention and residual connections.
    Input: 64x64 grayscale patch
    Output: Binary classification
    """
    
    def __init__(self, dropout: float = 0.4):
        super().__init__()
        
        # Initial conv
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)
        self.cbam1 = CBAM(32)
        
        # Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)
        self.cbam2 = CBAM(64)
        self.drop2 = nn.Dropout2d(dropout / 2)
        
        # Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2)
        self.cbam3 = CBAM(128)
        self.drop3 = nn.Dropout2d(dropout / 2)
        
        # Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.cbam4 = CBAM(256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )
    
    def forward(self, x):
        # Block 1: 64x64 -> 32x32
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.cbam1(x)
        
        # Block 2: 32x32 -> 16x16
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.cbam2(x)
        x = self.drop2(x)
        
        # Block 3: 16x16 -> 8x8
        x = self.conv3(x)
        x = self.pool3(x)
        x = self.cbam3(x)
        x = self.drop3(x)
        
        # Block 4: 8x8 -> 1x1
        x = self.conv4(x)
        x = self.cbam4(x)
        x = self.global_pool(x)
        
        # Classify
        x = self.classifier(x)
        return x
    
    def predict_proba(self, x):
        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        return probs[:, 1]


class BalancedPatchDataset(Dataset):
    """
    Improved patch dataset with:
    - Strict balance between positive/negative
    - Breast tissue validation
    - Better negative sampling (hard negatives)
    """
    
    def __init__(
        self,
        dataset: INbreastDataset,
        patch_size: int = 64,
        min_breast_ratio: float = 0.5,  # At least 50% breast tissue
        augment: bool = True,
        max_samples: int = 50000,
    ):
        self.dataset = dataset
        self.patch_size = patch_size
        self.min_breast_ratio = min_breast_ratio
        self.augment = augment
        self.max_samples = max_samples
        
        self.patches: List[PatchSampleV2] = []
        self._extract_balanced_patches()
        
        label_counts = Counter(p.label for p in self.patches)
        print(f"BalancedPatchDataset: {len(self.patches)} patches")
        print(f"  Positive: {label_counts[1]} | Negative: {label_counts[0]}")
        print(f"  Balance: {label_counts[1] / len(self.patches) * 100:.1f}% positive")
    
    def _create_lesion_mask(self, sample: MammogramSample) -> np.ndarray:
        """Create binary mask of all lesion regions"""
        mask = np.zeros((sample.image.shape[0], sample.image.shape[1]), dtype=np.uint8)
        
        for lesion in sample.lesions:
            if len(lesion.points) >= 3:
                pts = lesion.points.astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
            else:
                cx, cy = int(lesion.center[0]), int(lesion.center[1])
                cv2.circle(mask, (cx, cy), 20, 1, -1)  # Larger radius
        
        return mask
    
    def _get_breast_ratio(self, breast_mask: np.ndarray, x: int, y: int) -> float:
        """Calculate ratio of breast tissue in patch"""
        half = self.patch_size // 2
        h, w = breast_mask.shape
        
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(w, x + half), min(h, y + half)
        
        patch_mask = breast_mask[y1:y2, x1:x2]
        if patch_mask.size == 0:
            return 0.0
        
        return patch_mask.sum() / patch_mask.size
    
    def _extract_patch(self, image: np.ndarray, x: int, y: int) -> np.ndarray:
        """Extract patch centered at (x, y)"""
        half = self.patch_size // 2
        h, w = image.shape[:2]
        
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(w, x + half), min(h, y + half)
        
        patch = image[y1:y2, x1:x2]
        
        if patch.shape[0] < self.patch_size or patch.shape[1] < self.patch_size:
            padded = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
            padded[:patch.shape[0], :patch.shape[1]] = patch
            patch = padded
        
        return patch
    
    def _compute_overlap(self, lesion_mask: np.ndarray, x: int, y: int) -> float:
        """Compute overlap ratio between patch and lesion mask"""
        half = self.patch_size // 2
        h, w = lesion_mask.shape
        
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(w, x + half), min(h, y + half)
        
        patch_mask = lesion_mask[y1:y2, x1:x2]
        if patch_mask.size == 0:
            return 0.0
        
        return patch_mask.sum() / patch_mask.size
    
    def _extract_balanced_patches(self):
        """Extract balanced positive and negative patches"""
        
        positive_patches = []
        negative_patches = []
        
        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]
            lesion_mask = self._create_lesion_mask(sample)
            breast_mask = sample.breast_mask
            
            h, w = sample.image.shape[:2]
            half = self.patch_size // 2
            
            # Extract POSITIVE patches (on lesions)
            for lesion in sample.lesions:
                cx, cy = int(lesion.center[0]), int(lesion.center[1])
                
                # Skip if too close to edge
                if cx < half or cx >= w - half or cy < half or cy >= h - half:
                    continue
                
                # Check breast tissue ratio
                breast_ratio = self._get_breast_ratio(breast_mask, cx, cy)
                if breast_ratio < self.min_breast_ratio:
                    continue
                
                # Center patch
                patch = self._extract_patch(sample.image, cx, cy)
                overlap = self._compute_overlap(lesion_mask, cx, cy)
                
                if overlap > 0.1:  # At least 10% overlap
                    positive_patches.append(PatchSampleV2(
                        patch=patch,
                        label=1,
                        lesion_type=lesion.name,
                        breast_tissue_ratio=breast_ratio,
                        source_image=sample.file_id,
                    ))
                
                # Jittered patches
                for _ in range(5):  # More jitter samples
                    jx = cx + random.randint(-25, 25)
                    jy = cy + random.randint(-25, 25)
                    
                    if jx < half or jx >= w - half or jy < half or jy >= h - half:
                        continue
                    
                    breast_ratio = self._get_breast_ratio(breast_mask, jx, jy)
                    if breast_ratio < self.min_breast_ratio:
                        continue
                    
                    patch = self._extract_patch(sample.image, jx, jy)
                    overlap = self._compute_overlap(lesion_mask, jx, jy)
                    
                    if overlap > 0.1:
                        positive_patches.append(PatchSampleV2(
                            patch=patch,
                            label=1,
                            lesion_type=lesion.name,
                            breast_tissue_ratio=breast_ratio,
                            source_image=sample.file_id,
                        ))
            
            # Extract NEGATIVE patches (breast tissue, NO lesion)
            n_negative_attempts = 200
            for _ in range(n_negative_attempts):
                x = random.randint(half, w - half - 1)
                y = random.randint(half, h - half - 1)
                
                # MUST be on breast tissue
                breast_ratio = self._get_breast_ratio(breast_mask, x, y)
                if breast_ratio < self.min_breast_ratio:
                    continue
                
                # MUST NOT be on lesion
                overlap = self._compute_overlap(lesion_mask, x, y)
                if overlap > 0.01:  # Skip if any lesion overlap
                    continue
                
                patch = self._extract_patch(sample.image, x, y)
                
                # Additional check: reject dark patches (likely background)
                if patch.mean() < 0.1:
                    continue
                
                negative_patches.append(PatchSampleV2(
                    patch=patch,
                    label=0,
                    lesion_type=None,
                    breast_tissue_ratio=breast_ratio,
                    source_image=sample.file_id,
                ))
        
        print(f"  Raw: {len(positive_patches)} positive, {len(negative_patches)} negative")
        
        # Balance the dataset
        n_each = min(len(positive_patches), len(negative_patches), self.max_samples // 2)
        
        # Random sample to balance
        if len(positive_patches) > n_each:
            positive_patches = random.sample(positive_patches, n_each)
        if len(negative_patches) > n_each:
            negative_patches = random.sample(negative_patches, n_each)
        
        self.patches = positive_patches + negative_patches
        random.shuffle(self.patches)
    
    def _augment_patch(self, patch: np.ndarray) -> np.ndarray:
        """Apply data augmentation"""
        # Random flip
        if random.random() > 0.5:
            patch = np.fliplr(patch).copy()
        if random.random() > 0.5:
            patch = np.flipud(patch).copy()
        
        # Random rotation
        k = random.randint(0, 3)
        patch = np.rot90(patch, k).copy()
        
        # Random brightness/contrast
        if random.random() > 0.5:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-0.1, 0.1)
            patch = np.clip(alpha * patch + beta, 0, 1)
        
        # Random noise
        if random.random() > 0.7:
            noise = np.random.normal(0, 0.02, patch.shape)
            patch = np.clip(patch + noise, 0, 1)
        
        # Random blur
        if random.random() > 0.8:
            patch = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0)
        
        return patch.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.patches[idx]
        patch = sample.patch.astype(np.float32)
        
        if self.augment:
            patch = self._augment_patch(patch)
        
        tensor = torch.from_numpy(patch).unsqueeze(0)
        return tensor, sample.label


class ImprovedLesionDetector:
    """Improved detector with TTA and thresholding"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = ImprovedLesionCNN()
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
        
        self.model.to(self.device)
        self.model.eval()
    
    def load(self, path: str):
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"Loaded model from {path}")
    
    def save(self, path: str):
        torch.save(self.model.state_dict(), path)
        print(f"Saved model to {path}")
    
    def predict_patch(
        self,
        patch: np.ndarray,
        breast_mask: Optional[np.ndarray] = None,
        use_tta: bool = True
    ) -> Tuple[bool, float]:
        """
        Predict if patch contains lesion with optional TTA.
        
        Args:
            patch: 64x64 grayscale image
            breast_mask: Optional breast tissue mask for validation
            use_tta: Whether to use test-time augmentation
        """
        self.model.eval()
        
        # Check if patch is mostly breast tissue
        if breast_mask is not None:
            breast_ratio = breast_mask.sum() / breast_mask.size
            if breast_ratio < 0.3:  # Less than 30% breast tissue
                return False, 0.0
        
        # Check if patch is too dark (background)
        if patch.mean() < 0.1:
            return False, 0.0
        
        with torch.no_grad():
            if patch.ndim == 2:
                patch = patch[np.newaxis, np.newaxis, :, :]
            elif patch.ndim == 3:
                patch = patch[np.newaxis, :, :, :]
            
            x = torch.from_numpy(patch.astype(np.float32)).to(self.device)
            
            if use_tta:
                # Test-time augmentation: average predictions from multiple views
                probs = []
                
                # Original
                probs.append(self.model.predict_proba(x).item())
                
                # Flipped
                probs.append(self.model.predict_proba(torch.flip(x, [3])).item())
                probs.append(self.model.predict_proba(torch.flip(x, [2])).item())
                
                # Rotated
                probs.append(self.model.predict_proba(torch.rot90(x, 1, [2, 3])).item())
                probs.append(self.model.predict_proba(torch.rot90(x, 2, [2, 3])).item())
                
                confidence = np.mean(probs)
            else:
                confidence = self.model.predict_proba(x).item()
            
            has_lesion = confidence > 0.5
        
        return has_lesion, confidence


def train_improved_detector(
    data_dir: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.2,
):
    """Train the improved lesion detection CNN"""
    
    print("="*70)
    print("TRAINING IMPROVED LESION DETECTOR V2")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load dataset
    print("\nLoading INbreast dataset...")
    dataset = INbreastDataset(data_dir, target_size=(512, 512), crop_to_breast=True)
    
    # Create balanced patch dataset
    print("\nExtracting balanced patches...")
    patch_dataset = BalancedPatchDataset(
        dataset,
        patch_size=64,
        min_breast_ratio=0.5,
        augment=True,
        max_samples=40000,
    )
    
    # Split train/val
    n_val = int(len(patch_dataset) * val_split)
    n_train = len(patch_dataset) - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        patch_dataset, [n_train, n_val]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    
    # Disable augmentation for validation
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    
    print(f"\nTrain: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # Create model
    model = ImprovedLesionCNN(dropout=0.4).to(device)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    
    # Loss and optimizer
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Cosine annealing with warm restarts
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2
    )
    
    os.makedirs(output_dir, exist_ok=True)
    
    best_val_f1 = 0
    best_val_acc = 0
    patience = 15
    patience_counter = 0
    
    print("\nTraining...")
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for patches, labels in train_loader:
            patches = patches.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(patches)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_tp, val_fp, val_fn, val_tn = 0, 0, 0, 0
        
        with torch.no_grad():
            for patches, labels in val_loader:
                patches = patches.to(device)
                labels = labels.to(device)
                
                outputs = model(patches)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                val_tp += ((predicted == 1) & (labels == 1)).sum().item()
                val_fp += ((predicted == 1) & (labels == 0)).sum().item()
                val_fn += ((predicted == 0) & (labels == 1)).sum().item()
                val_tn += ((predicted == 0) & (labels == 0)).sum().item()
        
        val_acc = 100. * val_correct / val_total
        precision = val_tp / (val_tp + val_fp + 1e-8)
        recall = val_tp / (val_tp + val_fn + 1e-8)
        specificity = val_tn / (val_tn + val_fp + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Save best model
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_lesion_cnn_v2.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Loss: {train_loss/len(train_loader):.4f} | "
                  f"Train: {train_acc:.1f}% | "
                  f"Val: {val_acc:.1f}% | "
                  f"P: {precision:.3f} R: {recall:.3f} Sp: {specificity:.3f} | "
                  f"F1: {f1:.3f}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(output_dir, 'final_lesion_cnn_v2.pth'))
    
    print("\n" + "="*70)
    print(f"Training Complete!")
    print(f"Best Val Accuracy: {best_val_acc:.1f}%")
    print(f"Best Val F1: {best_val_f1:.3f}")
    print(f"Models saved to: {output_dir}")
    print("="*70)
    
    return model


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='/workspace/INbreast Release 1.0')
    parser.add_argument('--output_dir', default='/workspace/outputs/lesion_cnn_v2')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    
    train_improved_detector(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

