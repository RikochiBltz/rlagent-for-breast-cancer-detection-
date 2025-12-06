"""
INbreast Dataset Loader
Handles loading DICOM images and XML lesion annotations
"""

import os
import glob
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import cv2


@dataclass
class Lesion:
    """Represents a lesion annotation"""
    name: str  # 'Mass', 'Calcification', etc.
    points: np.ndarray  # (N, 2) array of polygon points
    center: Tuple[float, float]  # Center of the lesion
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)


@dataclass
class MammogramSample:
    """Single mammogram with its lesions"""
    file_id: str
    image: np.ndarray  # The mammogram image
    lesions: List[Lesion]
    original_shape: Tuple[int, int]
    breast_mask: np.ndarray  # Binary mask of breast region


def extract_breast_region(image: np.ndarray, padding: int = 10) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    """
    Extract the breast region from mammogram by removing black background.
    
    Returns:
        cropped_image: Image cropped to breast bounding box
        bbox: (x_min, y_min, x_max, y_max) of the crop in original image
        breast_mask: Binary mask of breast region (same size as cropped image)
    """
    # Convert to uint8 for thresholding
    img_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
    
    # Threshold to find breast region (anything above background)
    # Use Otsu's method for adaptive thresholding
    _, binary = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # If Otsu fails (all black or all white), use simple threshold
    if binary.sum() == 0 or binary.sum() == binary.size * 255:
        _, binary = cv2.threshold(img_uint8, 10, 255, cv2.THRESH_BINARY)
    
    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Find the largest contour (the breast)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        # No contours found, return original
        h, w = image.shape[:2]
        return image, (0, 0, w, h), np.ones_like(image, dtype=np.uint8)
    
    # Get the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Create breast mask
    breast_mask = np.zeros_like(binary)
    cv2.drawContours(breast_mask, [largest_contour], -1, 255, -1)
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding
    x_min = max(0, x - padding)
    y_min = max(0, y - padding)
    x_max = min(image.shape[1], x + w + padding)
    y_max = min(image.shape[0], y + h + padding)
    
    # Crop image and mask
    cropped_image = image[y_min:y_max, x_min:x_max]
    cropped_mask = breast_mask[y_min:y_max, x_min:x_max]
    
    return cropped_image, (x_min, y_min, x_max, y_max), cropped_mask
    

def parse_point_string(point_str: str) -> Tuple[float, float]:
    """Parse '(x, y)' string to tuple of floats"""
    # Remove parentheses and split
    clean = point_str.strip('()').replace(' ', '')
    parts = clean.split(',')
    return float(parts[0]), float(parts[1])


def parse_xml_annotations(xml_path: str) -> List[Lesion]:
    """Parse XML file to extract lesion annotations"""
    lesions = []
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Navigate the plist structure
        main_dict = root.find('dict')
        if main_dict is None:
            return lesions
            
        # Find the Images array
        keys = main_dict.findall('key')
        arrays = main_dict.findall('array')
        
        images_array = None
        for i, key in enumerate(keys):
            if key.text == 'Images':
                # Find the corresponding array
                array_idx = 0
                for child in main_dict:
                    if child.tag == 'key' and child.text == 'Images':
                        # Next array element
                        found_key = True
                    elif child.tag == 'array' and found_key:
                        images_array = child
                        break
                break
        
        if images_array is None:
            # Try alternative parsing
            for child in main_dict:
                if child.tag == 'array':
                    images_array = child
                    break
        
        if images_array is None:
            return lesions
            
        # Get ROIs from first image
        for image_dict in images_array.findall('dict'):
            rois_array = None
            current_key = None
            
            for child in image_dict:
                if child.tag == 'key':
                    current_key = child.text
                elif child.tag == 'array' and current_key == 'ROIs':
                    rois_array = child
                    break
            
            if rois_array is None:
                continue
                
            # Parse each ROI
            for roi_dict in rois_array.findall('dict'):
                lesion_name = None
                points_px = []
                current_key = None
                
                for child in roi_dict:
                    if child.tag == 'key':
                        current_key = child.text
                    elif child.tag == 'string' and current_key == 'Name':
                        lesion_name = child.text
                    elif child.tag == 'array' and current_key == 'Point_px':
                        for point_str in child.findall('string'):
                            try:
                                x, y = parse_point_string(point_str.text)
                                points_px.append([x, y])
                            except:
                                continue
                
                if lesion_name and len(points_px) > 0:
                    points = np.array(points_px)
                    center = (np.mean(points[:, 0]), np.mean(points[:, 1]))
                    bbox = (
                        int(np.min(points[:, 0])),
                        int(np.min(points[:, 1])),
                        int(np.max(points[:, 0])),
                        int(np.max(points[:, 1]))
                    )
                    lesions.append(Lesion(
                        name=lesion_name,
                        points=points,
                        center=center,
                        bbox=bbox
                    ))
    
    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")
    
    return lesions


def load_dicom_image(dicom_path: str, normalize: bool = True) -> np.ndarray:
    """Load DICOM image and convert to numpy array"""
    dcm = pydicom.dcmread(dicom_path)
    
    # Apply VOI LUT if present
    image = apply_voi_lut(dcm.pixel_array, dcm)
    
    # Convert to float
    image = image.astype(np.float32)
    
    if normalize:
        # Normalize to 0-1
        img_min, img_max = image.min(), image.max()
        if img_max > img_min:
            image = (image - img_min) / (img_max - img_min)
    
    return image


class INbreastDataset:
    """Dataset class for INbreast mammograms with lesion annotations"""
    
    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (512, 512),
        only_with_lesions: bool = True,
        crop_to_breast: bool = True
    ):
        """
        Args:
            data_dir: Path to 'INbreast Release 1.0' folder
            target_size: Resize images to this size (height, width)
            only_with_lesions: If True, only load images that have lesion annotations
            crop_to_breast: If True, crop images to breast region (remove black background)
        """
        self.data_dir = data_dir
        self.target_size = target_size
        self.only_with_lesions = only_with_lesions
        self.crop_to_breast = crop_to_breast
        
        self.dicom_dir = os.path.join(data_dir, 'AllDICOMs')
        self.xml_dir = os.path.join(data_dir, 'AllXML')
        
        # Get all available samples
        self.samples = self._load_samples()
        print(f"Loaded {len(self.samples)} samples with lesions")
    
    def _load_samples(self) -> List[dict]:
        """Load all sample metadata"""
        samples = []
        
        # Get all XML files (these have annotations)
        xml_files = glob.glob(os.path.join(self.xml_dir, '*.xml'))
        
        for xml_path in xml_files:
            file_id = os.path.splitext(os.path.basename(xml_path))[0]
            
            # Find corresponding DICOM
            dicom_pattern = os.path.join(self.dicom_dir, f'*_{file_id}_*.dcm')
            dicom_files = glob.glob(dicom_pattern)
            
            if not dicom_files:
                # Try alternative pattern
                dicom_pattern = os.path.join(self.dicom_dir, f'*{file_id}*.dcm')
                dicom_files = glob.glob(dicom_pattern)
            
            if dicom_files:
                # Parse lesions
                lesions = parse_xml_annotations(xml_path)
                
                if self.only_with_lesions and len(lesions) == 0:
                    continue
                
                samples.append({
                    'file_id': file_id,
                    'dicom_path': dicom_files[0],
                    'xml_path': xml_path,
                    'lesions': lesions
                })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> MammogramSample:
        """Load a single sample"""
        sample_info = self.samples[idx]
        
        # Load DICOM image
        image = load_dicom_image(sample_info['dicom_path'])
        original_shape = image.shape
        
        # Extract breast region (crop out black background)
        if self.crop_to_breast:
            cropped_image, crop_bbox, breast_mask = extract_breast_region(image)
            crop_x_min, crop_y_min, crop_x_max, crop_y_max = crop_bbox
            cropped_shape = cropped_image.shape
        else:
            cropped_image = image
            crop_x_min, crop_y_min = 0, 0
            cropped_shape = original_shape
            breast_mask = np.ones_like(image, dtype=np.uint8) * 255
        
        # Scale factors for resizing
        scale_y = self.target_size[0] / cropped_shape[0]
        scale_x = self.target_size[1] / cropped_shape[1]
        
        # Resize image and mask
        image_resized = cv2.resize(cropped_image, (self.target_size[1], self.target_size[0]))
        mask_resized = cv2.resize(breast_mask, (self.target_size[1], self.target_size[0]))
        
        # Scale lesion coordinates (accounting for crop offset)
        scaled_lesions = []
        for lesion in sample_info['lesions']:
            # Adjust for crop offset first
            adjusted_points = lesion.points.copy()
            adjusted_points[:, 0] -= crop_x_min
            adjusted_points[:, 1] -= crop_y_min
            
            # Then scale for resize
            adjusted_points[:, 0] *= scale_x
            adjusted_points[:, 1] *= scale_y
            
            adjusted_center = (
                (lesion.center[0] - crop_x_min) * scale_x,
                (lesion.center[1] - crop_y_min) * scale_y
            )
            adjusted_bbox = (
                int((lesion.bbox[0] - crop_x_min) * scale_x),
                int((lesion.bbox[1] - crop_y_min) * scale_y),
                int((lesion.bbox[2] - crop_x_min) * scale_x),
                int((lesion.bbox[3] - crop_y_min) * scale_y)
            )
            
            # Only include lesions that are within the cropped region
            if (adjusted_center[0] >= 0 and adjusted_center[0] < self.target_size[1] and
                adjusted_center[1] >= 0 and adjusted_center[1] < self.target_size[0]):
                scaled_lesions.append(Lesion(
                    name=lesion.name,
                    points=adjusted_points,
                    center=adjusted_center,
                    bbox=adjusted_bbox
                ))
        
        return MammogramSample(
            file_id=sample_info['file_id'],
            image=image_resized,
            lesions=scaled_lesions,
            original_shape=original_shape,
            breast_mask=(mask_resized > 127).astype(np.uint8)
        )
    
    def get_random_sample(self) -> MammogramSample:
        """Get a random sample"""
        idx = np.random.randint(0, len(self))
        return self[idx]


if __name__ == '__main__':
    # Test the data loader
    # Update this path to your INbreast dataset location:
    data_dir = r"D:\RL inbreast\INbreast Release 1.0"
    dataset = INbreastDataset(data_dir, target_size=(512, 512), crop_to_breast=True)
    
    print(f"\nTotal samples: {len(dataset)}")
    
    # Load a sample
    sample = dataset[0]
    print(f"\nSample ID: {sample.file_id}")
    print(f"Image shape: {sample.image.shape}")
    print(f"Original shape: {sample.original_shape}")
    print(f"Breast mask shape: {sample.breast_mask.shape}")
    print(f"Breast coverage: {sample.breast_mask.sum() / sample.breast_mask.size * 100:.1f}%")
    print(f"Number of lesions: {len(sample.lesions)}")
    
    for i, lesion in enumerate(sample.lesions[:5]):  # Show first 5 only
        print(f"\n  Lesion {i+1}:")
        print(f"    Name: {lesion.name}")
        print(f"    Center: {lesion.center}")
        print(f"    Bbox: {lesion.bbox}")
        print(f"    Points: {len(lesion.points)}")

