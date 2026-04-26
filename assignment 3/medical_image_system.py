"""
================================================================================
Medical Image Compression & Segmentation System
================================================================================
Name: Himanshi Sharma
Roll No: 2301010428
Course: Image Processing & Computer Vision
Unit: Medical Image Analysis
Assignment Title: Compression and Segmentation of Medical Images using Python
Date: 6-04-2026

Description:
This program implements lossless compression (Run Length Encoding) and 
segmentation techniques (Global & Otsu thresholding) for medical images,
followed by morphological operations to refine segmentation results.
================================================================================
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from datetime import datetime

class MedicalImageProcessor:
    """
    A comprehensive class for medical image compression and segmentation.
    """
    
    def __init__(self, image_path, output_dir="outputs"):
        """
        Initialize the processor with an image path.
        
        Args:
            image_path: Path to the medical image (X-ray, MRI, or CT)
            output_dir: Directory to save output images
        """
        self.image_path = image_path
        self.output_dir = output_dir
        self.original_image = None
        self.compressed_data = None
        self.compression_ratio = 0
        self.storage_savings = 0
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"[INFO] Created output directory: {output_dir}")
    
    def load_image(self):
        """
        Load and preprocess the grayscale medical image.
        """
        print(f"\n[STEP 1] Loading medical image: {self.image_path}")
        
        # Load image in grayscale
        self.original_image = cv2.imread(self.image_path, cv2.IMREAD_GRAYSCALE)
        
        if self.original_image is None:
            raise ValueError(f"Could not load image from {self.image_path}")
        
        print(f"[SUCCESS] Image loaded successfully!")
        print(f"         Dimensions: {self.original_image.shape}")
        print(f"         Data type: {self.original_image.dtype}")
        print(f"         Pixel range: [{self.original_image.min()}, {self.original_image.max()}]")
        
        return self.original_image
    
    # ==================== TASK 1: IMAGE COMPRESSION ====================
    
    def run_length_encode(self):
        """
        Implement Run Length Encoding (RLE) for lossless compression.
        
        Returns:
            encoded_data: List of (pixel_value, count) tuples
        """
        print("\n[STEP 2] Performing Run Length Encoding (RLE) compression...")
        
        # Flatten the 2D image to 1D array
        flat_image = self.original_image.flatten()
        
        # Perform RLE
        encoded_data = []
        current_value = flat_image[0]
        count = 1
        
        for pixel in flat_image[1:]:
            if pixel == current_value:
                count += 1
            else:
                encoded_data.append((current_value, count))
                current_value = pixel
                count = 1
        
        # Add the last run
        encoded_data.append((current_value, count))
        
        self.compressed_data = encoded_data
        
        # Calculate compression metrics
        original_size = len(flat_image) * 8  # 8 bits per pixel
        compressed_size = len(encoded_data) * (8 + 16)  # 8 bits for value, 16 bits for count
        
        self.compression_ratio = original_size / compressed_size
        self.storage_savings = (1 - compressed_size / original_size) * 100
        
        print(f"[COMPRESSION RESULTS]")
        print(f"  Original size: {original_size} bits")
        print(f"  Compressed size: {compressed_size} bits")
        print(f"  Compression Ratio: {self.compression_ratio:.2f}:1")
        print(f"  Storage Savings: {self.storage_savings:.2f}%")
        
        return encoded_data
    
    def run_length_decode(self, encoded_data, shape):
        """
        Decode RLE compressed data back to original image.
        
        Args:
            encoded_data: RLE encoded data
            shape: Original image shape
            
        Returns:
            Decoded image array
        """
        decoded_pixels = []
        
        for value, count in encoded_data:
            decoded_pixels.extend([value] * count)
        
        decoded_array = np.array(decoded_pixels, dtype=np.uint8)
        return decoded_array.reshape(shape)
    
    # ==================== TASK 2: IMAGE SEGMENTATION ====================
    
    def global_threshold_segmentation(self, threshold_value=None):
        """
        Apply global thresholding for image segmentation.
        
        Args:
            threshold_value: Manual threshold value (if None, uses 127)
            
        Returns:
            Binary segmented image
        """
        print("\n[STEP 3] Applying Global Thresholding...")
        
        if threshold_value is None:
            threshold_value = 127
        
        _, binary_image = cv2.threshold(self.original_image, threshold_value, 255, cv2.THRESH_BINARY)
        
        print(f"[INFO] Global threshold applied with value: {threshold_value}")
        print(f"      Foreground pixels: {np.sum(binary_image == 255)}")
        print(f"      Background pixels: {np.sum(binary_image == 0)}")
        
        return binary_image
    
    def otsu_threshold_segmentation(self):
        """
        Apply Otsu's thresholding method for automatic segmentation.
        
        Returns:
            Binary segmented image and optimal threshold value
        """
        print("\n[STEP 4] Applying Otsu's Thresholding...")
        
        # Apply Otsu's thresholding
        threshold_value, binary_image = cv2.threshold(
            self.original_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        print(f"[INFO] Otsu's optimal threshold: {threshold_value}")
        print(f"      Foreground pixels: {np.sum(binary_image == 255)}")
        print(f"      Background pixels: {np.sum(binary_image == 0)}")
        
        return binary_image, threshold_value
    
    # ==================== TASK 3: MORPHOLOGICAL PROCESSING ====================
    
    def apply_morphological_operations(self, binary_image, kernel_size=3):
        """
        Apply dilation and erosion to refine segmentation.
        
        Args:
            binary_image: Binary segmented image
            kernel_size: Size of structuring element
            
        Returns:
            Dictionary with eroded, dilated, and refined images
        """
        print("\n[STEP 5] Applying Morphological Operations...")
        
        # Create structuring element
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Apply erosion
        eroded = cv2.erode(binary_image, kernel, iterations=1)
        
        # Apply dilation
        dilated = cv2.dilate(binary_image, kernel, iterations=1)
        
        # Refine: Opening (erosion followed by dilation) to remove noise
        opening = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
        
        # Refine: Closing (dilation followed by erosion) to fill holes
        refined = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        
        print(f"[INFO] Morphological operations completed:")
        print(f"      - Erosion: Removes small protrusions")
        print(f"      - Dilation: Expands foreground regions")
        print(f"      - Opening: Removes small noise")
        print(f"      - Closing: Fills small holes")
        
        return {
            'eroded': eroded,
            'dilated': dilated,
            'opening': opening,
            'refined': refined
        }
    
    # ==================== TASK 4: ANALYSIS AND VISUALIZATION ====================
    
    def analyze_regions_of_interest(self, binary_image, original_image):
        """
        Analyze and extract regions of interest from segmented image.
        
        Args:
            binary_image: Segmented binary image
            original_image: Original grayscale image
            
        Returns:
            Dictionary containing region analysis results
        """
        print("\n[STEP 6] Analyzing Regions of Interest (ROI)...")
        
        # Find contours
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Calculate region properties
        regions = []
        total_area = 0
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 50:  # Filter out tiny noise regions
                total_area += area
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'id': i + 1,
                    'area': area,
                    'bbox': (x, y, w, h),
                    'perimeter': cv2.arcLength(contour, True)
                })
        
        # Calculate clinical metrics
        image_area = original_image.shape[0] * original_image.shape[1]
        roi_percentage = (total_area / image_area) * 100
        
        print(f"[ROI ANALYSIS RESULTS]")
        print(f"  Number of regions detected: {len(regions)}")
        print(f"  Total ROI area: {total_area:.0f} pixels")
        print(f"  ROI percentage: {roi_percentage:.2f}% of image")
        print(f"  Clinical relevance: {'Large region detected - Potential pathology' if roi_percentage > 10 else 'Normal anatomical structures'}")
        
        for region in regions[:5]:  # Show first 5 regions
            print(f"  Region {region['id']}: Area={region['area']:.0f} px, BBox={region['bbox']}")
        
        return regions
    
    def visualize_results(self, global_seg, otsu_seg, morph_results):
        """
        Create comprehensive visualization of all results.
        """
        print("\n[STEP 7] Generating visualization...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        # Original image
        axes[0, 0].imshow(self.original_image, cmap='gray')
        axes[0, 0].set_title('Original Medical Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Reconstructed image from RLE (to verify compression)
        reconstructed = self.run_length_decode(self.compressed_data, self.original_image.shape)
        axes[0, 1].imshow(reconstructed, cmap='gray')
        axes[0, 1].set_title(f'RLE Reconstructed\n(CR: {self.compression_ratio:.2f}:1)', fontsize=12)
        axes[0, 1].axis('off')
        
        # Global thresholding
        axes[0, 2].imshow(global_seg, cmap='gray')
        axes[0, 2].set_title('Global Thresholding\n(Manual: 127)', fontsize=12)
        axes[0, 2].axis('off')
        
        # Otsu thresholding
        axes[0, 3].imshow(otsu_seg, cmap='gray')
        axes[0, 3].set_title("Otsu's Thresholding\n(Automatic)", fontsize=12)
        axes[0, 3].axis('off')
        
        # Erosion result
        axes[1, 0].imshow(morph_results['eroded'], cmap='gray')
        axes[1, 0].set_title('Morphological Erosion', fontsize=12)
        axes[1, 0].axis('off')
        
        # Dilation result
        axes[1, 1].imshow(morph_results['dilated'], cmap='gray')
        axes[1, 1].set_title('Morphological Dilation', fontsize=12)
        axes[1, 1].axis('off')
        
        # Refined segmentation (Closing)
        axes[1, 2].imshow(morph_results['refined'], cmap='gray')
        axes[1, 2].set_title('Refined Segmentation\n(Closing Operation)', fontsize=12)
        axes[1, 2].axis('off')
        
        # Overlay segmentation on original
        overlay = cv2.addWeighted(self.original_image, 0.7, 
                                  morph_results['refined'].astype(np.uint8), 0.3, 0)
        axes[1, 3].imshow(overlay, cmap='gray')
        axes[1, 3].set_title('Segmentation Overlay\n(ROI highlighted)', fontsize=12)
        axes[1, 3].axis('off')
        
        plt.suptitle(f'Medical Image Analysis Results\nImage: {os.path.basename(self.image_path)}', 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(self.output_dir, f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Results saved to: {output_path}")
        
        plt.show()
        
    def save_all_outputs(self, global_seg, otsu_seg, morph_results):
        """
        Save all output images to the outputs directory.
        """
        print("\n[STEP 8] Saving output images...")
        
        # Save original
        cv2.imwrite(os.path.join(self.output_dir, "1_original.png"), self.original_image)
        
        # Save segmentation results
        cv2.imwrite(os.path.join(self.output_dir, "2_global_threshold.png"), global_seg)
        cv2.imwrite(os.path.join(self.output_dir, "3_otsu_threshold.png"), otsu_seg)
        
        # Save morphological results
        cv2.imwrite(os.path.join(self.output_dir, "4_eroded.png"), morph_results['eroded'])
        cv2.imwrite(os.path.join(self.output_dir, "5_dilated.png"), morph_results['dilated'])
        cv2.imwrite(os.path.join(self.output_dir, "6_refined_segmentation.png"), morph_results['refined'])
        
        print(f"[SUCCESS] All outputs saved to '{self.output_dir}/' directory")
    
    def print_clinical_interpretation(self, global_seg, otsu_seg, morph_results):
        """
        Provide clinical interpretation of the segmentation results.
        """
        print("\n" + "="*70)
        print("CLINICAL INTERPRETATION AND RELEVANCE")
        print("="*70)
        
        # Compare segmentation methods
        global_foreground = np.sum(global_seg == 255)
        otsu_foreground = np.sum(otsu_seg == 255)
        refined_foreground = np.sum(morph_results['refined'] == 255)
        
        print("\n[COMPARISON OF SEGMENTATION METHODS]")
        print(f"  Global Thresholding: {global_foreground} foreground pixels")
        print(f"  Otsu's Thresholding: {otsu_foreground} foreground pixels")
        print(f"  Refined (Morphology): {refined_foreground} foreground pixels")
        
        print("\n[CLINICAL RELEVANCE]")
        print("  • This system assists radiologists in identifying regions of interest")
        print("  • Compression reduces storage costs for medical archives (PACS)")
        print("  • Automatic segmentation helps in:")
        print("    - Tumor detection and volume measurement")
        print("    - Bone fracture identification")
        print("    - Organ boundary delineation")
        print("    - Treatment planning and follow-up assessments")
        
        print("\n[RECOMMENDATIONS]")
        if refined_foreground > otsu_foreground:
            print("  ✓ Morphological refinement increased region detection")
        else:
            print("  ✓ Original Otsu segmentation was adequate")
        
        print("  ✓ Lossless RLE compression preserves diagnostic information")
        print("  ✓ System suitable for telemedicine and PACS integration")
        print("="*70)
    
    def run_complete_pipeline(self):
        """
        Execute the complete medical image processing pipeline.
        """
        print("\n" + "="*70)
        print("MEDICAL IMAGE COMPRESSION & SEGMENTATION SYSTEM")
        print("="*70)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Load image
        self.load_image()
        
        # Task 1: Compression
        self.run_length_encode()
        
        # Task 2: Segmentation
        global_segmentation = self.global_threshold_segmentation(127)
        otsu_segmentation, otsu_thresh = self.otsu_threshold_segmentation()
        
        # Task 3: Morphological Processing (using Otsu's result as it's better)
        morphological_results = self.apply_morphological_operations(otsu_segmentation)
        
        # Task 4: Analysis
        regions = self.analyze_regions_of_interest(morphological_results['refined'], 
                                                    self.original_image)
        
        # Visualization and saving
        self.visualize_results(global_segmentation, otsu_segmentation, morphological_results)
        self.save_all_outputs(global_segmentation, otsu_segmentation, morphological_results)
        
        # Clinical interpretation
        self.print_clinical_interpretation(global_segmentation, otsu_segmentation, 
                                          morphological_results)
        
        print(f"\n[SUCCESS] Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)


# ==================== MAIN EXECUTION ====================

def main():
    """
    Main function to run the medical image processing system.
    Supports multiple medical image formats and provides sample runs.
    """
    
    print("\n" + "="*70)
    print("WELCOME TO MEDICAL IMAGE PROCESSING SYSTEM")
    print("="*70)
    print("\nThis system performs:")
    print("  1. Lossless Compression using Run Length Encoding (RLE)")
    print("  2. Image Segmentation (Global & Otsu thresholding)")
    print("  3. Morphological Operations (Erosion & Dilation)")
    print("  4. Clinical Analysis and Visualization")
    
    # ========== SAMPLE RUN 1: X-RAY IMAGE ==========
    print("\n" + "-"*70)
    print("SAMPLE RUN 1: Processing X-RAY Image")
    print("-"*70)
    
    # Replace with your actual X-ray image path
    xray_path = "sample_images/xray.jpeg"  # Update this path
    
    if os.path.exists(xray_path):
        processor1 = MedicalImageProcessor(xray_path, "outputs/xray_results")
        processor1.run_complete_pipeline()
    else:
        print(f"[WARNING] X-ray image not found at: {xray_path}")
        print("Please update the image path with your actual medical images.")
    
    # ========== SAMPLE RUN 2: MRI IMAGE ==========
    print("\n" + "-"*70)
    print("SAMPLE RUN 2: Processing MRI Image")
    print("-"*70)
    
    mri_path = "sample_images/mri.jpg"  # Update this path
    
    if os.path.exists(mri_path):
        processor2 = MedicalImageProcessor(mri_path, "outputs/mri_results")
        processor2.run_complete_pipeline()
    else:
        print(f"[WARNING] MRI image not found at: {mri_path}")
    
    # ========== SAMPLE RUN 3: CT IMAGE ==========
    print("\n" + "-"*70)
    print("SAMPLE RUN 3: Processing CT Image")
    print("-"*70)
    
    ct_path = "sample_images/ct.png"  # Update this path
    
    if os.path.exists(ct_path):
        processor3 = MedicalImageProcessor(ct_path, "outputs/ct_results")
        processor3.run_complete_pipeline()
    else:
        print(f"[WARNING] CT image not found at: {ct_path}")
        print("\n[TIP] You can download sample medical images from:")
        print("  - Kaggle: Chest X-Ray Images")
        print("  - The Cancer Imaging Archive (TCIA)")
        print("  - OpenNeuro")
    
    # ========== PROCESS A SINGLE IMAGE IF AVAILABLE ==========
    # Uncomment and modify to process a single image

    # single_image_path = "sample_images/1.jpeg"
    # if os.path.exists(single_image_path):
    #     processor = MedicalImageProcessor(single_image_path, "outputs")
    #     processor.run_complete_pipeline()
    
    print("\n" + "="*70)
    print("PROGRAM COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nCheck the 'outputs' directory for all generated images and results.")
    print("Thank you for using Medical Image Processing System!")


if __name__ == "__main__":
    main()