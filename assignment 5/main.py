"""
================================================================================
STUDENT NAME: [Your Name]
ROLL NO: [Your Roll Number]
COURSE: Image Processing & Computer Vision
ASSIGNMENT TITLE: Designing an End-to-End Intelligent Image Processing System
DATE: [Current Date]
================================================================================

INTELLIGENT IMAGE ENHANCEMENT & ANALYSIS SYSTEM
================================================
This system provides an end-to-end image processing pipeline that:
1. Acquires images from disk or webcam
2. Enhances and restores degraded images
3. Segments important regions using thresholding
4. Extracts features and detects objects
5. Evaluates performance using objective metrics

Use Case: Surveillance systems, medical imaging, document digitization
"""

# ============================================================================
# IMPORTS
# ============================================================================
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# TASK 1: PROJECT SETUP & SYSTEM OVERVIEW
# ============================================================================

def print_welcome_message():
    """Display system welcome message and overview"""
    print("=" * 70)
    print("   INTELLIGENT IMAGE ENHANCEMENT & ANALYSIS SYSTEM")
    print("=" * 70)
    print("\nSYSTEM OVERVIEW:")
    print("-" * 50)
    print("This system performs end-to-end image processing including:")
    print("  • Image Acquisition (Disk/Webcam)")
    print("  • Preprocessing & Enhancement")
    print("  • Noise Restoration")
    print("  • Image Segmentation")
    print("  • Morphological Processing")
    print("  • Feature Extraction")
    print("  • Performance Evaluation")
    print("-" * 50)
    print(f"System initialized: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")

def create_output_folders():
    """Create necessary output directories"""
    folders = ['outputs', 'outputs/images', 'outputs/metrics']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    print("[✓] Output folders created successfully")

# ============================================================================
# TASK 2: IMAGE ACQUISITION & PREPROCESSING
# ============================================================================

def load_image_from_disk(image_path):
    """Load image from disk"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    return image

def capture_from_webcam():
    """Capture image using webcam"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")
    
    print("\n[INFO] Press 'Spacebar' to capture image or 'ESC' to cancel")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('Webcam - Press SPACE to capture', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # Spacebar
            image = frame
            break
        elif key == 27:  # ESC
            cap.release()
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Capture cancelled by user")
    
    cap.release()
    cv2.destroyAllWindows()
    return image

def preprocess_image(image, target_size=(512, 512)):
    """Resize and convert to grayscale"""
    # Resize image
    resized = cv2.resize(image, target_size)
    
    # Convert to grayscale
    if len(resized.shape) == 3:
        grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = resized
    
    return resized, grayscale

# ============================================================================
# TASK 3: IMAGE ENHANCEMENT & RESTORATION
# ============================================================================

def add_noise(image, noise_type='gaussian'):
    """Add noise to simulate degradation"""
    noisy = image.copy()
    
    if noise_type == 'gaussian':
        # Gaussian noise
        mean = 0
        sigma = 25
        gaussian = np.random.normal(mean, sigma, image.shape)
        noisy = np.clip(image + gaussian, 0, 255).astype(np.uint8)
        
    elif noise_type == 'salt_pepper':
        # Salt and pepper noise
        salt_prob = 0.02
        pepper_prob = 0.02
        total_pixels = image.size
        
        # Salt (white)
        num_salt = int(total_pixels * salt_prob)
        coords = [np.random.randint(0, i-1, num_salt) for i in image.shape]
        noisy[coords[0], coords[1]] = 255
        
        # Pepper (black)
        num_pepper = int(total_pixels * pepper_prob)
        coords = [np.random.randint(0, i-1, num_pepper) for i in image.shape]
        noisy[coords[0], coords[1]] = 0
        
    elif noise_type == 'both':
        noisy = add_noise(image, 'gaussian')
        noisy = add_noise(noisy, 'salt_pepper')
    
    return noisy

def apply_restoration(noisy_image):
    """Apply restoration filters"""
    # Mean filter
    mean_filtered = cv2.blur(noisy_image, (5, 5))
    
    # Median filter (good for salt-pepper noise)
    median_filtered = cv2.medianBlur(noisy_image, 5)
    
    # Gaussian filter
    gaussian_filtered = cv2.GaussianBlur(noisy_image, (5, 5), 1.5)
    
    return {
        'mean': mean_filtered,
        'median': median_filtered,
        'gaussian': gaussian_filtered
    }

def enhance_contrast(image, method='clahe'):
    """Apply contrast enhancement"""
    if method == 'histogram_equalization':
        enhanced = cv2.equalizeHist(image)
    elif method == 'clahe':
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
    else:
        enhanced = image
    
    return enhanced

# ============================================================================
# TASK 4: IMAGE SEGMENTATION & MORPHOLOGICAL PROCESSING
# ============================================================================

def segment_image(image):
    """Apply thresholding segmentation"""
    # Global thresholding
    _, global_thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    
    # Otsu's thresholding
    _, otsu_thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Adaptive thresholding (additional)
    adaptive_thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 2)
    
    return {
        'global': global_thresh,
        'otsu': otsu_thresh,
        'adaptive': adaptive_thresh
    }

def apply_morphology(binary_image):
    """Apply morphological operations"""
    kernel = np.ones((5, 5), np.uint8)
    
    # Erosion
    eroded = cv2.erode(binary_image, kernel, iterations=1)
    
    # Dilation
    dilated = cv2.dilate(binary_image, kernel, iterations=1)
    
    # Opening (erosion then dilation) - removes small objects
    opening = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
    
    # Closing (dilation then erosion) - fills small holes
    closing = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
    
    return {
        'eroded': eroded,
        'dilated': dilated,
        'opening': opening,
        'closing': closing
    }

# ============================================================================
# TASK 5: OBJECT REPRESENTATION & FEATURE EXTRACTION
# ============================================================================

def detect_edges(image):
    """Apply edge detection operators"""
    # Sobel operator
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    
    # Canny edge detector
    canny = cv2.Canny(image, 50, 150)
    
    return {
        'sobel': sobel,
        'canny': canny
    }

def extract_contours_and_bbox(edge_image, original_color_image):
    """Extract contours and draw bounding boxes"""
    contours, _ = cv2.findContours(edge_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create copy for drawing
    bbox_image = original_color_image.copy()
    
    # Filter contours by area and draw bounding boxes
    min_area = 500
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    
    for contour in valid_contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(bbox_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(bbox_image, f'Area: {int(cv2.contourArea(contour))}', 
                   (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    return bbox_image, valid_contours

def extract_orb_features(image):
    """Extract ORB features (keypoints and descriptors)"""
    orb = cv2.ORB_create(nfeatures=100)
    keypoints, descriptors = orb.detectAndCompute(image, None)
    
    # Draw keypoints
    keypoint_image = cv2.drawKeypoints(image, keypoints, None, 
                                       color=(0, 255, 0),
                                       flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    return keypoint_image, keypoints, descriptors

# ============================================================================
# TASK 6: PERFORMANCE EVALUATION
# ============================================================================

def compute_metrics(original, processed):
    """Compute image quality metrics"""
    # Ensure same dimensions
    if original.shape != processed.shape:
        processed = cv2.resize(processed, (original.shape[1], original.shape[0]))
    
    # MSE
    mse = mean_squared_error(original, processed)
    
    # PSNR
    psnr = peak_signal_noise_ratio(original, processed, data_range=255)
    
    # SSIM
    ssim = structural_similarity(original, processed, data_range=255)
    
    return {
        'MSE': mse,
        'PSNR': psnr,
        'SSIM': ssim
    }

def print_evaluation_metrics(original, enhanced, restored):
    """Print and save evaluation metrics"""
    print("\n" + "=" * 70)
    print("PERFORMANCE EVALUATION METRICS")
    print("=" * 70)
    
    # Compare original vs enhanced
    metrics_enhanced = compute_metrics(original, enhanced)
    print("\n[1] ORIGINAL vs ENHANCED Image:")
    print("-" * 40)
    for metric, value in metrics_enhanced.items():
        print(f"   {metric}: {value:.4f}")
    
    # Compare original vs restored
    metrics_restored = compute_metrics(original, restored)
    print("\n[2] ORIGINAL vs RESTORED Image:")
    print("-" * 40)
    for metric, value in metrics_restored.items():
        print(f"   {metric}: {value:.4f}")
    
    # Interpretation
    print("\n[3] INTERPRETATION:")
    print("-" * 40)
    if metrics_enhanced['PSNR'] > 30:
        print("   ✓ High PSNR - Excellent enhancement quality")
    elif metrics_enhanced['PSNR'] > 20:
        print("   • Moderate PSNR - Acceptable enhancement")
    else:
        print("   ✗ Low PSNR - Enhancement needs improvement")
    
    if metrics_enhanced['SSIM'] > 0.9:
        print("   ✓ High SSIM - Excellent structural similarity")
    elif metrics_enhanced['SSIM'] > 0.7:
        print("   • Moderate SSIM - Good structural preservation")
    else:
        print("   ✗ Low SSIM - Significant structural changes")
    
    return metrics_enhanced, metrics_restored

# ============================================================================
# TASK 7: FINAL VISUALIZATION & ANALYSIS
# ============================================================================

def display_pipeline(images_dict, save_path=None):
    """Display all major stages in a single figure"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    fig.suptitle('Intelligent Image Enhancement & Analysis Pipeline', fontsize=16, fontweight='bold')
    
    # Define images to display
    stages = [
        ('Original Image', images_dict.get('original', None)),
        ('Noisy Image', images_dict.get('noisy', None)),
        ('Restored Image', images_dict.get('restored', None)),
        ('Enhanced Image', images_dict.get('enhanced', None)),
        ('Segmented (Otsu)', images_dict.get('segmented', None)),
        ('Edge Detection', images_dict.get('edges', None)),
        ('Contours & BBox', images_dict.get('bbox', None)),
        ('ORB Features', images_dict.get('features', None))
    ]
    
    for idx, (title, img) in enumerate(stages):
        row, col = idx // 4, idx % 4
        if img is not None:
            if len(img.shape) == 2:
                axes[row, col].imshow(img, cmap='gray')
            else:
                axes[row, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis('off')
        else:
            axes[row, col].set_title(f'{title}\n(Not Available)', fontsize=10)
            axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n[✓] Pipeline visualization saved to {save_path}")
    
    plt.show()

def print_conclusion(metrics_enhanced, metrics_restored):
    """Print system performance conclusion"""
    print("\n" + "=" * 70)
    print("SYSTEM PERFORMANCE CONCLUSION")
    print("=" * 70)
    
    conclusion_points = []
    
    # Enhancement analysis
    if metrics_enhanced['PSNR'] > 30 and metrics_enhanced['SSIM'] > 0.85:
        conclusion_points.append("✓ EXCELLENT: Image enhancement significantly improved visual quality")
    elif metrics_enhanced['PSNR'] > 20 and metrics_enhanced['SSIM'] > 0.7:
        conclusion_points.append("• GOOD: Image enhancement successfully improved contrast and clarity")
    else:
        conclusion_points.append("✗ MODERATE: Enhancement shows limited improvement")
    
    # Restoration analysis
    if metrics_restored['PSNR'] > 28 and metrics_restored['SSIM'] > 0.8:
        conclusion_points.append("✓ EXCELLENT: Noise restoration effectively removed degradation")
    elif metrics_restored['PSNR'] > 18 and metrics_restored['SSIM'] > 0.6:
        conclusion_points.append("• GOOD: Noise reduction successfully restored image quality")
    else:
        conclusion_points.append("✗ MODERATE: Restoration partially reduced noise")
    
    # Overall assessment
    conclusion_points.append("\nOVERALL ASSESSMENT:")
    avg_psnr = (metrics_enhanced['PSNR'] + metrics_restored['PSNR']) / 2
    avg_ssim = (metrics_enhanced['SSIM'] + metrics_restored['SSIM']) / 2
    
    if avg_psnr > 28 and avg_ssim > 0.8:
        conclusion_points.append("   🏆 The system demonstrates ROBUST performance suitable for")
        conclusion_points.append("      real-world applications like surveillance and medical imaging.")
    elif avg_psnr > 20 and avg_ssim > 0.65:
        conclusion_points.append("   ✓ The system shows ACCEPTABLE performance with room for")
        conclusion_points.append("      optimization in high-noise scenarios.")
    else:
        conclusion_points.append("   ⚠ The system requires further optimization for")
        conclusion_points.append("      production-level deployment.")
    
    for point in conclusion_points:
        print(point)
    
    print("\n" + "=" * 70)

# ============================================================================
# MAIN PIPELINE FUNCTION
# ============================================================================

def run_image_processing_pipeline(image_source='disk', image_path=None):
    """
    Main pipeline orchestrating all tasks
    
    Parameters:
    - image_source: 'disk' or 'webcam'
    - image_path: path to image file (if source='disk')
    """
    
    # Create output folders
    create_output_folders()
    
    # Generate timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # ========== TASK 1: Welcome Message ==========
    print_welcome_message()
    
    # ========== TASK 2: Image Acquisition & Preprocessing ==========
    print("\n[STEP 1] Image Acquisition & Preprocessing")
    print("-" * 50)
    
    try:
        if image_source == 'disk' and image_path:
            original_color = load_image_from_disk(image_path)
            print(f"[✓] Image loaded from disk: {image_path}")
        elif image_source == 'webcam':
            original_color = capture_from_webcam()
            print("[✓] Image captured from webcam")
        else:
            # Default: use sample image
            print("[INFO] No image specified. Creating sample image...")
            original_color = np.ones((512, 512, 3), dtype=np.uint8) * 128
            cv2.rectangle(original_color, (100, 100), (412, 412), (255, 255, 255), -1)
            cv2.circle(original_color, (256, 256), 100, (128, 128, 128), -1)
    except Exception as e:
        print(f"[ERROR] Image acquisition failed: {e}")
        return
    
    # Preprocess
    resized_color, grayscale = preprocess_image(original_color)
    print(f"[✓] Image preprocessed: Size={resized_color.shape}, Type={grayscale.dtype}")
    
    # ========== TASK 3: Enhancement & Restoration ==========
    print("\n[STEP 2] Image Enhancement & Restoration")
    print("-" * 50)
    
    # Add noise
    noisy = add_noise(grayscale, noise_type='both')
    print("[✓] Added Gaussian + Salt-Pepper noise")
    
    # Apply restoration
    restored_dict = apply_restoration(noisy)
    restored = restored_dict['median']  # Best for mixed noise
    print("[✓] Applied restoration filters (Median filter selected)")
    
    # Apply contrast enhancement
    enhanced = enhance_contrast(restored, method='clahe')
    print("[✓] Applied CLAHE contrast enhancement")
    
    # ========== TASK 4: Segmentation & Morphology ==========
    print("\n[STEP 3] Image Segmentation & Morphological Processing")
    print("-" * 50)
    
    # Segment image
    segmented_dict = segment_image(enhanced)
    segmented = segmented_dict['otsu']
    print("[✓] Applied Otsu's thresholding segmentation")
    
    # Apply morphology
    morphology_dict = apply_morphology(segmented)
    morphed = morphology_dict['closing']
    print("[✓] Applied morphological closing to refine boundaries")
    
    # ========== TASK 5: Feature Extraction ==========
    print("\n[STEP 4] Object Representation & Feature Extraction")
    print("-" * 50)
    
    # Edge detection
    edges_dict = detect_edges(enhanced)
    edges = edges_dict['canny']
    print("[✓] Applied Canny edge detection")
    
    # Contours and bounding boxes
    bbox_image, contours = extract_contours_and_bbox(edges, resized_color)
    print(f"[✓] Extracted {len(contours)} valid contours with bounding boxes")
    
    # ORB features
    features_image, keypoints, descriptors = extract_orb_features(enhanced)
    print(f"[✓] Extracted {len(keypoints)} ORB keypoints")
    
    # ========== TASK 6: Performance Evaluation ==========
    print("\n[STEP 5] Performance Evaluation")
    print("-" * 50)
    
    metrics_enhanced, metrics_restored = print_evaluation_metrics(grayscale, enhanced, restored)
    
    # Save metrics to file
    metrics_file = f'outputs/metrics/metrics_{timestamp}.txt'
    with open(metrics_file, 'w') as f:
        f.write(f"Image Processing Metrics - {datetime.now()}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Original vs Enhanced - MSE: {metrics_enhanced['MSE']:.4f}, ")
        f.write(f"PSNR: {metrics_enhanced['PSNR']:.4f}, SSIM: {metrics_enhanced['SSIM']:.4f}\n")
        f.write(f"Original vs Restored - MSE: {metrics_restored['MSE']:.4f}, ")
        f.write(f"PSNR: {metrics_restored['PSNR']:.4f}, SSIM: {metrics_restored['SSIM']:.4f}\n")
    print(f"[✓] Metrics saved to {metrics_file}")
    
    # ========== TASK 7: Final Visualization ==========
    print("\n[STEP 6] Generating Final Visualization")
    print("-" * 50)
    
    # Prepare images for display
    display_dict = {
        'original': grayscale,
        'noisy': noisy,
        'restored': restored,
        'enhanced': enhanced,
        'segmented': segmented,
        'edges': edges,
        'bbox': bbox_image,
        'features': features_image
    }
    
    # Save pipeline visualization
    save_path = f'outputs/images/pipeline_{timestamp}.png'
    display_pipeline(display_dict, save_path)
    
    # Save individual outputs
    cv2.imwrite(f'outputs/images/original_{timestamp}.png', grayscale)
    cv2.imwrite(f'outputs/images/enhanced_{timestamp}.png', enhanced)
    cv2.imwrite(f'outputs/images/segmented_{timestamp}.png', segmented)
    cv2.imwrite(f'outputs/images/features_{timestamp}.png', features_image)
    print(f"[✓] Individual outputs saved to outputs/images/")
    
    # Print conclusion
    print_conclusion(metrics_enhanced, metrics_restored)
    
    return {
        'metrics_enhanced': metrics_enhanced,
        'metrics_restored': metrics_restored,
        'output_paths': save_path
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("              INTELLIGENT IMAGE PROCESSING SYSTEM")
    print("=" * 70)
    
    # User input for image source
    print("\nSelect image source:")
    print("1. Load from disk")
    print("2. Capture from webcam")
    print("3. Use sample image (for testing)")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == '1':
        image_path = input("Enter image path: ").strip()
        run_image_processing_pipeline(image_source='disk', image_path=image_path)
    elif choice == '2':
        run_image_processing_pipeline(image_source='webcam')
    else:
        print("\n[INFO] Running with sample image...")
        run_image_processing_pipeline(image_source='disk', image_path=None)
    
    print("\n" + "=" * 70)
    print("                 PROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 70)