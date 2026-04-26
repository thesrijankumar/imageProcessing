"""
================================================
Name: [Your Name]
Roll No: [Your Roll Number]
Course: Image Processing & Computer Vision
Unit: Object Representation and Feature Extraction
Assignment Title: Feature-Based Traffic Monitoring System
Date: [Current Date]
================================================
"""

import cv2
import numpy as np
import os
from matplotlib import pyplot as plt

# Create output directory
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

def load_image(image_path):
    """Load image and return RGB and grayscale versions."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, img_rgb, img_gray

def show_image_window(title, image, wait_key=True):
    """Display image in a popup window."""
    # Convert RGB to BGR for OpenCV display if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Check if it's RGB (matplotlib format) and convert to BGR
        if isinstance(image[0][0][0], np.uint8):
            display_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            display_img = image
    else:
        display_img = image
    
    cv2.imshow(title, display_img)
    if wait_key:
        cv2.waitKey(0)
        cv2.destroyWindow(title)

def task1_edge_detection(img_gray, image_name):
    """Task 1: Sobel and Canny edge detection."""
    print("\n=== Task 1: Edge Detection ===")
    
    # Sobel operator
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(np.clip(sobel_mag, 0, 255))
    
    # Canny edge detector
    canny = cv2.Canny(img_gray, 50, 150)
    
    # Save results
    cv2.imwrite(f"{output_dir}/{image_name}_sobel.jpg", sobel_mag)
    cv2.imwrite(f"{output_dir}/{image_name}_canny.jpg", canny)
    
    # Display results in popup windows
    print("\n📊 Displaying Edge Detection Results...")
    show_image_window(f"{image_name} - Original Grayscale", img_gray, wait_key=False)
    show_image_window(f"{image_name} - Sobel Edges", sobel_mag, wait_key=False)
    show_image_window(f"{image_name} - Canny Edges", canny, wait_key=False)
    
    # Visual comparison using matplotlib
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1), plt.imshow(img_gray, cmap='gray'), plt.title('Original Gray')
    plt.subplot(1, 3, 2), plt.imshow(sobel_mag, cmap='gray'), plt.title('Sobel')
    plt.subplot(1, 3, 3), plt.imshow(canny, cmap='gray'), plt.title('Canny')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{image_name}_edge_comparison.jpg")
    plt.show()  # This will show the matplotlib figure in a popup
    plt.close()
    
    print(f"✓ Sobel edges saved: {output_dir}/{image_name}_sobel.jpg")
    print(f"✓ Canny edges saved: {output_dir}/{image_name}_canny.jpg")
    print("✓ Edge comparison plot saved and displayed")
    
    return sobel_mag, canny

def task2_contour_analysis(img, img_gray, image_name):
    """Task 2: Contour detection, bounding boxes, area & perimeter."""
    print("\n=== Task 2: Object Representation ===")
    
    # Thresholding for better contour detection
    _, thresh = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_contours = img.copy()
    measurements = []
    
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        # Filter small noise
        if area < 500:
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_contours, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_contours, f"Obj{i}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        
        measurements.append({"index": i, "area": area, "perimeter": perimeter})
    
    # Save output
    cv2.imwrite(f"{output_dir}/{image_name}_contours.jpg", img_contours)
    
    print(f"✓ Total objects detected: {len(measurements)}")
    for m in measurements:
        print(f"  Object {m['index']}: Area = {m['area']:.2f} px², Perimeter = {m['perimeter']:.2f} px")
    
    # Display contour results
    print("\n📊 Displaying Contour Detection Results...")
    show_image_window(f"{image_name} - Binary Threshold", thresh, wait_key=False)
    show_image_window(f"{image_name} - Contours & Bounding Boxes", img_contours)
    
    print(f"✓ Contour visualization saved: {output_dir}/{image_name}_contours.jpg")
    
    return img_contours, measurements

def task3_feature_extraction(img, img_gray, image_name):
    """Task 3: ORB, SIFT, SURF feature extraction."""
    print("\n=== Task 3: Feature Extraction ===")
    
    # ORB
    orb = cv2.ORB_create(nfeatures=500)
    kp_orb, des_orb = orb.detectAndCompute(img_gray, None)
    img_orb = cv2.drawKeypoints(img_gray, kp_orb, None, color=(0,255,0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    # SIFT
    sift = cv2.SIFT_create()
    kp_sift, des_sift = sift.detectAndCompute(img_gray, None)
    img_sift = cv2.drawKeypoints(img_gray, kp_sift, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    # SURF (if available, OpenCV contrib needed)
    try:
        surf = cv2.xfeatures2d.SURF_create(400)
        kp_surf, des_surf = surf.detectAndCompute(img_gray, None)
        img_surf = cv2.drawKeypoints(img_gray, kp_surf, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        surf_available = True
    except:
        print("⚠️ SURF not available (requires opencv-contrib-python). Skipping SURF.")
        img_surf = np.zeros_like(img_gray)
        surf_available = False
    
    # Save results
    cv2.imwrite(f"{output_dir}/{image_name}_orb.jpg", img_orb)
    cv2.imwrite(f"{output_dir}/{image_name}_sift.jpg", img_sift)
    if surf_available:
        cv2.imwrite(f"{output_dir}/{image_name}_surf.jpg", img_surf)
    
    print(f"✓ ORB keypoints: {len(kp_orb)}")
    print(f"✓ SIFT keypoints: {len(kp_sift)}")
    if surf_available:
        print(f"✓ SURF keypoints: {len(kp_surf)}")
    
    # Display feature extraction results
    print("\n📊 Displaying Feature Extraction Results...")
    show_image_window(f"{image_name} - ORB Features", img_orb, wait_key=False)
    show_image_window(f"{image_name} - SIFT Features", img_sift, wait_key=False)
    if surf_available:
        show_image_window(f"{image_name} - SURF Features", img_surf, wait_key=False)
    
    # Visual comparison using matplotlib
    cols = 3 if surf_available else 2
    plt.figure(figsize=(cols*5, 5))
    plt.subplot(1, cols, 1), plt.imshow(img_orb), plt.title(f'ORB ({len(kp_orb)} keypoints)')
    plt.subplot(1, cols, 2), plt.imshow(img_sift), plt.title(f'SIFT ({len(kp_sift)} keypoints)')
    if surf_available:
        plt.subplot(1, cols, 3), plt.imshow(img_surf), plt.title(f'SURF ({len(kp_surf)} keypoints)')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{image_name}_feature_comparison.jpg")
    plt.show()  # Show matplotlib figure
    plt.close()
    
    print(f"✓ Feature comparison plot saved: {output_dir}/{image_name}_feature_comparison.jpg")
    
    return len(kp_orb), len(kp_sift), len(kp_surf) if surf_available else 0

def task4_analysis(image_names):
    """Task 4: Comparative analysis."""
    print("\n=== Task 4: Comparative Analysis ===")
    print("\n--- Edge Detectors Comparison ---")
    print("Sobel: Gradient-based, sensitive to noise, good for direction information.")
    print("Canny: Multi-stage (smoothing, gradient, non-max suppression, hysteresis).")
    print("       Produces cleaner, thin edges. Better for traffic monitoring.")
    
    print("\n--- Feature Extractors Comparison ---")
    print("ORB  : Fast, rotation invariant, binary descriptor. Good for real-time.")
    print("SIFT : Scale & rotation invariant, robust but slower. Best for matching.")
    print("SURF : Faster than SIFT, but patented. Good for traffic scene analysis.")
    
    print("\n--- How Features Help in Traffic Monitoring ---")
    print("1. Vehicle Detection: Edges + contours localize vehicles.")
    print("2. Speed Estimation: Track keypoints across frames.")
    print("3. Lane Detection: Edge orientation filters lane markings.")
    print("4. Pedestrian Detection: Contour shapes + HOG-like features.")
    print("5. Traffic Density: Count vehicles via contour areas.")
    
    print("\n✓ Analysis complete.")

def process_image(image_path):
    """Process a single traffic image through all tasks."""
    print("\n" + "="*60)
    print(f"Processing: {os.path.basename(image_path)}")
    print("="*60)
    
    img, img_rgb, img_gray = load_image(image_path)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Display original image first
    print("\n📸 Original Image:")
    show_image_window(f"{base_name} - Original Image", img_rgb, wait_key=False)
    cv2.waitKey(1000)  # Show original for 1 second
    
    task1_edge_detection(img_gray, base_name)
    task2_contour_analysis(img, img_gray, base_name)
    task3_feature_extraction(img, img_gray, base_name)
    
    print(f"\n✅ Completed: {base_name}")
    print("\n⚠️ Press any key in the last opened window to continue to next image...")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("TRAFFIC MONITORING SYSTEM - FEATURE BASED ANALYSIS")
    print("="*60)
    
    # Update these paths with your actual traffic images
    traffic_images = [
        "images/intersection.jpg",
        "images/Highways.jpg",
        "images/pedestrian.png"
    ]
    
    # Check which images exist
    existing_images = [img for img in traffic_images if os.path.exists(img)]
    
    if not existing_images:
        print("\n❌ ERROR: No traffic images found!")
        print(f"Please check the paths in 'traffic_images' list:")
        for img in traffic_images:
            print(f"  - {img}")
        print("\nMake sure your images are in the correct location.")
        exit(1)
    
    print(f"\n✅ Found {len(existing_images)} image(s) to process:")
    for img in existing_images:
        print(f"  - {img}")
    
    print("\n⚠️ Note: Pop-up windows will appear. Press any key to close each window and continue.")
    
    # Process each image
    for img_path in existing_images:
        try:
            process_image(img_path)
        except Exception as e:
            print(f"❌ Error processing {img_path}: {e}")
    
    # Final analysis
    task4_analysis([os.path.basename(p) for p in existing_images])
    
    # Close all windows at the end
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print(f"Outputs saved in '{output_dir}/' folder")
    print("="*60)