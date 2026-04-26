"""
Sample runs demonstrating the system with different image types
Run this after setting up the main pipeline
"""

import cv2
import numpy as np
import os
import sys

# Add the current directory to path to ensure imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the pipeline function from main
from main import run_image_processing_pipeline

def create_test_images():
    """Create test images for different scenarios"""
    
    # Create test_images directory if it doesn't exist
    os.makedirs('test_images', exist_ok=True)
    
    # Test 1: Document image (simulated)
    doc_image = np.ones((512, 512, 3), dtype=np.uint8) * 255
    cv2.putText(doc_image, "Sample Document", (150, 250), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.rectangle(doc_image, (100, 300), (412, 350), (0, 0, 0), -1)
    cv2.imwrite("test_images/test_document.png", doc_image)
    
    # Test 2: Medical-style image (simulated)
    medical_img = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(medical_img, (256, 256), 100, 200, -1)
    cv2.circle(medical_img, (256, 256), 50, 255, -1)
    cv2.imwrite("test_images/test_medical.png", medical_img)
    
    # Test 3: Traffic-style image (simulated)
    traffic_img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.rectangle(traffic_img, (200, 350), (312, 450), (200, 200, 200), -1)
    cv2.circle(traffic_img, (256, 150), 40, (100, 100, 100), -1)
    cv2.imwrite("test_images/test_traffic.png", traffic_img)
    
    print("Test images created in 'test_images/' folder:")
    print("  - test_document.png (document digitization scenario)")
    print("  - test_medical.png (medical imaging scenario)")
    print("  - test_traffic.png (traffic monitoring scenario)")
    
    return {
        'document': 'test_images/test_document.png',
        'medical': 'test_images/test_medical.png',
        'traffic': 'test_images/test_traffic.png'
    }

def run_sample_scenarios():
    """Run the pipeline for all three test scenarios"""
    print("=" * 60)
    print("SAMPLE RUNS FOR DIFFERENT SCENARIOS")
    print("=" * 60)
    
    # Create test images
    test_images = create_test_images()
    
    # Run for each scenario
    scenarios = [
        ("Document Image (Digitization Scenario)", test_images['document']),
        ("Medical Image (Medical Imaging Scenario)", test_images['medical']),
        ("Traffic Image (Traffic Monitoring Scenario)", test_images['traffic'])
    ]
    
    results = []
    
    for idx, (name, path) in enumerate(scenarios, 1):
        print(f"\n\n{'='*60}")
        print(f"SAMPLE RUN {idx}: {name}")
        print(f"{'='*60}")
        
        try:
            result = run_image_processing_pipeline(image_source='disk', image_path=path)
            results.append({'scenario': name, 'result': result})
            print(f"\n✓ Sample Run {idx} completed successfully!")
        except Exception as e:
            print(f"\n✗ Sample Run {idx} failed: {e}")
        
        if idx < len(scenarios):
            input("\nPress Enter to continue to next scenario...")
    
    # Summary
    print("\n\n" + "=" * 60)
    print("SAMPLE RUNS SUMMARY")
    print("=" * 60)
    print(f"Total scenarios tested: {len(results)}")
    print("All outputs saved in 'outputs/' folder")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("INTELLIGENT IMAGE SYSTEM - SAMPLE RUNS")
    print("=" * 60)
    print("\nThis script will run the image processing pipeline on")
    print("three different test scenarios:")
    print("  1. Document Image (Digitization)")
    print("  2. Medical Image (Medical Imaging)")
    print("  3. Traffic Image (Traffic Monitoring)")
    print("\nPress Ctrl+C at any time to stop.\n")
    
    input("Press Enter to start sample runs...")
    
    run_sample_scenarios()
    
    print("\n" + "=" * 60)
    print("ALL SAMPLE RUNS COMPLETED!")
    print("Check the 'outputs/' folder for results.")
    print("=" * 60)