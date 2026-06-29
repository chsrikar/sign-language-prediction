import os
import sys
import glob
import kagglehub
import pandas as pd
from PIL import Image

def explore_dataset():
    print("Downloading dataset using kagglehub...")
    try:
        path = kagglehub.dataset_download("grassknoted/asl-alphabet")
        print(f"Dataset downloaded to: {path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

    # Walk the downloaded path
    print("\n--- Exploring Directory Structure ---")
    all_items = os.listdir(path)
    print(f"Contents of download directory: {all_items}")

    # Check if there are CSV files or directories
    csv_files = glob.glob(os.path.join(path, "**/*.csv"), recursive=True)
    image_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif")
    
    # We will look for subdirectories and count files in them
    subdirs = [d for d in all_items if os.path.isdir(os.path.join(path, d))]
    
    if len(csv_files) > 0 and len(subdirs) == 0:
        print(f"Detected CSV format. Found CSV files: {csv_files}")
        for csv_file in csv_files:
            print(f"\nAnalyzing CSV file: {os.path.basename(csv_file)}")
            try:
                df = pd.read_csv(csv_file, nrows=5)
                print(f"Columns: {list(df.columns)}")
                print(f"Shape: {df.shape} (total size not fully loaded, showing first 5 rows)")
                print(df.head())
            except Exception as e:
                print(f"Error reading CSV: {e}")
    else:
        print("Detected folder/image structure.")
        # Walk subdirectories
        print("\nSubdirectories and image counts:")
        class_counts = {}
        sample_images = []
        
        for root, dirs, files in os.walk(path):
            # Check if this directory contains images
            images = [f for f in files if f.lower().endswith(image_extensions)]
            if images:
                rel_path = os.path.relpath(root, path)
                class_counts[rel_path] = len(images)
                # Keep a sample image for dimension check
                sample_images.append(os.path.join(root, images[0]))
        
        if class_counts:
            print(f"Found {len(class_counts)} classes/folders:")
            for class_name, count in sorted(class_counts.items()):
                print(f"  - {class_name}: {count} images")
            
            print("\nSampling some images for dimensions and formats:")
            for img_path in sample_images[:5]:
                try:
                    with Image.open(img_path) as img:
                        print(f"  Image: {os.path.basename(img_path)} in folder {os.path.dirname(img_path).split(os.sep)[-1]}")
                        print(f"    Format: {img.format}, Mode: {img.mode}, Size: {img.size}")
                except Exception as e:
                    print(f"    Error reading sample image {img_path}: {e}")
        else:
            print("No classes/subfolders with images found. Let's list everything recursively:")
            for root, dirs, files in os.walk(path):
                print(f"Dir: {root}")
                print(f"  Subdirs: {dirs}")
                print(f"  Files (first 10): {files[:10]}")

if __name__ == "__main__":
    explore_dataset()
