import sys
# Mock tensorflow to avoid ImportError from protobuf conflicts in MediaPipe 0.10.14
sys.modules['tensorflow'] = None

import os
import kagglehub
from data_loader import detect_and_load_dataset, map_classes, prepare_splits, check_and_augment_data
from extract_landmarks import run_extraction_pipeline
from train import train_and_evaluate


def main():
    print("=================================================================")
    print("      Sign Language to Speech Converter - Pipeline Runner       ")
    print("=================================================================")
    
    # 1. Download dataset using kagglehub
    print("\n[Step 1] Downloading / locating dataset...")
    try:
        dataset_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
        print(f"Dataset path: {dataset_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # 2. Detect dataset format and load paths
    print("\n[Step 2] Scanning dataset and loading image metadata...")
    format_type, raw_data, classes = detect_and_load_dataset(dataset_path, max_images_per_class=400)
    print(f"Detected format: {format_type}")
    print(f"Total samples found in raw dataset: {len(raw_data)}")
    print(f"Unique classes: {len(classes)}")

    # 3. Class mapping
    print("\n[Step 3] Mapping classes and applying exclusion rules...")
    mapped_data = map_classes(raw_data, classes)

    # 4. Stratified splits
    print("\n[Step 4] Creating stratified Train/Val/Test (70/15/15) splits...")
    train_df, val_df, test_df = prepare_splits(mapped_data)

    # 5. Check and apply augmentation (if class size < 200)
    print("\n[Step 5] Checking if class sizes require data augmentation...")
    augmented_train_df = check_and_augment_data(train_df, min_images_per_class=200)

    # 6. Extract landmarks and compile features
    print("\n[Step 6] Extracting MediaPipe hand landmarks and saving features...")
    features_output_path = 'landmarks_dataset.npz'
    avg_failure = run_extraction_pipeline(
        augmented_train_df, val_df, test_df, 
        output_path=features_output_path
    )
    print(f"Landmark extraction finished. Average MediaPipe failure rate: {avg_failure:.2f}%")

    # 7. Train and evaluate models
    print("\n[Step 7] Training models (SVM, Random Forest, PyTorch NN) and generating reports...")
    train_and_evaluate()
    
    print("\n=================================================================")
    print("             Pipeline Execution Completed Successfully           ")
    print("=================================================================")

if __name__ == "__main__":
    main()
