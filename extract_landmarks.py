import sys
# Mock tensorflow to avoid ImportError from protobuf conflicts in MediaPipe 0.10.14
sys.modules['tensorflow'] = None

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from PIL import Image
from tqdm import tqdm
from data_loader import augment_image


# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def normalize_landmarks(landmarks):
    """
    Normalizes 21 3D landmarks according to the capstone specification:
    1. Subtract wrist coordinates (landmark 0) from all other landmarks.
    2. Scale by the distance between wrist (landmark 0) and middle fingertip (landmark 12).
    
    Args:
        landmarks: MediaPipe normalized landmarks object
        
    Returns:
        flat_coords: 63-dimensional flattened numpy array
    """
    # Extract coordinates
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
    
    # 1. Translate wrist (landmark 0) to origin (0, 0, 0)
    wrist = coords[0]
    translated = coords - wrist
    
    # 2. Scale by the Euclidean distance between wrist and middle fingertip (landmark 12)
    # Since wrist is now at (0, 0, 0), this distance is simply the norm of landmark 12's coordinate.
    fingertip = translated[12]
    distance = np.linalg.norm(fingertip)
    
    if distance == 0:
        # Avoid division by zero in case of tracking anomaly
        distance = 1e-6
        
    normalized = translated / distance
    
    # Flatten to a 63-dimensional vector (21 landmarks * 3 coordinates)
    return normalized.flatten()

def process_dataframe(df):
    """
    Iterates through images in a DataFrame, extracts hand landmarks using MediaPipe,
    normalizes them, and filters out failed detections.
    """
    features = []
    labels = []
    failed_count = 0
    total_count = len(df)
    
    print(f"Extracting landmarks for {total_count} images...")
    
    for idx, row in enumerate(tqdm(df.to_dict('records'))):
        try:
            # 1. Load image (handle augmentation on-the-fly for train set)
            img_path = row['path']
            if row.get('is_augmented', False):
                # Load and apply jitter/rotation
                img_rgb = augment_image(img_path)
            else:
                img_rgb = np.array(Image.open(img_path).convert("RGB"))
            
            # 2. Process image with MediaPipe
            results = hands.process(img_rgb)
            
            # 3. Extract landmarks if hand is detected
            if results.multi_hand_landmarks:
                # We extract landmarks from the first detected hand
                hand_lms = results.multi_hand_landmarks[0]
                norm_feat = normalize_landmarks(hand_lms)
                features.append(norm_feat)
                labels.append(row['label'])
            else:
                failed_count += 1
                
        except Exception as e:
            failed_count += 1
            
    failure_rate = (failed_count / total_count) * 100 if total_count > 0 else 0
    print(f"Extraction complete: {total_count - failed_count}/{total_count} succeeded. "
          f"{failed_count} failed detection ({failure_rate:.2f}% failure rate).")
          
    return np.array(features), np.array(labels), failure_rate

def generate_negative_samples(count, dim=63, label="no_hand"):
    """
    Generates synthetic random negative samples representing the 'no hand' / background class.
    We create vectors containing zero coordinates or minor uniform noise.
    """
    # We can model this by putting all 0s or small random offsets close to 0
    features = np.random.uniform(-0.01, 0.01, size=(count, dim))
    labels = np.array([label] * count)
    return features, labels

def run_extraction_pipeline(train_df, val_df, test_df, output_path='landmarks_dataset.npz'):
    """
    Main pipeline for extracting and saving train/val/test landmarks.
    Also injects 'no_hand' class samples.
    """
    print("\n=== Phase 1: Extracting landmarks for Train Split ===")
    X_train, y_train, train_fail = process_dataframe(train_df)
    
    print("\n=== Phase 2: Extracting landmarks for Val Split ===")
    X_val, y_val, val_fail = process_dataframe(val_df)
    
    print("\n=== Phase 3: Extracting landmarks for Test Split ===")
    X_test, y_test, test_fail = process_dataframe(test_df)
    
    # Determine the feature dimension dynamically
    feat_dim = X_train.shape[1]
    
    # Generate and append negative samples (no_hand class) to all splits (70/15/15 ratio)
    print("\n=== Phase 4: Appending 'no_hand' background class samples ===")
    num_neg_train = 350
    num_neg_val = 75
    num_neg_test = 75
    
    X_neg_train, y_neg_train = generate_negative_samples(num_neg_train, dim=feat_dim)
    X_neg_val, y_neg_val = generate_negative_samples(num_neg_val, dim=feat_dim)
    X_neg_test, y_neg_test = generate_negative_samples(num_neg_test, dim=feat_dim)
    
    X_train = np.vstack([X_train, X_neg_train])
    y_train = np.concatenate([y_train, y_neg_train])
    
    X_val = np.vstack([X_val, X_neg_val])
    y_val = np.concatenate([y_val, y_neg_val])
    
    X_test = np.vstack([X_test, X_neg_test])
    y_test = np.concatenate([y_test, y_neg_test])
    
    # Save datasets
    np.savez(
        output_path,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )
    print(f"\nSaved landmarks dataset to {output_path}")
    print(f"  Train shape: {X_train.shape}, Labels shape: {y_train.shape}")
    print(f"  Val shape:   {X_val.shape}, Labels shape: {y_val.shape}")
    print(f"  Test shape:  {X_test.shape}, Labels shape: {y_test.shape}")
    
    # Return average failure rate
    avg_fail = (train_fail + val_fail + test_fail) / 3
    return avg_fail
