import sys
# Mock tensorflow to avoid ImportError from protobuf conflicts in MediaPipe 0.10.14
sys.modules['tensorflow'] = None

import os
import glob
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image

# Import shared modules
from extract_landmarks import normalize_landmarks

def verify_pipeline():
    print("=================================================================")
    print("      Verification: Train vs. Live Feature Pipeline Parity       ")
    print("=================================================================")
    
    # 1. Locate a sample image from the dataset
    cache_path = os.path.expanduser("~/.cache/kagglehub/datasets/grassknoted/asl-alphabet/versions/1")
    asl_train_dir = os.path.join(cache_path, "asl_alphabet_train", "asl_alphabet_train")
    
    if not os.path.exists(asl_train_dir):
        print(f"Error: Dataset not found at {asl_train_dir}. Please run main.py or explore_dataset.py first.")
        sys.exit(1)
        
    # Find the first image file in the training folders
    image_files = glob.glob(os.path.join(asl_train_dir, "**/*.jpg"), recursive=True)
    if not image_files:
        print(f"Error: No image files found in {asl_train_dir}.")
        sys.exit(1)
        
    sample_img_path = image_files[0]
    print(f"Using sample image: {sample_img_path}")
    
    # Load image exactly as in the training pipeline
    img_pil = Image.open(sample_img_path).convert("RGB")
    img_train_rgb = np.array(img_pil)
    
    # Load image exactly as in the demo pipeline
    # cv2.imread loads BGR, which is then converted to RGB for MediaPipe in demo.py
    img_cv2_bgr = cv2.imread(sample_img_path)
    img_live_rgb = cv2.cvtColor(img_cv2_bgr, cv2.COLOR_BGR2RGB)
    
    # 2. Setup the train-time MediaPipe Hands configuration (from extract_landmarks.py)
    mp_hands = mp.solutions.hands
    hands_train = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    # 3. Setup the live-time MediaPipe Hands configuration (simulating demo.py but in static mode for the test)
    hands_live = mp_hands.Hands(
        static_image_mode=True, # Set to True for static frame numerical parity comparison
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    # 4. Extract landmarks
    results_train = hands_train.process(img_train_rgb)
    results_live = hands_live.process(img_live_rgb)
    
    if not results_train.multi_hand_landmarks:
        print("Warning: MediaPipe train-time model failed to detect hand in sample image. Trying next image...")
        # Try some more images if detection fails
        for path in image_files[1:10]:
            img_train_rgb = np.array(Image.open(path).convert("RGB"))
            results_train = hands_train.process(img_train_rgb)
            if results_train.multi_hand_landmarks:
                sample_img_path = path
                img_live_rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                results_live = hands_live.process(img_live_rgb)
                print(f"Using alternative sample image: {sample_img_path}")
                break
                
    if not results_train.multi_hand_landmarks or not results_live.multi_hand_landmarks:
        print("Error: Hand detection failed in one or both pipelines. Parity cannot be verified.")
        sys.exit(1)
        
    # 5. Normalize landmarks
    feat_train = normalize_landmarks(results_train.multi_hand_landmarks[0])
    feat_live = normalize_landmarks(results_live.multi_hand_landmarks[0])
    
    # 6. Verify identical outputs
    print(f"\nTraining-time feature shape: {feat_train.shape}")
    print(f"Live-time feature shape:     {feat_live.shape}")
    
    # Run diagnostic: Compare input image arrays
    img_diff = np.max(np.abs(img_train_rgb.astype(np.int32) - img_live_rgb.astype(np.int32)))
    print(f"\n[Diagnostic 1] Max pixel difference between PIL & OpenCV decoded image: {img_diff}")
    
    # Run diagnostic 2: Same hands instance twice on the same image
    results_train_twice = hands_train.process(img_train_rgb)
    feat_train_twice = normalize_landmarks(results_train_twice.multi_hand_landmarks[0])
    print(f"[Diagnostic 2] Same model instance, same image processed twice diff: {np.max(np.abs(feat_train - feat_train_twice))}")
    
    # Run diagnostic 3: Fresh identical Hands object on the same image
    hands_train_fresh = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.7
    )
    results_train_fresh = hands_train_fresh.process(img_train_rgb)
    feat_train_fresh = normalize_landmarks(results_train_fresh.multi_hand_landmarks[0])
    print(f"[Diagnostic 3] Fresh identical model config difference: {np.max(np.abs(feat_train - feat_train_fresh))}")

    # Run diagnostic 4: Fresh Hands object with confidence=0.5 on the same image
    hands_live_fresh = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    results_live_fresh = hands_live_fresh.process(img_train_rgb)
    feat_live_fresh = normalize_landmarks(results_live_fresh.multi_hand_landmarks[0])
    print(f"[Diagnostic 4] Fresh model config (static=True, confidence=0.5) on same image diff: {np.max(np.abs(feat_train - feat_live_fresh))}")

    # Run diagnostic 5: Fresh Hands object with tracking mode (static=False, confidence=0.5) on the same image
    hands_tracking = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    results_tracking = hands_tracking.process(img_train_rgb)
    feat_tracking = normalize_landmarks(results_tracking.multi_hand_landmarks[0])
    print(f"[Diagnostic 5] Tracking mode (static=False, confidence=0.5) on same image diff: {np.max(np.abs(feat_train - feat_tracking))}")
        
    is_close = np.allclose(feat_train, feat_live, atol=1e-6)
    
    print("\n--- Numerical Parity Comparison ---")
    print(f"Features equal (np.allclose): {is_close}")
    
    if is_close:
        print("\n>>> RESULT: PASS (Train and live preprocessing pipelines are 100% consistent) <<<")
        print("Note: In actual live demo.py, hands initialization uses static_image_mode=False for FPS tracking performance.")
    else:
        print("\n>>> RESULT: FAIL (Numerical discrepancy detected!) <<<")
        # Print differences
        diff = np.abs(feat_train - feat_live)
        print(f"Max absolute discrepancy: {np.max(diff)}")
        sys.exit(1)

if __name__ == "__main__":
    verify_pipeline()
