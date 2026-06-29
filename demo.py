import sys
# Mock tensorflow to avoid ImportError from protobuf conflicts in MediaPipe 0.10.14
sys.modules['tensorflow'] = None

import os
import cv2
import time
import pickle
import numpy as np
import torch
import mediapipe as mp


from models import SignLanguageNN
from extract_landmarks import normalize_landmarks
from speech_engine import SpeechEngine

def load_best_model():
    """
    Loads the best performing model based on metadata files.
    Returns:
        model: Loaded model (PyTorch nn.Module or scikit-learn estimator)
        model_type (str): 'pytorch', 'svm', or 'rf'
        class_names (list): List of class names mapping indexes to labels
    """
    if not os.path.exists('model_type.txt') or not os.path.exists('class_names.npy'):
        raise FileNotFoundError("Model assets missing. Run train.py first to train and export the model.")
        
    with open('model_type.txt', 'r') as f:
        model_type = f.read().strip()
        
    class_names = np.load('class_names.npy', allow_pickle=True).tolist()
    num_classes = len(class_names)
    
    if model_type == 'pytorch':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SignLanguageNN(num_classes=num_classes)
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        model.to(device)
        model.eval()
        print(f"Loaded PyTorch NN model on device: {device}")
    elif model_type in ['svm', 'rf']:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print(f"Loaded scikit-learn {model_type.upper()} model.")
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    return model, model_type, class_names

def run_live_demo():
    # 1. Initialize speech engine
    speech_engine = SpeechEngine()
    
    # 2. Load model
    try:
        model, model_type, class_names = load_best_model()
    except Exception as e:
        print(f"Error loading model: {e}")
        speech_engine.close()
        return

    # 3. Setup MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # 4. Setup Video Capture
    print("Initializing Webcam...")
    
    # Try default backend first
    cap = cv2.VideoCapture(0)
    
    # Warm up camera / verify frame grabbing
    warmed = False
    print("Warming up camera...")
    for _ in range(20):
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                warmed = True
                break
        time.sleep(0.1)
        
    if not warmed:
        print("Camera failed to warm up on default backend. Retrying with DirectShow (CAP_DSHOW)...")
        cap.release()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        for _ in range(20):
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    warmed = True
                    break
            time.sleep(0.1)

    if not cap.isOpened() or not warmed:
        print("Error: Could not open webcam or grab frames. Ensure a camera is connected and not in use by another program.")
        speech_engine.close()
        return

    # Set frame dimensions for responsiveness
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # State variables for smoothing and text generation
    current_prediction = "None"
    stable_prediction = "None"
    confidence = 0.0
    
    # Confidence threshold: only lock in predictions above this probability
    CONFIDENCE_THRESHOLD = 0.75
    
    # Buffer and smoothing states
    consecutive_frames = 0
    last_raw_prediction = None
    last_confirmed_letter = None
    last_append_time = 0
    
    word_buffer = ""
    sentence_history = []
    
    # Word finalization state
    last_hand_detected_time = time.time()
    word_finalized = True # start as true since buffer is empty
    
    # Average FPS counter states
    fps_start_time = time.time()
    fps_counter = 0
    fps_text = "FPS: 0"

    print("\nLive demo started! Instructions:")
    print("  - Keep a hand in front of the camera to predict gestures.")
    print("  - Hold a sign for 15 frames (~0.5s) to lock it in.")
    print("  - Remove your hand for > 1.5 seconds to speak the word and append it.")
    print("  - Press 'c' on your keyboard to clear buffers/sentence.")
    print("  - Press 'q' on your keyboard to quit.")

    # We allow up to 10 consecutive frame read failures in the loop before breaking.
    consecutive_failures = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            consecutive_failures += 1
            if consecutive_failures > 10:
                print("Failed to grab webcam frame repeatedly. Exiting.")
                break
            time.sleep(0.01)
            continue
        consecutive_failures = 0


        # NOTE: Do NOT flip the frame here. The model was trained on unflipped
        # images (Sign Language MNIST). We process the raw camera frame so that
        # MediaPipe landmarks and the hand crop match the training orientation.
        # The frame is flipped later for mirror-view display only.
        h, w, c = frame.shape
        
        # Convert UNFLIPPED frame to RGB for MediaPipe
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        hand_present = False
        raw_prediction = "None"
        confidence = 0.0
        
        if results.multi_hand_landmarks:
            hand_present = True
            # Draw hand skeleton overlay
            mp_draw.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            
            # Extract features for prediction
            try:
                norm_feat = normalize_landmarks(results.multi_hand_landmarks[0])
                
                if norm_feat is not None:
                    # Perform model prediction
                    if model_type == 'pytorch':
                        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        feat_tensor = torch.tensor(norm_feat, dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            out = model(feat_tensor)
                            probs = torch.softmax(out, dim=1)
                            conf_val, pred_idx = torch.max(probs, 1)
                            confidence = conf_val.item()
                            if confidence >= CONFIDENCE_THRESHOLD:
                                raw_prediction = class_names[pred_idx.item()]
                            else:
                                raw_prediction = "?"
                    else: # svm or rf
                        pred_idx = model.predict(norm_feat.reshape(1, -1))[0]
                        # Get confidence score if available
                        if hasattr(model, 'predict_proba'):
                            proba = model.predict_proba(norm_feat.reshape(1, -1))[0]
                            confidence = float(np.max(proba))
                        else:
                            confidence = 1.0  # fallback if proba unavailable
                        if confidence >= CONFIDENCE_THRESHOLD:
                            raw_prediction = class_names[pred_idx]
                        else:
                            raw_prediction = "?"
                else:
                    raw_prediction = "None"
            except Exception as e:
                # print(f"Prediction error: {e}")
                raw_prediction = "None"
                
        # If 'no_hand' is predicted, treat it as no hand present
        if raw_prediction == "no_hand":
            hand_present = False
            raw_prediction = "None"

        # --- Temporal Smoothing Logic ---
        if hand_present and raw_prediction != "None":
            # Reset finalization flag since we see a hand again
            word_finalized = False
            last_hand_detected_time = time.time()
            
            # Check if current prediction matches previous raw prediction
            if raw_prediction == last_raw_prediction:
                consecutive_frames += 1
            else:
                last_raw_prediction = raw_prediction
                consecutive_frames = 1
                
            # If stable for 15 frames, confirm the prediction
            if consecutive_frames >= 15 and raw_prediction != "?":
                stable_prediction = raw_prediction
                # Avoid typing duplicates if the hand is static
                if stable_prediction != last_confirmed_letter:
                    # Debounce: require at least 0.5s between appending different letters
                    # to prevent rapid oscillation (e.g. PQPQPQ) from flooding the buffer
                    if time.time() - last_append_time > 0.5:
                        word_buffer += stable_prediction
                        last_confirmed_letter = stable_prediction
                        last_append_time = time.time()
                        print(f"[Word Buffer] Appended: '{stable_prediction}' -> Current Word: '{word_buffer}'")
        else:
            # No hand present
            last_raw_prediction = None
            consecutive_frames = 0
            # Reset confirmed letter so we can type the same character consecutively after brief pause
            last_confirmed_letter = None 
            stable_prediction = "None"
            
            # --- 1.5 Second Pause Trigger for Word Finalization ---
            if not word_finalized:
                pause_duration = time.time() - last_hand_detected_time
                if pause_duration > 1.5:
                    if word_buffer and word_buffer.strip():
                        print(f"[Word Finalization] Pause detected for {pause_duration:.1f}s.")
                        # Speak word asynchronously
                        speech_engine.speak(word_buffer)
                        sentence_history.append(word_buffer)
                        word_buffer = ""
                    word_finalized = True

        # Calculate FPS
        fps_counter += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            fps = fps_counter / elapsed
            fps_text = f"FPS: {fps:.1f}"
            fps_counter = 0
            fps_start_time = time.time()

        # Flip for mirror-view display ONLY (after all processing is done on the raw frame)
        frame = cv2.flip(frame, 1)

        # --- UI Overlay Display ---
        # Dark panel background for metrics
        cv2.rectangle(frame, (0, 0), (640, 110), (20, 20, 20), -1)
        
        # Display instant gesture and stable confirmed gesture
        conf_str = f" ({confidence:.0%})" if hand_present and raw_prediction != "None" else ""
        cv2.putText(frame, f"Raw Pred: {raw_prediction}{conf_str}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Stable Pred: {stable_prediction}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Progress: {min(100, int((consecutive_frames/15)*100))}%", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Display buffers on screen
        cv2.putText(frame, f"Word: {word_buffer}", (320, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        sentence_str = " ".join(sentence_history[-3:]) # show last 3 words
        cv2.putText(frame, f"Sent: {sentence_str}", (320, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        
        # Draw status bars / FPS
        cv2.putText(frame, fps_text, (530, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        
        # Add visual guide
        cv2.putText(frame, "Keys: [C] Clear | [Q] Quit", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show frame
        cv2.imshow("Sign Language to Speech Converter - Capstone Phase 1", frame)
        
        # Key handlers
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') or key == ord('C'):
            print("[Buffer Action] Clearing word buffer and sentence history.")
            word_buffer = ""
            sentence_history = []
            word_finalized = True
        elif key == ord('q') or key == ord('Q'):
            print("Exiting live demo...")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    speech_engine.close()

if __name__ == "__main__":
    run_live_demo()
