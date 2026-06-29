# Sign Language to Speech Converter (Phase 1)

This project implements a complete, modular, real-time Sign Language to Speech Converter using hand landmark tracking and machine learning. It is built as part of a 3rd-year Computer Science capstone project.

## Project Structure

- `explore_dataset.py`: Utility script to download the dataset using `kagglehub` and inspect its directory structure, counts, formats, and sample dimensions.
- `data_loader.py`: Handles directory scanning, format detection, class mapping (with motion gesture warning flags), stratified dataset splits, and data augmentation.
- `extract_landmarks.py`: Uses MediaPipe Hands to detect and extract 21 3D hand landmarks, normalizes them, and saves the vectors to an archive.
- `models.py`: Defines the PyTorch Neural Network architecture (Linear 63 -> 128 -> ReLU -> Dropout(0.3) -> Linear 128 -> 64 -> ReLU -> Linear 64 -> num_classes).
- `train.py`: Trains three models for comparison: SVM (RBF kernel), Random Forest, and the PyTorch Neural Network. Generates comparison tables, loss curves, confusion matrices, and exports the best model.
- `speech_engine.py`: A non-blocking asynchronous TTS synthesis wrapper around `pyttsx3` running in a dedicated background thread.
- `demo.py`: Real-time OpenCV webcam application running hand tracking, predicting gestures, smoothing output with a temporal window, and speaking words aloud on pauses.
- `requirements.txt`: Python dependencies.

---

## Preprocessing & Mathematical Normalization

To ensure that the model is invariant to:
1. **Hand position** relative to the frame (translation invariant)
2. **Hand size** and **distance** from the camera (scale invariant)

We apply the following normalization on the 21 3D coordinates $(x_i, y_i, z_i)$ returned by MediaPipe:

### 1. Translation Normalization
We subtract the coordinates of the wrist landmark (landmark 0) from all 21 landmarks. This shifts the coordinate origin to the wrist, making the feature vector translation invariant:
$$P'_i = P_i - P_0 \quad \text{for } i \in [0, 20]$$
After this step, the wrist coordinate $P'_0$ becomes $(0, 0, 0)$.

### 2. Scale Normalization
We calculate the Euclidean distance $d$ between the wrist ($P'_0$) and the middle fingertip ($P'_{12}$):
$$d = \| P'_{12} - P'_0 \|_2 = \sqrt{x'_{12}^2 + y'_{12}^2 + z'_{12}^2}$$
We scale all landmarks by dividing them by this distance:
$$P''_i = \frac{P'_i}{d} \quad \text{for } i \in [0, 20]$$
This normalizes the hand size to a constant scale. Finally, the $21 \times 3$ matrix is flattened to a $63$-dimensional 1D array.

---

## Background Class (`no_hand`)
To prevent the model from hallucinating letters when no hand is present, the pipeline generates synthetic negative landmark vectors (filled with zeroes and minor Gaussian noise) labeled as `no_hand`. 
In the webcam demo:
- If MediaPipe fails to detect a hand in a frame, OR
- If the model predicts the `no_hand` class,
the system treats it as "no hand detected" and stops adding characters to the typing buffer.

---

## How to Run

### Step 1: Install Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

### Step 2: Explore the Dataset
Run the exploration script to download the dataset and display its structure:
```bash
python explore_dataset.py
```
This will print the format (Folders vs CSV) and show details about the classes.

### Step 3: Run Training Pipeline
The training pipeline requires a helper script to tie everything together. We can run it in a script (e.g. `main.py` or write a command) that does:
1. Scans data and creates stratified splits.
2. Extracts hand landmarks using MediaPipe and saves to `landmarks_dataset.npz`.
3. Trains SVM, RF, and PyTorch NN on the extracted features.
4. Saves evaluation metrics, confusion matrix, loss curves, and exports the best-performing model.

Create and run the pipeline runner (see below).

### Step 4: Run the Live Demo
Start the real-time webcam demo:
```bash
python demo.py
```
#### Live Demo Control Keys:
- **`c` or `C`**: Clears the current word-in-progress and sentence history.
- **`q` or `Q`**: Quits the webcam loop and stops the speech engine cleanly.
- **Hold Sign**: Hold a gesture stable for 15 consecutive frames (~0.5 seconds at 30 FPS) to lock the character in.
- **Pause**: Remove your hand from the frame for more than 1.5 seconds to trigger Text-to-Speech (TTS) readout of the typed word and append it to the sentence.
