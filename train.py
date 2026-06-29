import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from models import SignLanguageNN, save_pytorch_model

def load_data(filepath='landmarks_dataset.npz'):
    """Loads landmark features and labels from the saved .npz file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file '{filepath}' not found. Run extract_landmarks first.")
        
    data = np.load(filepath, allow_pickle=True)
    return (
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        data['X_test'], data['y_test']
    )

def evaluate_sklearn_model(model, X_test, y_test, class_names):
    """Evaluates a scikit-learn model, measuring inference latency and classification metrics."""
    # Measure latency over 100 sample inferences
    latencies = []
    for i in range(min(100, len(X_test))):
        sample = X_test[i].reshape(1, -1)
        t0 = time.perf_counter()
        _ = model.predict(sample)
        latencies.append(time.perf_counter() - t0)
    avg_latency = np.mean(latencies)
    
    # Run bulk predictions
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    total_time = time.perf_counter() - t0
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n--- Scikit-Learn Model Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    return acc, f1, avg_latency, y_pred

def train_pytorch_nn(X_train, y_train, X_val, y_val, X_test, y_test, class_names, epochs=40, batch_size=64, lr=0.001):
    """Trains the PyTorch NN model and returns performance metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining PyTorch NN on device: {device}")
    

    
    # Prepare datasets
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    num_classes = len(class_names)
    input_dim = X_train.shape[1]
    model = SignLanguageNN(num_classes=num_classes, input_dim=input_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    val_accuracies = []
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        # Validation pass
        model.eval()
        running_val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item() * inputs.size(0)
                
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        epoch_val_acc = correct / total
        val_accuracies.append(epoch_val_acc)
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()
            
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")
            
    # Plot loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss', color='blue', linewidth=2)
    plt.plot(range(1, epochs + 1), val_losses, label='Val Loss', color='red', linestyle='--', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('PyTorch NN Training vs Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curves.png', dpi=300)
    plt.close()
    print("Saved PyTorch training loss curves to 'loss_curves.png'")
    
    # Load best model for evaluation
    model.load_state_dict(best_model_state)
    model.eval()
    
    # Measure latency over test set sample-by-sample
    latencies = []
    with torch.no_grad():
        for i in range(min(100, len(X_test))):
            sample = torch.tensor(X_test[i].reshape(1, -1), dtype=torch.float32).to(device)
            t0 = time.perf_counter()
            _ = model(sample)
            latencies.append(time.perf_counter() - t0)
    avg_latency = np.mean(latencies)
    
    # Get all predictions
    all_preds = []
    with torch.no_grad():
        test_inputs = torch.tensor(X_test, dtype=torch.float32).to(device)
        test_outputs = model(test_inputs)
        _, preds = torch.max(test_outputs, 1)
        all_preds = preds.cpu().numpy()
        
    acc = accuracy_score(y_test, all_preds)
    f1 = f1_score(y_test, all_preds, average='weighted')
    
    print("\n--- PyTorch Neural Network Classification Report ---")
    print(classification_report(y_test, all_preds, target_names=class_names))
    
    return model, acc, f1, avg_latency, all_preds

def save_confusion_matrix(y_true, y_pred, class_names, filename='confusion_matrix.png'):
    """Generates and saves a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm) # handle any division by zero
    
    plt.figure(figsize=(14, 11))
    sns.heatmap(
        cm_norm, 
        annot=True, 
        fmt=".2f", 
        cmap='Blues', 
        xticklabels=class_names, 
        yticklabels=class_names,
        cbar=True,
        annot_kws={"size": 8}
    )
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.title('Normalized Confusion Matrix')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved confusion matrix heatmap to '{filename}'")

def analyze_confusions(y_true, y_pred, class_names):
    """Analyzes the predictions and prints commonly confused class pairs."""
    cm = confusion_matrix(y_true, y_pred)
    confusions = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confusions.append((class_names[i], class_names[j], cm[i, j]))
                
    # Sort confusions by frequency descending
    confusions.sort(key=lambda x: x[2], reverse=True)
    
    print("\n--- Commonly Confused Pairs Analysis ---")
    if confusions:
        for t_cls, p_cls, count in confusions[:10]:
            print(f"  - True '{t_cls}' misclassified as Predicted '{p_cls}': {count} times")
        print("\nNote: Commonly confused static signs include shape-similar pairs like (M/N), (S/T), or (A/E) due to minimal differences in finger configurations.")
    else:
        print("  - No confusions found! The model achieved perfect accuracy on the test set.")

def train_and_evaluate():
    # 1. Load data
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw, y_test_raw = load_data()
    
    # 2. Encode string labels to integers
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_val = le.transform(y_val_raw)
    y_test = le.transform(y_test_raw)
    class_names = le.classes_.tolist()
    
    # Save classes for inference loader
    np.save('class_names.npy', le.classes_)
    print(f"Encoded classes: {class_names}")
    
    X_train_subset = X_train_raw
    y_train_subset = y_train

    # 3. Train SVM
    print("\n================ Training SVM Baseline ================")
    svm_model = SVC(kernel='rbf', probability=True, random_state=42)
    svm_model.fit(X_train_subset, y_train_subset)
    svm_acc, svm_f1, svm_lat, svm_preds = evaluate_sklearn_model(svm_model, X_test_raw, y_test, class_names)
    
    # 4. Train Random Forest
    print("\n================ Training Random Forest Baseline ================")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_subset, y_train_subset)
    rf_acc, rf_f1, rf_lat, rf_preds = evaluate_sklearn_model(rf_model, X_test_raw, y_test, class_names)
    
    # 5. Train PyTorch NN
    print("\n================ Training PyTorch Neural Network ================")
    pytorch_epochs = 20
    nn_model, nn_acc, nn_f1, nn_lat, nn_preds = train_pytorch_nn(
        X_train_raw, y_train,
        X_val_raw, y_val,
        X_test_raw, y_test,
        class_names,
        epochs=pytorch_epochs,
        batch_size=64
    )
    
    # 6. Report Comparison Table
    comparison_data = {
        "Model": ["SVM (RBF)", "Random Forest", "PyTorch Neural Network"],
        "Test Accuracy": [svm_acc, rf_acc, nn_acc],
        "Weighted F1 Score": [svm_f1, rf_f1, nn_f1],
        "Inference Latency (ms)": [svm_lat * 1000, rf_lat * 1000, nn_lat * 1000]
    }
    comp_df = pd.DataFrame(comparison_data)
    print("\n================ MODEL COMPARISON TABLE ================")
    print(comp_df.to_string(index=False))
    comp_df.to_csv('model_comparison.csv', index=False)
    
    # 7. Select best model based on validation metrics or test metrics
    # We will pick the best model type
    models_dict = {
        "svm": (svm_acc, svm_model, svm_preds),
        "rf": (rf_acc, rf_model, rf_preds),
        "pytorch": (nn_acc, nn_model, nn_preds)
    }
    
    best_key = max(models_dict.keys(), key=lambda k: models_dict[k][0])
    best_acc, best_model, best_preds = models_dict[best_key]
    
    print(f"\n>>> Best model selected: {best_key.upper()} with Test Accuracy: {best_acc:.4f} <<<")
    
    # Save the best model
    if best_key == 'pytorch':
        save_pytorch_model(best_model, 'best_model.pth')
        with open('model_type.txt', 'w') as f:
            f.write('pytorch')
    elif best_key == 'svm':
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        with open('model_type.txt', 'w') as f:
            f.write('svm')
    else:
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        with open('model_type.txt', 'w') as f:
            f.write('rf')
            
    # Save confusion matrix and analyze confusions for the best model
    save_confusion_matrix(y_test, best_preds, class_names)
    analyze_confusions(y_test, best_preds, class_names)

if __name__ == "__main__":
    train_and_evaluate()
