import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split

def detect_and_load_dataset(dataset_path, max_images_per_class=100):
    """
    Detects dataset format and loads file paths/labels.
    
    Returns:
        format_type (str): 'folders'
        data (DataFrame): Columns ['path', 'label']
        classes (list): Sorted list of unique class labels
    """
    asl_train_dir = os.path.join(dataset_path, "asl_alphabet_train", "asl_alphabet_train")
    if os.path.exists(asl_train_dir):
        search_path = asl_train_dir
        print(f"[DataLoader] Narrowing search scope to ASL training folder: {search_path}")
    else:
        search_path = dataset_path

    # Check for subdirectories containing images
    image_extensions = (".png", ".jpg", ".jpeg", ".bmp")
    
    print(f"[DataLoader] Scanning folders at: {search_path}")
    data_list = []
    
    # Exclude control/motion classes
    excluded_classes = {'del', 'nothing', 'space', 'J', 'Z', 'j', 'z'}
    
    for root, dirs, files in os.walk(search_path):
        images = [f for f in files if f.lower().endswith(image_extensions)]
        if images:
            class_label = os.path.basename(root)
            # Skip excluded classes
            if class_label in excluded_classes:
                continue
                
            # Sample max_images_per_class randomly for high diversity
            if max_images_per_class and len(images) > max_images_per_class:
                random.seed(42)
                sampled_images = random.sample(images, max_images_per_class)
            else:
                sampled_images = images
                
            for img_name in sampled_images:
                img_path = os.path.join(root, img_name)
                data_list.append({"path": img_path, "label": class_label})
                
    if len(data_list) == 0:
        raise ValueError(f"No images found in dataset path: {search_path}")
        
    data = pd.DataFrame(data_list)
    classes = sorted(data['label'].unique().tolist())
    return 'folders', data, classes


def map_classes(data, classes):
    """
    Maps classes to ASL alphabet (A-Z) and digits (0-9).
    Flags/excludes J and Z if static vs motion rules apply.
    """
    mapped_data = data.copy()
    
    # Analyze classes
    print(f"[DataLoader] Identified raw classes: {classes}")
    
    # Check if classes are numeric strings
    is_numeric_classes = all(c.isdigit() for c in classes)
    if is_numeric_classes:
        print("[DataLoader] Detected numeric classes from CSV. Mapping to English alphabet letters.")
        # Map labels from numeric string to character (A=0, ..., I=8, K=10, ..., Y=24)
        mapped_data['label'] = mapped_data['label'].apply(lambda x: chr(ord('A') + int(x)))
        classes = sorted(mapped_data['label'].unique().tolist())
        print(f"[DataLoader] Mapped numeric classes to letters: {classes}")
    
    # Exclude or flag J and Z if we only want static signs.
    motion_classes = ['J', 'Z', 'j', 'z']
    present_motion = [c for c in classes if c in motion_classes]
    if present_motion:
        print(f"[WARNING] Motion-dependent ASL characters found in dataset: {present_motion}.")
        print("  Static-image models might struggle with 'J' and 'Z' due to their dynamic nature.")
        
    return mapped_data

def augment_image(image_path, rotation_range=15):
    """
    Applies brightness/contrast jittering, rotation (+/- 15 deg),
    random translation/shift, and random scale/zoom.
    """
    img = Image.open(image_path).convert("RGB")
        
    # 1. Random rotation
    angle = np.random.uniform(-rotation_range, rotation_range)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    
    # 2. Random translation/shift (up to +/- 10% of width/height)
    w, h = img.size
    shift_x = np.random.randint(-int(w * 0.1), int(w * 0.1) + 1)
    shift_y = np.random.randint(-int(h * 0.1), int(h * 0.1) + 1)
    img = img.transform(img.size, Image.AFFINE, (1, 0, shift_x, 0, 1, shift_y))
    
    # 3. Random scale/zoom (0.9 to 1.1x)
    scale = np.random.uniform(0.9, 1.1)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = img.resize((new_w, new_h), Image.BICUBIC)
    # Crop or pad back to original size
    img_canvas = Image.new("RGB", (w, h))
    img_canvas.paste(img_resized, ((w - new_w) // 2, (h - new_h) // 2))
    
    # 4. Brightness & Contrast Jittering
    enhancer_b = ImageEnhance.Brightness(img_canvas)
    img_b = enhancer_b.enhance(np.random.uniform(0.8, 1.2))
    enhancer_c = ImageEnhance.Contrast(img_b)
    img_jittered = enhancer_c.enhance(np.random.uniform(0.8, 1.2))
    
    # Return as numpy array
    return np.array(img_jittered)

def prepare_splits(data, test_size=0.15, val_size=0.15, random_state=42):
    """
    Splits the dataset into train/val/test (70/15/15) stratified by label.
    """
    # First split off the test set
    train_val_df, test_df = train_test_split(
        data, 
        test_size=test_size, 
        stratify=data['label'], 
        random_state=random_state
    )
    
    # Then split train and val from the remainder
    # val_size relative to total is val_size / (1 - test_size)
    rel_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df, 
        test_size=rel_val_size, 
        stratify=train_val_df['label'], 
        random_state=random_state
    )
    
    print(f"[DataLoader] Stratified splits generated:")
    print(f"  Train samples: {len(train_df)}")
    print(f"  Val samples:   {len(val_df)}")
    print(f"  Test samples:  {len(test_df)}")
    
    return train_df, val_df, test_df

def check_and_augment_data(train_df, min_images_per_class=200):
    """
    Checks if classes are small (<200 images) and applies data augmentation.
    Flipping changes handedness, so we generate a warning and do NOT automatically
    flip images unless explicitly safe, to preserve correct hand shapes.
    """
    class_counts = train_df['label'].value_counts()
    needs_augmentation = class_counts[class_counts < min_images_per_class]
    
    if needs_augmentation.empty:
        print("[DataLoader] All classes have >= 200 images in training set. No augmentation needed.")
        return train_df
        
    print(f"[DataLoader] Found {len(needs_augmentation)} classes with < {min_images_per_class} training samples.")
    print("Applying data augmentation (rotation +/-15 deg, brightness/contrast jitter).")
    print("[WARNING] Horizontal flip is NOT applied by default to avoid reversing sign handedness (left/right distinction).")
    
    augmented_rows = []
    
    for label, count in class_counts.items():
        sub_df = train_df[train_df['label'] == label]
        rows = sub_df.to_dict('records')
        augmented_rows.extend(rows) # keep originals
        
        if count < min_images_per_class:
            num_to_augment = min_images_per_class - count
            # Sample with replacement
            sampled_rows = sub_df.sample(num_to_augment, replace=True).to_dict('records')
            for r in sampled_rows:
                # Flag the row as augmented and store augmented version later during loading/extraction
                new_r = r.copy()
                new_r['is_augmented'] = True
                augmented_rows.append(new_r)
                
    new_train_df = pd.DataFrame(augmented_rows)
    # Shuffle
    new_train_df = new_train_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"[DataLoader] Post-augmentation training set size: {len(new_train_df)}")
    return new_train_df
