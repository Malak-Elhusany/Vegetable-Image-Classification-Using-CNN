# Vegetable Image Classification Using CNN

An end-to-end **Computer Vision** image classification workflow built from scratch in Python using **TensorFlow / Keras** to classify vegetable images across **15 classes**. The project covers exploratory data analysis, class balance verification, data augmentation, a custom Convolutional Neural Network (CNN), early stopping regularization, performance evaluation, and training curve diagnostics.

---

## Project Overview & Workflow

- **Dataset Exploration & Class Distribution:** Loads the Kaggle Vegetable Image Dataset, counts images per class across splits, summarizes counts in a Pandas `DataFrame`, and visualizes distribution across categories to verify balance.
- **Image Preprocessing & Augmentation:** Applies pixel rescaling (`1/255.0`) and real-time spatial augmentations (rotation, width/height shifts, shear, zoom, and horizontal flip) with `validation_split` on the training generator, while keeping validation rescaling-only without augmentation.
- **Data Pipeline (`flow_from_directory`):** Streams image batches at `224x224` resolution (`batch_size=32`, `class_mode="categorical"`, fixed random seed `42`) into training and validation generators.
- **CNN Architecture (Built from Scratch):** Uses a `Sequential` network with three `Conv2D` + `MaxPooling2D` feature-extraction blocks (`32`, `64`, and `128` filters with `3x3` kernels and `ReLU` activation), followed by `Flatten`, `Dense(512, activation="relu")`, `Dropout(0.5)`, and a `Dense(15, activation="softmax")` output layer.
- **Training, Evaluation & Diagnostics:** Compiles with `adam` and `categorical_crossentropy`, trains up to `20` epochs with `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`, evaluates accuracy and loss, and plots training vs. validation accuracy and loss curves.

---

## Dataset Details

- **Source:** [Kaggle Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset)
- **Target Classes (15):** Bean, Bitter Gourd, Bottle Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, Tomato.
- **Balance & Split Structure:** Equal per-class counts across splits (`1,000` training, `200` validation, and `200` test images per class), making the dataset balanced across all 15 vegetable categories.

---

## Key Results & Technical Takeaways

- **Evaluation Metrics:**
  - **Training Accuracy:** `0.9604` | **Training Loss:** `0.0940`
  - **Validation Accuracy:** `0.9833` | **Validation Loss:** `0.0615`
- **Overfitting Check:** Training and validation accuracy and loss curves progress smoothly without a wide performance gap or rising validation loss, indicating healthy generalization without noticeable overfitting.
- **Design Choices:** `MaxPooling2D` reduces spatial dimensions and compute cost, `Dropout(0.5)` helps prevent co-adaptation in the dense layer, `softmax` outputs class probabilities across the 15 mutually exclusive classes, and `EarlyStopping` (`patience=5`, `restore_best_weights=True`) preserves the best validation weights.

---

## Tools & Technologies

- **Language & Environment:** Python, Google Colab
- **Data & Visualization:** NumPy, Pandas, Matplotlib
- **Deep Learning:** TensorFlow, Keras (`ImageDataGenerator`, `Sequential`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense`, `Dropout`, `EarlyStopping`)
