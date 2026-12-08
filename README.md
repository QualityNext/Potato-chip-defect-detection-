# Potato Chip Defect Detection

An automated computer vision system that inspects potato chips and catches defects before they reach customers. Using a Convolutional Neural Network (CNN) built with TensorFlow and Keras, this project classifies chip images into **Non-Defective** and **Defective** categories.

---

## Why Quality Control Matters

Every bag of chips a customer opens carries a promise of crunch, color, and flavor. During high-speed frying and baking, however, some potato chips get overcooked and develop **black, burnt spots**. If too many burnt chips slip through, they ruin the eating experience and hurt brand trust.

Traditional manual inspection is slow, tiring, and prone to human error on fast factory lines. Automated visual quality control solves this by checking every single chip in milliseconds:

* **Product Consistency:** Ensures every batch meets strict visual and taste standards before packaging.
* **Production Efficiency:** Spots cooking issues early so operators can adjust fryer temperatures right away and reduce food waste.
* **Brand Reputation:** Protects customer trust by keeping burnt or damaged chips out of retail bags.
* **Scalability:** Inspects thousands of chips per minute without fatigue or slowdown.

---

## Dataset Overview

The dataset contains images of individual potato chips sorted into two classes (`Non-Defective` and `Defective`).

| Split | Class | Image Count |
| :--- | :--- | :---: |
| **Training (80%)** | Non-Defective & Defective | 616 |
| **Validation (20%)** | Non-Defective & Defective | 153 |
| **Testing** | Non-Defective & Defective | 192 |
| **Total** | | **961** | |

### Preprocessing & Optimization
* **Image Format:** Resized to `224 × 224` RGB images. Full color is preserved so dark shadows are not confused with black, burnt spots.
* **Label Mapping:** Explicitly mapped so `Non-Defective = 0` and `Defective = 1`.
* **Performance Pipeline:** Uses TensorFlow's `.cache()`, `.shuffle(1000)`, and `.prefetch(tf.data.AUTOTUNE)` to keep data in memory and feed the GPU without disk bottlenecks.

---

## Model Architecture

The classifier uses a custom Sequential CNN with three convolutional blocks followed by a dense classification head:

1. **Input & Rescaling:** Normalizes RGB pixel values from `[0, 255]` to `[0, 1]`.
2. **Feature Extraction:**
  * `Conv2D(16, 3x3, ReLU)` --> `MaxPooling2D(2,2)`
  * `Conv2D(32, 3x3, ReLU)` --> `MaxPooling2D(2,2)`
  * `Conv2D(64, 3x3, ReLU)` --> `MaxPooling2D(2,2)`
3. **Classification Head:**
   * `Flatten` --> `Dense(64, ReLU)` --> `Dropout(0.3)` --> `Dense(1, Sigmoid)`

* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy
* **metrics:** Accuracy
* **Training Duration:** 15 epochs (`batch_size = 32`)

---

## Results & Evaluation

Evaluated on the unseen **192-image test set**:

* **Final Test Accuracy:** `99.48%`
* **Final Test Loss:** `0.0126`

| Actual \ Predicted | Non-Defective (`0`) | Defective (`1`) |
| :--- | :---: | :---: |
| **Non-Defective (`0`)** | 100 | 0 |
| **Defective (`1`)** | 1 | 91 |

The notebook also includes training/validation loss and accuracy plots, a Seaborn confusion matrix heatmap, and a single-image prediction pipeline with confidence scores.

---

## How to Run

1. **Open in Google Colab:** Click the **Open in Colab** badge at the top of `PotatoChips_Classification.ipynb`.
2. **Prepare the Dataset:** Upload the dataset to your Google Drive and attach the link accordingly. The dataset is available in Kaggle and can be searched under the name Pepsico Potato Chip Dataset.

## 🎥 Watch the video walkthrough on YouTube: https://youtu.be/nKrhUzxY-go
