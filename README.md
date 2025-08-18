## MNISTQUEST | Deep Learning Model Comparison

A comparative study of five deep learning architectures on the MNIST handwritten digits dataset: DNN, CNN, LSTM, CapsuleNet, and an Autoencoder. The project implements training, evaluation, and visualization across models, highlighting trade-offs in accuracy, inductive biases, and modeling choices.

### Repository structure

- `cnn_dnn_lstm_capsulenet_autoencoder_comparison.ipynb`: Main notebook containing all experiments end-to-end (DNN, CNN, LSTM, CapsuleNet, Autoencoder) with training outputs and visualizations.
- `cnn_dnn_lstm_capsulenet_autoencoder_comparison.py`: Script version of the notebook with runnable blocks for DNN, CNN, LSTM, and CapsuleNet.
- `train.csv`: Kaggle Digit Recognizer-style CSV (label + 784 pixels) used for the CapsuleNet section.
- `MNISTQuest_REPORT_*.{docx,pdf}`, `MNISTQuest_Synopsis.docx`: Project documentation.

### Objectives

- Compare performance of multiple DL architectures on MNIST.
- Implement a custom CapsuleNet with dynamic routing, margin loss, and a reconstruction decoder.
- Demonstrate an unsupervised Autoencoder for image reconstruction.
- Report metrics beyond accuracy (precision, recall/sensitivity, F1, specificity, confusion matrices).

### Data

- MNIST (Keras): 60,000 train / 10,000 test, grayscale 28×28 images of digits 0–9.
- Kaggle Digit Recognizer CSV (`train.csv`): 42,000 rows with columns `label, pixel0..pixel783` used for the CapsuleNet pipeline.

### Preprocessing

- Normalization: scale pixel values to [0,1].
- Reshaping:
  - DNN: flatten to 784-d vectors.
  - CNN/CapsuleNet: reshape to `(28,28,1)`.
  - LSTM: treat each image as a sequence of 28 steps (each of length 28).
- Labels: one-hot encoding (`to_categorical`) where required.

### Models

- DNN (Fully-connected):

  - Layers: `Dense(128,relu) -> Dense(64,relu) -> Dense(10,softmax)`
  - Loss/Opt: categorical_crossentropy, Adam
  - Training: 5 epochs, batch 128

- CNN:

  - Layers: `Conv2D(32,3x3) -> MaxPool(2x2) -> Flatten -> Dense(100,relu) -> Dense(10,softmax)`
  - Loss/Opt: sparse_categorical_crossentropy, Adam
  - Training: 5 epochs

- LSTM:

  - Layers: `LSTM(128, relu, return_sequences=True) -> Dropout(0.2) -> LSTM(128, relu) -> Dropout(0.2) -> Dense(32,relu) -> Dense(10,softmax)`
  - Loss/Opt: sparse_categorical_crossentropy, Adam
  - Training: 5 epochs

- CapsuleNet (custom):

  - Feature extractor: `Conv2D(256, 2x2, relu) -> MaxPool(1x1) -> Conv2D(128, 9x9, relu)`
  - PrimaryCaps: `Conv2D(8*16, 9x9, stride 2)` -> `Reshape(-1, 8)` -> `squash`
  - DigitCaps: custom `CapsuleLayer(num_capsule=10, dim_capsule=16, routing=3)` with dynamic routing
  - Classification head: `Length` layer computes vector norms for class probabilities (10 dims)
  - Reconstruction branch: `Mask` by true label -> Decoder `Dense(512,relu) -> Dense(1024,relu) -> Dense(784,sigmoid) -> Reshape(28,28,1)`
  - Loss: margin loss for classes + 0.0005 × MSE reconstruction loss
  - Opt & callbacks: Adam(lr=1e-3), EarlyStopping and ReduceLROnPlateau monitoring `val_capsnet_accuracy`
  - Training: batch size 100, up to 16 epochs (early stopping)

- Autoencoder (unsupervised):
  - Architecture: `Input(784) -> Dense(32,relu) -> Dense(784,sigmoid)`
  - Loss/Opt: binary_crossentropy, Adadelta
  - Training: 100 epochs, batch 256; reconstructs digits and visualizes inputs vs. reconstructions

### Evaluation & metrics

For classifiers, the code reports accuracy, precision, recall (sensitivity), F1, and plots confusion matrices. For CapsuleNet, specificity per class is also computed. For the Autoencoder, reconstruction quality is measured (pixel-level confusion and MSE) and reconstructions are visualized.

Representative results (from the notebook runs):

- DNN (5 epochs): accuracy ≈ 0.978 on MNIST test
- LSTM (5 epochs): accuracy ≈ 0.977 on MNIST test
- CNN (5 epochs): accuracy ≈ 0.979 on MNIST test
- CapsuleNet (on held-out split, n=4000): accuracy ≈ 0.994, macro precision/recall/F1 ≈ 0.994
- Autoencoder: reconstruction MSE ≈ 0.195 (illustrative; focus is qualitative reconstruction)

Notes:

- Results vary with random seeds, splits, and hardware.
- CapsuleNet is trained on the CSV dataset split (90/10) with callbacks; metrics shown are for that split portion.

### How to run

Prerequisites:

- Python 3.9+
- TensorFlow/Keras, NumPy, Pandas, scikit-learn, matplotlib, seaborn

Install (example):

```bash
pip install tensorflow keras numpy pandas scikit-learn matplotlib seaborn
```

Run the notebook:

1. Open `cnn_dnn_lstm_capsulenet_autoencoder_comparison.ipynb`.
2. Execute cells for each model section (DNN → LSTM → CNN → CapsuleNet → Autoencoder).
3. Ensure `train.csv` is present for CapsuleNet.

Run via script:

- The script contains separate `if __name__ == "__main__":` blocks for LSTM and CNN, plus the CapsuleNet training block. To run a specific model, execute the relevant section or comment out others. Example:

```bash
python cnn_dnn_lstm_capsulenet_autoencoder_comparison.py
```

Tips:

- For CapsuleNet, verify `train.csv` path and available GPU memory; reduce batch size if needed.
- For reproducibility, you can set seeds (`tf.random.set_seed`, `np.random.seed`).

### Design choices and reasoning

- CNNs excel on images by leveraging spatial locality; hence strong performance with small models.
- LSTMs treat images as sequences (rows), capturing long-range dependencies but are less natural for 2D spatial patterns than CNNs.
- DNNs serve as a strong baseline but lack spatial inductive bias.
- CapsuleNet encodes part–whole relationships via vector capsules and dynamic routing; the reconstruction loss regularizes pose-aware features.
- Autoencoder demonstrates unsupervised representation learning; metrics are less meaningful than qualitative reconstructions.

### Known caveats

- The `.py` script is notebook-exported; there are duplicate helper functions and multiple `__main__` blocks. Prefer the notebook, or streamline the script for production.
- Early Kaggle/Colab boilerplate remains in the script (e.g., directory prints).
- Autoencoder metrics are pixel-level and do not reflect classification performance.

### References

- Sabour, Frosst, Hinton (2017), “Dynamic Routing Between Capsules.”
- MNIST dataset: Yann LeCun et al.

### License

If you intend to open-source, add a license file (e.g., MIT). Otherwise, this is for educational use.
