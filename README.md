# Video Classification with 3D CNN on UCF11 Dataset

This project demonstrates a deep learning approach to action recognition in videos. A custom **3D Convolutional Neural Network (3D CNN)** is built from scratch using **PyTorch** to classify videos from the **UCF11 dataset**. The model learns spatio-temporal features to distinguish between 11 different human actions.

The final model achieves an accuracy of approximately **87.7%** on the test set.

---

## 📋 Table of Contents

- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Project Setup](#project-setup)
- [Usage](#usage)
- [Results](#results)
- [File Structure](#file-structure)

---

## 🏗️ Model Architecture

The classification model is a **3D Convolutional Neural Network**. It processes video clips as volumes of data (C×T×H×W), allowing it to learn features across both spatial (height, width) and temporal (time) dimensions.

### Architecture Overview

- **Three 3D Convolutional Layers**
  - `Conv3d(in=3, out=64, kernel_size=3, padding=1)`
  - `Conv3d(in=64, out=32, kernel_size=3, padding=1)`
  - `Conv3d(in=32, out=16, kernel_size=3, padding=1)`

- **Activation and Pooling**  
  Each convolutional layer is followed by a `tanh` activation function and a `MaxPool3d` layer with a kernel size of 2 to downsample the feature maps.

- **Flatten Layer**  
  The output from the final pooling layer is flattened into a 1D vector.

- **Fully Connected Layer**  
  A single linear layer (`nn.Linear`) maps the flattened features to the 11 output classes.

The input to the model is a tensor of shape `(Batch, 3, 16, 128, 128)`, representing batches of 16-frame clips with 3 color channels and a spatial resolution of 128×128.

---

## 📊 Dataset

This project uses the **UCF11 (YouTube Action Dataset)**. It contains videos categorized into 11 action classes:

- basketball  
- biking  
- diving  
- golf_swing  
- horse_riding  
- soccer_juggling  
- swing  
- tennis_swing  
- trampoline_jumping  
- volleyball_spiking  
- walking  

The dataset is split into **training (80%)** and **testing (20%)** sets.  
The `UCF11Dataset` class in the notebook handles loading, preprocessing, and sampling 16-frame clips from each video.

---

## ⚙️ Project Setup

Follow these steps to set up the project environment and run the code.

### 1. Clone the Repository

```
git clone https://github.com/sherrytelli/CNN-video-classification.git
cd CNN-video-classification
```

### 2. Create and Activate a Virtual Environment

It is recommended to use a virtual environment to manage project dependencies and avoid conflicts with your global Python installation.

- **On Windows:**

  ```
  python -m venv env
  .\env\Scripts\activate
  ```

- **On macOS and Linux:**

  ```
  python3 -m venv env
  source env/bin/activate
  ```

### 3. Install Dependencies

Install the required Python libraries using the following command:

```
pip install torch torchvision decord
```

### 4. Download and Organize the Dataset

Download the UCF11 dataset from Kaggle:  
[UCF11 (Action-YouTube-Dataset)](https://www.kaggle.com/datasets/pevogam/ucf11-action-youtube-dataset)

Extract the dataset and organize the video files into the following directory structure inside the project folder.  
The notebook expects the root folder to be named **UCF11_updated_mpg**.

```
.
├── UCF11_updated_mpg/
│   ├── basketball/
│   │   ├── v_basketball_01/
│   │   │   ├── v_basketball_01_01.mpg
│   │   │   └── ...
│   │   └── ...
│   ├── biking/
│   │   └── ...
│   └── ... (all other class folders)
├── video classification.ipynb
└── README.md
```

---

## 🚀 Usage

The project is contained within the **video classification.ipynb** Jupyter Notebook.  
You can run the cells sequentially to evaluate and test the model.

**Note on Training:**  
The model was trained in a Kaggle Notebook to take advantage of free GPU resources.  
The final trained weights (**video_classifier.pt**) are included in this repository.  
You can skip the training steps and directly use these weights for evaluation and inference.

### Training the Model (Optional)

To train the model from scratch, run the cells under the "training the model" section. The script will:

- Initialize the Model, `CrossEntropyLoss` function, and `Adam` optimizer  
- Train for 50 epochs with a learning rate of 0.001  
- Save the trained model weights to a file named `video_classifier.pt`

### Evaluating the Model

The notebook includes a section to evaluate the trained model on the test set.  
It loads the `video_classifier.pt` weights and calculates the accuracy on the unseen test data.

### Making Predictions on a New Video

You can use the trained model to classify a new video that is not part of the dataset.

1. Place your video file (e.g., `clip.mp4`) in the root directory of the project.  
2. Update the `video_path` in the inference section of the notebook:

```
video = preprocess(video_path="your_video.mp4", transform=T.Resize((128, 128)))
```

Run the subsequent cells to see the model's prediction and the corresponding probability.

---

## 📈 Results

After training, the model was evaluated on the test set, which contains 293 video clips.

- **Total Videos:** 293  
- **Correctly Classified:** 257  
- **Accuracy:** 87.71%

This result demonstrates the effectiveness of the 3D CNN architecture in learning distinctive spatio-temporal features for action recognition.

---

## 📁 File Structure

```
.
├── UCF11_updated_mpg/          # Root folder for the dataset (must be created)
├── video classification.ipynb  # The main Jupyter Notebook with all the code
├── video_classifier.pt         # Pre-trained model weights from Kaggle
├── clip.mp4                    # An example video for inference
└── README.md                   # This README file
```
```