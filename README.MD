# 🚀 Human Emotion Classification

> Predict the Human Emotions Classifications of Anger,Disgust,Fear,happy,Pain,Sad

<p align="center">
  <img src="images/project_banner.png" alt="Project Banner" width="900"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat"/>
</p>

---

# 📌 Overview

Developed a **Human Emotion Classification** system using **TensorFlow, Keras, and EfficientNetB0** with transfer learning to classify facial expressions into six emotion categories: **Anger, Disgust, Fear, Happy, Pain, and Sad**. The project involved image preprocessing, exploratory data analysis, data augmentation, dataset splitting, and model training to build a robust deep learning pipeline. Fine-tuning techniques were applied to improve model generalization and enhance classification performance on unseen images.

The model was evaluated using standard classification metrics such as **accuracy, precision, recall, and F1-score** to assess its performance. The project demonstrates practical experience in **deep learning, computer vision, convolutional neural networks (CNNs), transfer learning, TensorFlow, Keras, OpenCV, and model optimization**, showcasing the ability to develop an end-to-end image classification solution suitable for real-world emotion recognition applications.


Explain:

"""
- What problem it solves
- Why it is important
- Which algorithms/models are used
- Main achievements
"""

The **Human Emotion Classification** project addresses the challenge of automatically recognizing human emotions from facial images, enabling machines to understand and respond to human expressions. Emotion recognition plays a significant role in applications such as healthcare, human-computer interaction, education, surveillance, customer experience analysis, and intelligent virtual assistants, where understanding user emotions can improve decision-making and personalized interactions.

The solution was developed using **Deep Learning** with **TensorFlow** and **Keras**, leveraging the **EfficientNetB0** architecture through **transfer learning** and **fine-tuning**. Image preprocessing and data augmentation techniques were applied to improve model robustness and reduce overfitting. The project successfully built an end-to-end image classification pipeline capable of classifying facial expressions into **six emotion categories** while demonstrating practical expertise in **Computer Vision, CNNs, Transfer Learning, Model Optimization, and Deep Learning**. If you achieved a specific **test accuracy** (e.g., 92% or 95%), you can include it as a key achievement to further strengthen the project description.


---

# 🎯 Objectives

Built an end-to-end **Deep Learning pipeline** for human emotion classification, including data preprocessing, image augmentation, dataset preparation, model training, validation, and evaluation. Leveraged **EfficientNetB0** with transfer learning and fine-tuning to classify facial expressions into six emotion categories. Evaluated the model using **accuracy, precision, recall, and F1-score**, analyzed performance to improve generalization and reduce overfitting, and developed a scalable solution that can be integrated into real-time emotion recognition applications.


---

# ✨ Features

- Data preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Model Training
- Hyperparameter Tuning
- Model Evaluation
- Prediction on New Data
- Visualization
- Deployment Ready

---

# 📂 Project Structure

```text
Human Emotions Classification /
├───6 Emotions for image classification
│   ├───anger
│   ├───disgust
│   ├───fear
│   ├───happy
│   ├───pain
│   └───sad
├───emotions
│   ├───test
│   │   ├───anger
│   │   ├───disgust
│   │   ├───fear
│   │   ├───happy
│   │   ├───pain
│   │   └───sad
│   └───train
│       ├───anger
│       ├───disgust
│       ├───fear
│       ├───happy
│       ├───pain
│       └───sad
├───Model
├───static
│   └───uploads
├───templates
├───tests_images
```

---

# 📊 Dataset

## Source

[Dataset Link](https://www.kaggle.com/datasets/yousefmohamed20/sentiment-images-classifier)

**Dataset Name :** Human Emotion Classification

## Description

Dataset to classify people sentiments using CNN and DL techniques. This dataset was collected from many websites. The dataset contains 6 categories (Happy, Sad, Fear, Pain, Anger and Disgust)



## Number of Samples

Example:

- Training Images : **1145**
- Validation Images : **231**
- Test Images

## Features

| Feature | Description |
|----------|-------------|
| Feature 1 | Description |
| Feature 2 | Description |

## Target

Explain the prediction target.

---

# 🛠 Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / PyTorch
- OpenCV
- Jupyter Notebook

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/username/project.git
```

Move into the project

```bash
cd project
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Usage

Train

```bash
python src/train.py
```

Evaluate

```bash
python src/evaluate.py
```

Predict

```bash
python src/predict.py
```

Run Application

```bash
python app.py
```

---

# 🔍 Exploratory Data Analysis

Include important plots such as:

- Distribution plots
- Correlation heatmap
- Missing values
- Class distribution
- Pair plots

Example:

```markdown
![EDA](images/eda.png)
```

---

# ⚙ Feature Engineering

Explain:

- Missing value handling
- Encoding
- Scaling
- Feature Selection
- PCA (if used)

---

# 🧠 Model Architecture

Explain your model.

Example:

```
Input

↓

Data Augmentation

↓

EfficientNetB0

↓

Global Average Pooling

↓

Dropout

↓

Dense

↓

Softmax
```

For ML:

```
Input

↓

Preprocessing

↓

Random Forest

↓

Prediction
```

---

# 📈 Training

Example:

- Epochs: 20
- Batch Size: 32
- Optimizer: Adam
- Learning Rate: 0.001

---

# 📊 Results

| Metric | Score |
|---------|------:|
| Accuracy | 95% |
| Precision | 94% |
| Recall | 93% |
| F1 Score | 94% |

---

# 📷 Results

## Accuracy Curve

```markdown
![Accuracy](images/accuracy.png)
```

## Loss Curve

```markdown
![Loss](images/loss.png)
```

## Confusion Matrix

```markdown
![Confusion Matrix](images/confusion_matrix.png)
```

## Sample Prediction

```markdown
![Prediction](images/prediction.png)
```

---

# 🚀 Future Improvements

- More data
- Better model
- Hyperparameter tuning
- Model deployment
- Real-time inference
- Mobile application

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push the branch
5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Ram Nallapati**

<p>
<a href="mailto:ramnallapati18@gmail.com">
<img src="https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white"/>
</a>

<a href="https://github.com/YOUR_GITHUB_USERNAME">
<img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white"/>
</a>

<a href="https://www.linkedin.com/in/YOUR_LINKEDIN_USERNAME">
<img src="https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white"/>
</a>
</p>

---

⭐ If you found this project useful, consider giving it a star!
