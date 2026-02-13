# 🌸 Flowers Recognition Using Transfer Learning with MobileNetV2

🔗 **Hugging Face Deployment:**  
https://huggingface.co/spaces/leyuzak/Flowers-Recognition-with-MobileNetV2  

🔗 **Kaggle Notebook:**  
https://www.kaggle.com/code/leyuzakoksoken/flowers-recognition-transfer-learning  

---

## 1. Abstract

This study presents an image classification system for flower recognition based on **transfer learning** with the **MobileNetV2** architecture. The objective is to accurately classify flower images into predefined categories by leveraging a pre-trained convolutional neural network and fine-tuning it on a domain-specific dataset. The trained model is deployed as an interactive web application using **Streamlit** on **Hugging Face Spaces**.
---

## 2. Dataset Description

The dataset used in this project is the **Flowers Recognition Dataset**, publicly available on Kaggle. It consists of labeled RGB images grouped into five flower categories:

- Daisy  
- Dandelion  
- Rose  
- Sunflower  
- Tulip  

The dataset is organized into class-specific directories, enabling efficient loading for supervised deep learning workflows.

---

## 3. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand the dataset characteristics. The following analyses were performed:

- Class distribution analysis to assess dataset balance  
- Visualization of sample images from each class  
- Inspection of image dimensions and color channels  
- Identification of potential data quality issues  

These analyses informed preprocessing and model design decisions.

---

## 4. Data Preprocessing

To prepare the dataset for model training, the following preprocessing steps were applied:

- Resizing all images to **224 × 224** pixels  
- Conversion to RGB format  
- Normalization using **MobileNetV2-specific preprocessing**  
- Data augmentation techniques including random horizontal flipping, rotation, and zooming  
- Encoding categorical labels into integer format  

These steps aim to improve model generalization and robustness.

---

## 5. Model Architecture and Training

### 5.1 Model Architecture

- **Base Model:** MobileNetV2 (pre-trained on ImageNet)  
- **Transfer Learning Strategy:** Frozen convolutional backbone with a custom classification head  
- **Pooling:** Global Average Pooling  
- **Regularization:** Dropout  

### 5.2 Training Configuration

- **Loss Function:** Sparse Categorical Crossentropy  
- **Optimizer:** Adam  
- **Evaluation Metric:** Accuracy  
- **Early Stopping** and **Learning Rate Reduction on Plateau** were applied to prevent overfitting  

The model demonstrated strong performance on validation data, indicating effective feature transfer and learning.

---

## 6. Results and Evaluation

The trained model achieved **high classification accuracy** on the validation set. Training and validation loss curves indicate stable convergence with no significant overfitting. Performance results confirm that transfer learning with MobileNetV2 is a suitable approach for flower classification tasks.

---

## 7. Deployment

The final model was saved in **Keras (.keras) format** and deployed as a web application using **Streamlit** within a **Docker-based Hugging Face Space**. The application allows users to upload flower images and receive real-time predictions with confidence scores.

---

## 8. Conclusion

This project demonstrates the effectiveness of transfer learning for image classification using limited datasets. By leveraging MobileNetV2, a lightweight yet powerful architecture, it is possible to achieve high accuracy while maintaining computational efficiency. The deployment further illustrates how trained deep learning models can be transitioned into accessible user-facing applications.

---

## 9. References and Resources

- Hugging Face Space:  
  https://huggingface.co/spaces/leyuzak/Flowers-Recognition-with-MobileNetV2  

- Kaggle Notebook:  
  https://www.kaggle.com/code/leyuzakoksoken/flowers-recognition-transfer-learning  

- TensorFlow MobileNetV2 Documentation:  
  https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2  

- Flowers Recognition Dataset (Kaggle):  
  https://www.kaggle.com/datasets/alxmamaev/flowers-recognition  



## 📌 Project Summary

This project focuses on building an **image classification system for flower recognition** using **Transfer Learning with MobileNetV2**.  
A deep learning model was trained to classify flower images into five categories: **daisy, dandelion, rose, sunflower, and tulip**.

The trained model is deployed as an **interactive web application on Hugging Face Spaces** using **Streamlit**, allowing users to upload flower images and receive real-time predictions with confidence scores.
