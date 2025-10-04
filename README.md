# 🌸 Flower Image Classifier

## 📌 Overview
A deep learning project that classifies 102 different species of flowers using TensorFlow and transfer learning. The project consists of two parts: a Jupyter notebook for model development and training, and a command line application for inference.

## 📂 Project Structure

           P2 IMAGE CLASSIFIER/
           ├── 📁 assets/
           │       ├── Flowers.png
           │       └── inference_example.png
           ├── 📁 test_images/
               │   ├── cautleya_spicata.jpg
               │   ├── hard-leaved_pocket_orchid.jpg
               │   ├── orange_dahlia.jpg
               │   └── wild_pansy.jpg
           ├──  flower_image_classifier_model.h5
           ├──  label_map.json
           ├──  predict.py
           ├──  Project_Image_Classifier_Project.html
           ├──  Project_Image_Classifier_Project.ipynb
           ├──  README.md
           └──  results.txt

## 🚀 Installation
* Clone the repository
    ```bash
           git clone https://github.com/nadeen821/flower-image-classifier.git
            cd flower-image-classifier

* Install dependencies
    ```bash
            pip install -r requirements.txt

## ⚙️ How to test it 

 * Basic prediction:
     ```python
                  python predict.py ./test_images/orange_dahlia.jpg flower_image_classifier_model.h5
 * Top 3 predictions:
     ```python
                  python predict.py ./test_images/orange_dahlia.jpg flower_image_classifier_model.h5
* With flower names:
     ```python
                  python predict.py ./test_images/orange_dahlia.jpg flower_image_classifier_model.h5 --category_names label_map.json

## 🛠️ Example Output
  * You can see it in `results.txt`
  * Or
     ```text
         Loading model from flower_image_classifier_model.h5...
         Classifying image: ./test_images/orange_dahlia.jpg

          Top 5 Predictions:
         ----------------------------------------
          1. osteospermum - 0.2863 (28.63%)
          2. orange dahlia - 0.1976 (19.76%)
          3. english marigold - 0.1601 (16.01%)
          4. black-eyed susan - 0.0640 (6.40%)
          5. blanket flower - 0.0634 (6.34%)

## 📊 Dataset
* Source: Oxford Flowers 102 Dataset
* Total Images: 8,189
* Classes: 102 flower species
* Split: 60% train, 20% validation, 20% test
* Image Size: 224×224×3 (processed)

## 🔧 Technical Details
* Framework: TensorFlow 2.x with Keras
* Base Model: MobileNetV2 (feature extraction)
* Input Size: 224×224×3
* Normalization: Pixel values scaled to [0, 1]
* Output: Probability distribution over 102 classes

## 🙏 Acknowledgments
* Oxford University for the Flowers 102 dataset
* TensorFlow team for excellent documentation
* Udacity for the project framework and guidance

## 📧 Developer
- Nadeen Abu Hilweh
- This project developed as part of the AI Programming with Python Nanodegree program (Udacity)
- 💼 [LinkedIn](https://www.linkedin.com/in/nadeen-abu-hilweh/)  
- 🐙 [GitHub](https://github.com/nadeen218)  



