import argparse
import tensorflow as tf
import numpy as np
import json
from PIL import Image
import os
import sys

def process_img(image):
    """Process image for prediction"""
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    image = tf.image.resize(image, [224, 224])
    image /= 255.0
    return image.numpy()

def predict(image_path, model, top_k=5, category_names=None):
    """Make prediction on an image"""
    try:
        # Load and process image
        im = Image.open(image_path)
        image = np.asarray(im)
        processed_img = process_img(image)
        
        # Add batch dimension
        batched_image = np.expand_dims(processed_img, axis=0)
        
        # Make prediction
        predictions = model.predict(batched_image, verbose=0)
        
        # Get top K predictions
        top_k_indices = np.argsort(predictions[0])[-top_k:][::-1]
        top_k_probs = predictions[0][top_k_indices]
        top_k_classes = [str(idx) for idx in top_k_indices]
        
        # Map to category names if provided
        if category_names:
            top_k_names = [category_names.get(class_id, f"Class {class_id}") 
                          for class_id in top_k_classes]
        else:
            top_k_names = top_k_classes
            
        return top_k_probs, top_k_classes, top_k_names
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None, None, None

def main():
    parser = argparse.ArgumentParser(description='Classify flower images')
    
    # Required arguments
    parser.add_argument('image_path', help='Path to input image')
    parser.add_argument('model', help='Path to trained model (.h5 file)')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=5, 
                       help='Return top K predictions (default: 5)')
    parser.add_argument('--category_names', 
                       help='Path to JSON file mapping labels to names')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.image_path):
        print(f"Error: Image file '{args.image_path}' not found")
        sys.exit(1)
        
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found")
        sys.exit(1)
    
    # Load category names if provided
    category_names = None
    if args.category_names:
        if os.path.exists(args.category_names):
            with open(args.category_names, 'r') as f:
                category_names = json.load(f)
        else:
            print(f"Warning: Category names file '{args.category_names}' not found")
    
    # Load model
    try:
        print(f"Loading model from {args.model}...")
        model = tf.keras.models.load_model(args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Make prediction
    print(f"Classifying image: {args.image_path}")
    probs, classes, names = predict(args.image_path, model, args.top_k, category_names)
    
    if probs is not None:
        print(f"\nTop {args.top_k} Predictions:")
        print("-" * 40)
        for i, (prob, class_id, name) in enumerate(zip(probs, classes, names)):
            print(f"{i+1}. {name} - {prob:.4f} ({prob*100:.2f}%)")
    else:
        print("Prediction failed")

if __name__ == '__main__':
    main()