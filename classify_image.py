#!/usr/bin/env python3
"""
Image Classification Script for Office Objects

This script uses the trained EfficientNet model to classify images of office objects
into 9 categories: pen, stapler, book, phone, bottle, mouse, keyboard, mug, chair

Usage:
    python classify_image.py --image path/to/image.jpg
    python classify_image.py --image path/to/image.jpg --top-k 3
    python classify_image.py --camera  # Use webcam
"""

import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
from pathlib import Path

# Define the class labels based on dataset_info.json
CLASS_LABELS = ['book', 'bottle', 'chair', 'keyboard', 'mouse', 'mug', 'pen', 'phone', 'stapler']

class ImageClassifier:
    def __init__(self, model_path='model/best_efficientnet_model.pth', device=None):
        """
        Initialize the image classifier with the trained model
        
        Args:
            model_path: Path to the trained model file
            device: Device to run inference on ('cpu', 'cuda', or None for auto-detect)
        """
        self.model_path = model_path
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = None
        self.class_labels = CLASS_LABELS
        
        load_start = time.perf_counter()
        self._load_model()
        load_end = time.perf_counter()
        print(f"⏱️  Model init time: {load_end - load_start:.3f}s")
        self._setup_transforms()
        
    def _load_model(self):
        """Load the trained EfficientNet model"""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            # Load the model architecture (EfficientNet-B4 to match training setup)
            self.model = models.efficientnet_b4(weights=None)
            
            # Modify the classifier for our 9 classes
            num_features = self.model.classifier[1].in_features
            self.model.classifier[1] = torch.nn.Linear(num_features, len(self.class_labels))
            
            # Load the trained weights
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
                
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✓ Model loaded successfully from {self.model_path}")
            print(f"✓ Running on device: {self.device}")
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            sys.exit(1)
    
    def _setup_transforms(self):
        """Set up image preprocessing transforms"""
        self.transform = transforms.Compose([
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image_path):
        """
        Preprocess an image for classification
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image tensor
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            return tensor, image
        except Exception as e:
            print(f"✗ Error preprocessing image {image_path}: {e}")
            return None, None
    
    def classify_image(self, image_path, top_k=3):
        """
        Classify a single image
        
        Args:
            image_path: Path to the image file
            top_k: Number of top predictions to return
            
        Returns:
            List of (class, probability) tuples
        """
        tensor, original_image = self.preprocess_image(image_path)
        if tensor is None:
            return []
        
        with torch.no_grad():
            infer_start = time.perf_counter()
            outputs = self.model(tensor)
            probabilities = F.softmax(outputs[0], dim=0)
            infer_end = time.perf_counter()
            print(f"⏱️  Inference time: {infer_end - infer_start:.3f}s")
            
            # Get top-k predictions
            top_prob, top_indices = torch.topk(probabilities, min(top_k, len(self.class_labels)))
            
            results = []
            for i in range(len(top_indices)):
                class_idx = top_indices[i].item()
                prob = top_prob[i].item()
                class_name = self.class_labels[class_idx]
                results.append((class_name, prob))
            
            return results
    
    def classify_from_camera(self):
        """Classify images from webcam"""
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("✗ Cannot access camera")
            return
        
        print("📸 Camera opened. Press 'q' to quit, 'c' to capture and classify")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Cannot read frame from camera")
                break
            
            # Display frame when GUI backend available, else skip
            if hasattr(cv2, "imshow"):
                try:
                    cv2.imshow('Camera - Press c to classify, q to quit', frame)
                except cv2.error as exc:
                    print(f"⚠️  OpenCV window display unavailable: {exc}")
                    print("⚠️  Continuing without live preview. Press 'c' to capture, 'q' to quit.")
                    # Remove imshow to prevent repeated errors
                    setattr(cv2, "imshow", lambda *args, **kwargs: None)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Save frame temporarily and classify
                temp_path = 'temp_camera_capture.jpg'
                capture_start = time.perf_counter()
                cv2.imwrite(temp_path, frame)
                capture_end = time.perf_counter()
                print(f"⏱️  Frame saved in {capture_end - capture_start:.3f}s")

                classify_start = time.perf_counter()
                results = self.classify_image(temp_path, top_k=3)
                classify_end = time.perf_counter()
                print(f"⏱️  Classification pipeline: {classify_end - classify_start:.3f}s")
                if results:
                    print(f"\n🎯 Classification Results:")
                    for class_name, prob in results:
                        print(f"   {class_name}: {prob:.3f} ({prob*100:.1f}%)")
                
                # Clean up
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Classify office objects using trained EfficientNet model')
    parser.add_argument('--image', type=str, help='Path to image file to classify')
    parser.add_argument('--camera', action='store_true', help='Use webcam for classification')
    parser.add_argument('--model', type=str, default='model/best_efficientnet_model.pth', 
                       help='Path to model file')
    parser.add_argument('--top-k', type=int, default=3, help='Number of top predictions to show')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], help='Force device (auto-detect if not specified)')
    
    args = parser.parse_args()
    
    # Check if at least one input method is specified
    if not args.image and not args.camera:
        print("Please specify either --image or --camera")
        print("Usage: python classify_image.py --image path/to/image.jpg")
        print("       python classify_image.py --camera")
        sys.exit(1)
    
    # Initialize classifier
    classifier = ImageClassifier(model_path=args.model, device=args.device)
    
    if args.image:
        # Classify single image
        if not os.path.exists(args.image):
            print(f"✗ Image file not found: {args.image}")
            sys.exit(1)
        
        print(f"🖼️  Classifying image: {args.image}")
        results = classifier.classify_image(args.image, top_k=args.top_k)
        
        if results:
            print(f"\n🎯 Top {len(results)} predictions:")
            for i, (class_name, prob) in enumerate(results, 1):
                print(f"{i}. {class_name}: {prob:.3f} ({prob*100:.1f}%)")
        else:
            print("✗ Failed to classify image")
    
    elif args.camera:
        # Use camera
        classifier.classify_from_camera()

if __name__ == "__main__":
    main()
