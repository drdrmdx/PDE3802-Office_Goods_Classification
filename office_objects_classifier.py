import torch.nn.functional as F
from torchvision import transforms, models
import torch
import sys
import os


CLASS_LABELS = ['book', 'bottle', 'chair', 'keyboard', 'mouse', 'mug', 'pen', 'phone', 'stapler']


class OfficeObjectsClassifier:
    def __init__(self, model_path="model/best_efficientnet_model.pth"):
        # check if gpu or cpu is to be used, try to default to gpu/cuda if available
        self.class_labels = CLASS_LABELS
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)         # load real model
        self._setup_transforms()


    def _load_model(self, model_path):
        """Load the trained EfficientNet model"""
        print("Loading model...")
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")

            # Load the model architecture (EfficientNet-B4 as in training)
            model = models.efficientnet_b4(weights=None)
            
            # Modify the classifier for the 9 classes selected
            num_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(num_features, len(self.class_labels))
            
            # Load the trained weights
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
                
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            
            print(f"Model loaded successfully from {model_path}")
            print(f"Running on device: {self.device}")
            return model
            
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)


    def _setup_transforms(self):
        """
        Set up image preprocessing transforms to match model training
        Resize image shape to (224, 224) as in training set
        Converts PIL image to a tensor of shape (3, 224, 224)
        Normalize using ImageNet defined mean and std deviation
        """
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    
    def preprocess_image(self, image):
        """
        Preprocess an image for classification
        
        Args:
            image: PIL image file
            
        Returns:
            Preprocessed image tensor
        """
        try:
            # preprocess image and transform to tensor
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            return tensor
        except Exception as e:
            print(f"✗ Error preprocessing image: {e}")
            return None

    
    def classify_image(self, image):
        """
        Classify a single image file
        
        Args:
            image: rgb image file
            
        Returns:
            prediction label as string
        """
        tensor = self.preprocess_image(image)
        if tensor is None:
            return "Error"
        
        try:    
            with torch.no_grad():
                outputs = self.model(tensor)
                probabilities = F.softmax(outputs[0], dim=0)
                # Get best prediction, no need to top-k for UI
                probability, index = torch.max(probabilities, dim=0)
                # find which class this corresponds to
                class_name = self.class_labels[index]
                # get the confidence score
                probability = probability.item()
                # return prediction label to display in UI
                if probability < 0.7:
                    return "Unknown"
                prediction_label = f"{class_name} ({probability*100:.2f}%)"
                return prediction_label
        except Exception as e:
            print(f"Error during prediction: {e}")
            return "Error"        

        