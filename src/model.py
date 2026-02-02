import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np

class FeatureExtractor:
    def __init__(self, model_name="openai/clip-vit-base-patch16"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model {model_name} on {self.device}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    def extract(self, image: Image.Image) -> np.ndarray:
        """
        Extract normalized embedding from a PIL Image.
        Returns numpy array of shape (embedding_dim,).
        """
        # Ensure image is RGB
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            # Use get_image_features and handle potential return types
            outputs = self.model.get_image_features(**inputs)
            
        # Check if outputs is a Tensor or a ModelOutput object
        if hasattr(outputs, "last_hidden_state") or hasattr(outputs, "pooler_output"):
             # It seems we got a ModelOutput object (BaseModelOutputWithPooling)
             # This suggests get_image_features might be returning the raw vision model output in this version?
             # Or we are looking at a different return type.
             # Usually get_image_features returns a Tensor.
             # If it is an object, we try to find the tensor.
             if isinstance(outputs, torch.Tensor):
                 image_features = outputs
             else:
                 # If it's not a tensor but an object, try to convert or find the tensor
                 # For BaseModelOutputWithPooling, pooler_output is usually the vector
                 if hasattr(outputs, 'pooler_output'):
                     image_features = outputs.pooler_output
                 elif hasattr(outputs, 'last_hidden_state'):
                     # Global average pooling if no pooler_output
                     image_features = outputs.last_hidden_state.mean(dim=1)
                 else:
                     raise ValueError(f"Unknown output type: {type(outputs)}")
        elif isinstance(outputs, torch.Tensor):
            image_features = outputs
        else:
            # Fallback
            image_features = outputs

        # Normalize
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()
