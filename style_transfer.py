"""
Neural Style Transfer Implementation
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class StyleTransfer:
    """Neural Style Transfer using VGG19."""
    
    def __init__(self, device=None):
        """Initialize style transfer."""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load VGG19
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.model = vgg.to(self.device).eval()
        
        # Freeze parameters
        for param in self.model.parameters():
            param.requires_grad_(False)
        
        print(f"Style Transfer initialized on {self.device}")
    
    def load_image(self, image_path, max_size=512):
        """Load and preprocess image."""
        image = Image.open(image_path).convert('RGB')
        
        # Resize
        size = max_size if max(image.size) > max_size else max(image.size)
        transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        image = transform(image).unsqueeze(0)
        return image.to(self.device)
    
    def transfer_style(self, content_image, style_image, alpha=0.7, num_steps=300):
        """
        Transfer style from style_image to content_image.
        
        Args:
            content_image: Path to content image
            style_image: Path to style image
            alpha: Style weight (0-1)
            num_steps: Optimization steps
            
        Returns:
            Stylized image tensor
        """
        # Load images
        content = self.load_image(content_image)
        style = self.load_image(style_image)
        
        # Start with content image
        target = content.clone().requires_grad_(True)
        
        # Optimizer
        optimizer = torch.optim.Adam([target], lr=0.003)
        
        print(f"Transferring style... (this may take a while)")
        
        for step in range(num_steps):
            # Extract features
            target_features = self.get_features(target)
            content_features = self.get_features(content)
            style_features = self.get_features(style)
            
            # Compute losses
            content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2']) ** 2)
            
            style_loss = 0
            for layer in ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']:
                target_gram = self.gram_matrix(target_features[layer])
                style_gram = self.gram_matrix(style_features[layer])
                layer_loss = torch.mean((target_gram - style_gram) ** 2)
                style_loss += layer_loss
            
            # Total loss
            total_loss = alpha * style_loss + (1 - alpha) * content_loss
            
            # Optimize
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            if step % 50 == 0:
                print(f"Step {step}/{num_steps}, Loss: {total_loss.item():.4f}")
        
        return target
    
    def get_features(self, image):
        """Extract features from VGG layers."""
        features = {}
        x = image
        
        layers = {
            '0': 'conv1_1',
            '5': 'conv2_1',
            '10': 'conv3_1',
            '19': 'conv4_1',
            '21': 'conv4_2',
            '28': 'conv5_1'
        }
        
        for name, layer in self.model._modules.items():
            x = layer(x)
            if name in layers:
                features[layers[name]] = x
        
        return features
    
    def gram_matrix(self, tensor):
        """Compute Gram matrix for style representation."""
        b, c, h, w = tensor.size()
        tensor = tensor.view(c, h * w)
        gram = torch.mm(tensor, tensor.t())
        return gram
    
    def save_image(self, tensor, filename):
        """Save tensor as image."""
        image = tensor.cpu().clone().detach()
        image = image.squeeze(0)
        
        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = image * std + mean
        image = torch.clamp(image, 0, 1)
        
        # Convert to PIL
        image = transforms.ToPILImage()(image)
        image.save(filename)
        print(f"Saved result to {filename}")


if __name__ == "__main__":
    print("Neural Style Transfer Module")
    print("Usage: st = StyleTransfer()")
    print("       result = st.transfer_style('content.jpg', 'style.jpg')")

