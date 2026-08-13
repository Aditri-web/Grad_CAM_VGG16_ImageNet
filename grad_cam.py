# -*- coding: utf-8 -*-
"""
Grad-CAM & Guided Grad-CAM Implementation for VGG16 Pretrained on ImageNet (ILSVRC)
Based on: 'Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization'
by Ramprasaath R. Selvaraju et al. (ICCV 2017)
"""

import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
import requests

# Set device (CPU or MPS/CUDA if available)
if torch.backends.mps.is_available():
    device = torch.device('mps')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Standard ImageNet normalization parameters (matching paper)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def load_vgg16_model():
    """
    Load off-the-shelf VGG-16 pretrained on ImageNet (1,000 classes).
    Disables in-place operations on all ReLU layers to avoid autograd graph issues.
    """
    weights = models.VGG16_Weights.IMAGENET1K_V1
    model = models.vgg16(weights=weights).to(device)
    model.eval()

    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False

    return model


class GradCAM:
    """
    Implementation of Grad-CAM (Selvaraju et al., 2017)
    
    Formula:
      L^c_Grad-CAM = ReLU( sum_k (alpha_k^c * A^k) )
      alpha_k^c = (1/Z) * sum_i sum_j ( d y^c / d A^k_{i,j} )
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.forward_hook = target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.clone().detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].clone().detach()

    def generate_cam(self, input_tensor, target_class=None):
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1.0

        output.backward(gradient=one_hot, retain_graph=True)

        # Global Average Pooling of gradients (alpha_k^c)
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        # Weighted combination of feature maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        # Apply ReLU to keep positive contributions
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, target_class, output

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


class GuidedBackprop:
    """
    Guided Backpropagation (Springenberg et al. 2014)
    Computes fine-grained pixel-level saliency map.
    """
    def __init__(self, model):
        self.model = model
        self.forward_relu_outputs = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.forward_relu_outputs.append(output)

        def backward_hook(module, grad_in, grad_out):
            relu_output = self.forward_relu_outputs.pop()
            # Positive gradient of positive forward activation
            gate_forward = (relu_output > 0).float()
            gate_backward = (grad_out[0] > 0).float()
            guided_grad = gate_forward * gate_backward * grad_out[0]
            return (guided_grad,)

        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                self.hooks.append(module.register_forward_hook(forward_hook))
                self.hooks.append(module.register_full_backward_hook(backward_hook))

    def generate_gradients(self, input_tensor, target_class=None):
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1.0

        output.backward(gradient=one_hot)

        gradients = input_tensor.grad.detach().cpu().numpy()[0]
        gradients = np.transpose(gradients, (1, 2, 0))
        return gradients

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()


class GuidedGradCAM:
    """
    Guided Grad-CAM (Selvaraju et al. 2017)
    Guided Grad-CAM = Guided Backprop * Grad-CAM (upsampled)
    """
    def __init__(self, model, target_layer):
        self.grad_cam = GradCAM(model, target_layer)
        self.guided_backprop = GuidedBackprop(model)

    def generate(self, input_tensor, target_class=None):
        cam, target_class, _ = self.grad_cam.generate_cam(input_tensor, target_class)
        gb = self.guided_backprop.generate_gradients(input_tensor, target_class)

        cam_3d = np.repeat(cam[:, :, np.newaxis], 3, axis=2)
        guided_gradcam = gb * cam_3d

        guided_gradcam -= guided_gradcam.min()
        if guided_gradcam.max() > 1e-8:
            guided_gradcam /= guided_gradcam.max()

        return guided_gradcam, cam, target_class

    def remove_hooks(self):
        self.grad_cam.remove_hooks()
        self.guided_backprop.remove_hooks()


def preprocess_image(image_input):
    """
    Load image from path or URL and preprocess for VGG16.
    Returns:
        input_tensor: (1, 3, 224, 224) torch Tensor on device
        original_img: (224, 224, 3) numpy RGB image in range [0, 1]
    """
    if isinstance(image_input, str):
        if image_input.startswith('http://') or image_input.startswith('https://'):
            headers = {'User-Agent': 'Mozilla/5.0'}
            resp = requests.get(image_input, headers=headers)
            img = Image.open(BytesIO(resp.content)).convert('RGB')
        else:
            img = Image.open(image_input).convert('RGB')
    else:
        img = image_input.convert('RGB')

    original_img = np.array(img.resize((224, 224))) / 255.0
    input_tensor = preprocess_transform(img).unsqueeze(0).to(device)

    return input_tensor, original_img


def visualize_paper_results(original_img, cam, guided_gradcam, class_name, confidence, save_path=None):
    """
    Create 4-panel figure matching Selvaraju et al. (ICCV 2017) paper:
    [ Original Image | Grad-CAM Heatmap | Grad-CAM Overlay | Guided Grad-CAM ]
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

    superimposed = heatmap * 0.4 + original_img * 0.6
    superimposed = np.clip(superimposed, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title(f'Grad-CAM Heatmap\n{class_name}', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(superimposed)
    axes[2].set_title(f'Grad-CAM Overlay\nConf: {confidence:.2%}', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    axes[3].imshow(guided_gradcam)
    axes[3].set_title('Guided Grad-CAM\n(High-Res Discriminative)', fontsize=12, fontweight='bold')
    axes[3].axis('off')

    plt.suptitle('Selvaraju et al. (ICCV 2017) Grad-CAM Visual Explanation (VGG16)', fontsize=14, fontweight='bold', y=1.03)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"🖼️ Saved visualization panel to: {save_path}")

    plt.close()


def run_single_gradcam(image_path, target_class=None, save_path=None):
    model = load_vgg16_model()
    target_layer = model.features[28]  # VGG16 conv5_3 layer

    input_tensor, original_img = preprocess_image(image_path)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    if target_class is None:
        target_class = pred_class

    guided_gradcam_engine = GuidedGradCAM(model, target_layer)
    guided_gradcam, cam, target_class = guided_gradcam_engine.generate(input_tensor, target_class)
    guided_gradcam_engine.remove_hooks()

    class_name = f"Class {target_class}"
    try:
        from dataset_utils import load_imagenet_class_index
        idx_map = load_imagenet_class_index()
        if target_class in idx_map:
            class_name = idx_map[target_class][1]
    except Exception:
        pass

    visualize_paper_results(original_img, cam, guided_gradcam, class_name, confidence, save_path=save_path)

    return cam, guided_gradcam, target_class, confidence


if __name__ == "__main__":
    print("🚀 Initializing VGG16 Grad-CAM Engine...")
    model = load_vgg16_model()
    print(f"✅ VGG16 loaded on device: {device}")
    print(f"📊 Target Convolutional Layer (conv5_3): {model.features[28]}")
