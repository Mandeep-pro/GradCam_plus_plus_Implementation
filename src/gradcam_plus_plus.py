
import torch
import torch.nn.functional as F


class GradCAMPlusPlus:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(
            self.save_activation
        )

        self.target_layer.register_forward_hook(
            self.register_gradient_hook
        )

    def save_activation(self, module, input, output):

        self.activations = output

    def register_gradient_hook(self, module, input, output):

        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):

        self.gradients = gradient

    def calculate_alpha(self):

        gradients_squared = self.gradients ** 2
        gradients_cubed = self.gradients ** 3

        sum_activations = torch.sum(
            self.activations * gradients_cubed,
            dim=(2, 3),
            keepdim=True
        )

        denominator = (
            2 * gradients_squared + sum_activations
        )

        denominator = torch.where(
            denominator != 0,
            denominator,
            torch.ones_like(denominator)
        )

        alpha = gradients_squared / denominator

        return alpha

    def generate_heatmap(self, image, class_idx=None):

        self.model.eval()
        self.model.zero_grad()

        output = self.model(image)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[:, class_idx]

        score.backward()

        alpha = self.calculate_alpha()

        weights = torch.sum(
            alpha * F.relu(self.gradients),
            dim=(2, 3),
            keepdim=True
        )

        heatmap = torch.sum(
            weights * self.activations,
            dim=1
        )

        heatmap = F.relu(heatmap)

        heatmap = F.interpolate(
            heatmap.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        heatmap = heatmap.squeeze()

        heatmap -= heatmap.min()
        heatmap /= heatmap.max() + 1e-8

        return heatmap.detach(), class_idx
