
import torch


class GradCAMPlusPlus:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(module, input, output):

            self.activations = output.detach()

            output.register_hook(self.save_gradient)

        self.target_layer.register_forward_hook(forward_hook)

    def save_gradient(self, grad):

        self.gradients = grad.detach()

    def calculate_alpha(self):

        gradients = self.gradients
        activations = self.activations

        gradients_squared = gradients ** 2
        gradients_cubed = gradients ** 3

        sum_activations_gradients = torch.sum(
            activations * gradients_cubed,
            dim=(2, 3),
            keepdim=True
        )

        denominator = (
            2 * gradients_squared +
            sum_activations_gradients
        )

        alpha = gradients_squared / (denominator + 1e-8)

        return alpha

    def calculate_weights(self, alpha):

        positive_gradients = torch.relu(self.gradients)

        weights = alpha * positive_gradients

        weights = torch.sum(
            weights,
            dim=(2, 3),
            keepdim=True
        )

        return weights

    def generate_heatmap(self, alpha):

        weights = self.calculate_weights(alpha)

        heatmap = torch.sum(
            weights * self.activations,
            dim=1
        )

        heatmap = torch.relu(heatmap)

        heatmap = heatmap - heatmap.min()

        heatmap = heatmap / (heatmap.max() + 1e-8)

        return heatmap

    def generate(self, input_tensor, class_index=None):

        output = self.model(input_tensor)

        if class_index is None:
            class_index = output.argmax(dim=1).item()

        self.model.zero_grad()

        score = output[:, class_index].sum()

        score.backward()

        alpha = self.calculate_alpha()

        heatmap = self.generate_heatmap(alpha)

        return heatmap, class_index
