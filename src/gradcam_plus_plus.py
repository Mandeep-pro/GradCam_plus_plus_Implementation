
import torch


class GradCAMPlusPlus:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self._target_output = None

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(module, input, output):

            if not isinstance(output, torch.Tensor) or output.ndim != 4:
                raise ValueError("The target layer must return a 4D tensor.")

            if not output.requires_grad:
                output.requires_grad_(True)

            self.activations = output.detach()
            self._target_output = output

            output.register_hook(self.save_gradient)

        self.target_layer.register_forward_hook(forward_hook)

    def save_gradient(self, grad):

        self.gradients = grad.detach()

    def calculate_alpha(self):

        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError(
                "Gradients and activations are unavailable; call generate first."
            )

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

        if self.gradients is None:
            raise RuntimeError(
                "Gradients are unavailable; call generate first."
            )

        positive_gradients = torch.relu(self.gradients)

        weights = alpha * positive_gradients

        weights = torch.sum(
            weights,
            dim=(2, 3),
            keepdim=True
        )

        return weights

    def generate_heatmap(self, alpha):

        if self.activations is None:
            raise RuntimeError(
                "Activations are unavailable; call generate first."
            )

        weights = self.calculate_weights(alpha)

        heatmap = torch.sum(
            weights * self.activations,
            dim=1
        )

        heatmap = torch.relu(heatmap)

        heatmap = heatmap.flatten(start_dim=1)
        heatmap = heatmap - heatmap.min(dim=1, keepdim=True).values
        heatmap = heatmap / (
            heatmap.max(dim=1, keepdim=True).values + 1e-8
        )
        heatmap = heatmap.reshape(
            self.activations.shape[0],
            self.activations.shape[2],
            self.activations.shape[3],
        )

        return heatmap

    def generate(self, input_tensor, class_index=None):

        self.gradients = None
        self.activations = None
        self._target_output = None

        with torch.enable_grad():
            output = self.model(input_tensor)

            if not isinstance(output, torch.Tensor) or output.ndim != 2:
                raise ValueError("The model must return 2D class scores.")

            batch_size, class_count = output.shape
            if batch_size == 0 or class_count == 0:
                raise ValueError(
                    "The model must return scores for a non-empty batch."
                )

            if class_index is None:
                class_indices = output.argmax(dim=1)
            else:
                class_indices = torch.as_tensor(
                    class_index, device=output.device
                )
                if class_indices.ndim == 0:
                    class_indices = class_indices.expand(batch_size)
                elif (
                    class_indices.ndim != 1
                    or class_indices.numel() != batch_size
                ):
                    raise ValueError(
                        "class_index must be a scalar or one index per input."
                    )

                if (
                    class_indices.dtype == torch.bool
                    or class_indices.is_floating_point()
                    or class_indices.is_complex()
                ):
                    raise TypeError("class_index values must be integers.")
                class_indices = class_indices.to(dtype=torch.long)

                if torch.any(class_indices < 0) or torch.any(
                    class_indices >= class_count
                ):
                    raise IndexError(
                        "class_index is outside the model's output range."
                    )

            score = output.gather(1, class_indices.reshape(-1, 1)).sum()

            if self._target_output is None:
                raise RuntimeError(
                    "The target layer was not reached during the forward pass."
                )

            torch.autograd.grad(score, self._target_output)
            self._target_output = None

        alpha = self.calculate_alpha()

        heatmap = self.generate_heatmap(alpha)

        if batch_size == 1:
            class_indices = int(class_indices[0].item())

        return heatmap, class_indices
