
import matplotlib.pyplot as plt
from PIL import Image

image_path = "outputs/gradcam/bus_0004-l_gradcam.png"

image = Image.open(image_path)

plt.figure(figsize=(12, 5))
plt.imshow(image)
plt.axis("off")
plt.title("Grad-CAM++ Visualization")

plt.show()
