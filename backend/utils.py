from PIL import Image
import numpy as np

def preprocess_image(image, img_size=48):
    # Convert image to grayscale
    image = image.convert('L')

    # Resize image
    image = image.resize((img_size, img_size))

    # Convert to numpy array
    image_array = np.array(image)

    # Normalize
    image_array = image_array / 255.0

    # Reshape for model
    image_array = image_array.reshape(1, img_size, img_size, 1)

    return image_array