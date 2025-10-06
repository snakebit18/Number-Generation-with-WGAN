import torch
import gradio as gr
import torchvision
from torchvision.utils import make_grid
from torchvision.transforms import ToPILImage

# Load the pre-trained generator model
gen_model = torch.load('model/gen_model_wgan.pth',weights_only=False)
gen_model.eval()

# Function to generate an image from a random distribution
def generate_image():
    # Generate a random noise vector of size 100
    noise = torch.randn(1, 100, 1, 1).to('cpu')  # Shape: (batch_size, latent_dim, 1, 1)
    
    # Generate an image using the generator model
    with torch.no_grad():
        generated_image = gen_model(noise).squeeze(0)  # Remove batch dimension
    
    # Convert the generated image to a PIL image
    to_pil = ToPILImage()
    pil_image = to_pil((generated_image + 1) / 2)  # Normalize to [0, 1]
    pil_image = pil_image.convert("RGB")
    pil_image = torchvision.transforms.functional.resize(pil_image, (64, 64))  # Resize to 64x64
    return pil_image

# Set up the Gradio interface
iface = gr.Interface(
    fn=generate_image,
    inputs=None,  # No input required
    outputs=gr.Image(type="pil"),
    title="WGAN Image Generator",
    description="Click the button to generate an image using the WGAN generator model.",
    live=False
)

if __name__ == "__main__":
    iface.launch()