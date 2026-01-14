import os
import sys
import re
from datetime import datetime
from pathlib import Path
from huggingface_hub import InferenceClient

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

def get_client(provider=None):
    """
    Get or create the Hugging Face Inference client.
    
    Args:
        provider: Optional provider name (e.g., "fal-ai", "replicate")
                  If None, will read from IMAGE_PROVIDER env var or use default
    
    Returns:
        InferenceClient instance
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set!")
    
    # Get provider from parameter, env var, or default
    if provider is None:
        provider = os.getenv("IMAGE_PROVIDER")
    
    # Create client with provider if specified
    if provider:
        return InferenceClient(provider=provider, api_key=token)
    else:
        return InferenceClient(api_key=token)


def generate_timestamped_filename(base_name="output_image", extension="png"):
    """
    Generate a timestamped filename for the image output.
    
    Args:
        base_name: Base filename (without extension)
        extension: File extension (default: "png")
    
    Returns:
        Timestamped filename
    """
    timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-").replace("T", "_")[:-5]
    return f"{base_name}_{timestamp}.{extension}"


def generate_image(prompt, output_path=None):
    """
    Generate an image from text using Hugging Face providers.
    
    Args:
        prompt: The text prompt to generate image from
        output_path: Optional path to save the image file (if not provided, generates timestamped name)
    
    Returns:
        The generated PIL.Image object
    """
    try:
        # Get configuration from environment variables
        image_model = os.getenv("IMAGE_MODEL", "Qwen/Qwen-Image-2512")
        image_provider = os.getenv("IMAGE_PROVIDER")  # None if not set
        
        print(f'Generating image from prompt: "{prompt}"')
        print(f'Using model: {image_model}')
        if image_provider:
            print(f'Using provider: {image_provider}')
        print("This may take a while...")

        # Create client with provider (matching HF example)
        # Provider is optional - only pass if specified
        client = get_client(provider=image_provider if image_provider else None)
        
        # Use text-to-image inference (matching HF example format)
        image = client.text_to_image(
            prompt,
            model=image_model,
        )

        print("Image generated successfully!")
        print(f"Image type: {type(image)}")
        
        # Get image size if it's a PIL.Image
        if hasattr(image, 'size'):
            print(f"Image size: {image.size[0]}x{image.size[1]} pixels")
        if hasattr(image, 'format'):
            print(f"Image format: {image.format}")

        # Generate output path with timestamp if not provided
        if not output_path:
            output_path = generate_timestamped_filename()
        else:
            # If outputPath is provided but doesn't have extension, add .png
            path_obj = Path(output_path)
            if not path_obj.suffix:
                output_path = f"{output_path}.png"
            
            # Add timestamp to the filename (before extension) if it doesn't already have one
            path_obj = Path(output_path)
            ext = path_obj.suffix
            base_name = path_obj.stem
            dir_path = path_obj.parent
            
            # Check if filename already contains a timestamp pattern (YYYY-MM-DD_HH-MM-SS)
            timestamp_pattern = r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}'
            if not re.search(timestamp_pattern, base_name):
                timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-").replace("T", "_")[:-5]
                timestamped_base = f"{base_name}_{timestamp}"
                if dir_path and str(dir_path) != ".":
                    output_path = str(dir_path / f"{timestamped_base}{ext}")
                else:
                    output_path = f"{timestamped_base}{ext}"

        # Save image to file
        # PIL.Image.save() method
        if hasattr(image, 'save'):
            # Determine format from extension
            output_format = Path(output_path).suffix[1:].upper() if Path(output_path).suffix else 'PNG'
            if output_format not in ['PNG', 'JPEG', 'JPG', 'WEBP']:
                output_format = 'PNG'
            
            image.save(output_path, format=output_format)
            print(f"Image saved to: {output_path}")
        else:
            # Fallback: try to convert to bytes and save
            if hasattr(image, 'tobytes'):
                with open(output_path, 'wb') as f:
                    f.write(image.tobytes())
                print(f"Image saved to: {output_path}")
            else:
                raise ValueError(f"Cannot save image of type {type(image)}")

        return image
    except Exception as error:
        print(f"Error generating image: {error}")
        raise


def main():
    """Main execution function."""
    # Check if required environment variables are set
    missing_vars = []
    if not os.getenv("HF_TOKEN"):
        missing_vars.append("HF_TOKEN")
    
    if missing_vars:
        print("Error: Required environment variables are not set!")
        print(f"Missing: {', '.join(missing_vars)}")
        print("\nPlease create a .env file in the project directory with:")
        print("  HF_TOKEN=your_token_here")
        print("  IMAGE_MODEL=Qwen/Qwen-Image-2512  # Optional, defaults to this")
        print("  IMAGE_PROVIDER=fal-ai  # Optional (e.g., fal-ai, replicate)")
        sys.exit(1)

    # Example usage
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Astronaut riding a horse"
    output_file = sys.argv[2] if len(sys.argv) > 2 else None  # Will generate timestamped name if not provided

    try:
        image = generate_image(prompt, output_file)
        print("\n✅ Image generation completed!")
    except Exception as error:
        print(f"\n❌ Failed to generate image: {error}")
        sys.exit(1)


# Run if this file is executed directly (not imported)
if __name__ == "__main__":
    main()
