import os
import sys
import re
import requests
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
        provider: Optional provider name (e.g., "wavespeed", "replicate")
                  If None, will read from VIDEO_PROVIDER env var or use default
    
    Returns:
        InferenceClient instance
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set!")
    
    # Get provider from parameter, env var, or default
    if provider is None:
        provider = os.getenv("VIDEO_PROVIDER")
    
    # Create client with provider if specified
    if provider:
        return InferenceClient(provider=provider, api_key=token)
    else:
        return InferenceClient(api_key=token)


def generate_timestamped_filename(base_name="output_video", extension="mp4"):
    """
    Generate a timestamped filename for the video output.
    
    Args:
        base_name: Base filename (without extension)
        extension: File extension (default: "mp4")
    
    Returns:
        Timestamped filename
    """
    timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-").replace("T", "_")[:-5]
    return f"{base_name}_{timestamp}.{extension}"


def generate_video(prompt, output_path=None):
    """
    Generate a video from text using Hugging Face providers.
    
    Args:
        prompt: The text prompt to generate video from
        output_path: Optional path to save the video file (if not provided, generates timestamped name)
    
    Returns:
        The generated video bytes
    """
    try:
        # Get configuration from environment variables
        video_model = os.getenv("VIDEO_MODEL", "Wan-AI/Wan2.2-T2V-A14B")
        video_provider = os.getenv("VIDEO_PROVIDER")  # None if not set
        
        print(f'Generating video from prompt: "{prompt}"')
        print(f'Using model: {video_model}')
        if video_provider:
            print(f'Using provider: {video_provider}')
        print("This may take a while...")

        # Create client with provider (matching HF example)
        # Provider is optional - only pass if specified
        client = get_client(provider=video_provider if video_provider else None)
        
        # Use text-to-video inference (matching HF example format)
        video = client.text_to_video(
            prompt,
            model=video_model,
        )

        print("Video generated successfully!")
        print(f"Video type: {type(video)}")
        
        # Convert video to bytes for consistent handling
        if isinstance(video, bytes):
            video_bytes = video
        elif hasattr(video, 'content'):
            video_bytes = video.content
        elif hasattr(video, 'read'):
            video_bytes = video.read()
        else:
            video_bytes = bytes(video) if not isinstance(video, bytes) else video
        
        # Get video size
        video_size_mb = len(video_bytes) / 1024 / 1024
        print(f"Video size: {video_size_mb:.2f} MB")

        # Generate output path with timestamp if not provided
        if not output_path:
            output_path = generate_timestamped_filename()
        else:
            # If outputPath is provided but doesn't have extension, add .mp4
            path_obj = Path(output_path)
            if not path_obj.suffix:
                output_path = f"{output_path}.mp4"
            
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

        # Save video to file
        with open(output_path, 'wb') as f:
            f.write(video_bytes)
        print(f"Video saved to: {output_path}")

        return video_bytes
    except Exception as error:
        print(f"Error generating video: {error}")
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
        print("  VIDEO_MODEL=Wan-AI/Wan2.2-T2V-A14B  # Optional, defaults to this")
        print("  VIDEO_PROVIDER=wavespeed  # Optional (e.g., wavespeed, replicate)")
        sys.exit(1)

    # Example usage
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A young man walking on the street"
    output_file = sys.argv[2] if len(sys.argv) > 2 else None  # Will generate timestamped name if not provided

    try:
        video = generate_video(prompt, output_file)
        print("\n✅ Video generation completed!")
    except Exception as error:
        print(f"\n❌ Failed to generate video: {error}")
        sys.exit(1)


# Run if this file is executed directly (not imported)
if __name__ == "__main__":
    main()
