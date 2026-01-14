import os
import sys
import re
import json
import numpy as np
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
        provider: Optional provider name (e.g., "hf-inference", "replicate")
                  If None, will read from EMBEDDING_PROVIDER env var or use default
    
    Returns:
        InferenceClient instance
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set!")
    
    # Get provider from parameter, env var, or default
    if provider is None:
        provider = os.getenv("EMBEDDING_PROVIDER")
    
    # Create client with provider if specified
    if provider:
        return InferenceClient(provider=provider, api_key=token)
    else:
        return InferenceClient(api_key=token)


def generate_timestamped_filename(base_name="output_embeddings", extension="json"):
    """
    Generate a timestamped filename for the embeddings output.
    
    Args:
        base_name: Base filename (without extension)
        extension: File extension (default: "json")
    
    Returns:
        Timestamped filename
    """
    timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-").replace("T", "_")[:-5]
    return f"{base_name}_{timestamp}.{extension}"


def generate_embeddings(text, output_path=None):
    """
    Generate embeddings from text using Hugging Face providers.
    
    Args:
        text: The text to generate embeddings from
        output_path: Optional path to save the embeddings file (if not provided, generates timestamped name)
    
    Returns:
        The generated embeddings (numpy array or list)
    """
    try:
        # Get configuration from environment variables
        embedding_model = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
        embedding_provider = os.getenv("EMBEDDING_PROVIDER")  # None if not set
        
        print(f'Generating embeddings from text: "{text}"')
        print(f'Using model: {embedding_model}')
        if embedding_provider:
            print(f'Using provider: {embedding_provider}')
        print("This may take a while...")

        # Create client with provider (matching HF example)
        # Provider is optional - only pass if specified
        client = get_client(provider=embedding_provider if embedding_provider else None)
        
        # Use feature_extraction inference (matching HF example format)
        result = client.feature_extraction(
            text,
            model=embedding_model,
        )

        print("Embeddings generated successfully!")
        print(f"Embeddings type: {type(result)}")
        
        # Convert to numpy array if it's a list
        if isinstance(result, list):
            embeddings = np.array(result)
        elif isinstance(result, np.ndarray):
            embeddings = result
        else:
            embeddings = np.array(result)
        
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Embeddings dimension: {embeddings.shape[-1] if len(embeddings.shape) > 0 else 'N/A'}")

        # Generate output path with timestamp if not provided
        if not output_path:
            output_path = generate_timestamped_filename()
        else:
            # If outputPath is provided but doesn't have extension, add .json
            path_obj = Path(output_path)
            if not path_obj.suffix:
                output_path = f"{output_path}.json"
            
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

        # Save embeddings to file
        # Determine format from extension
        output_format = Path(output_path).suffix.lower()
        
        if output_format == '.npy':
            # Save as numpy binary format
            np.save(output_path, embeddings)
            print(f"Embeddings saved to: {output_path} (NumPy format)")
        elif output_format == '.json':
            # Save as JSON (convert to list for JSON serialization)
            embeddings_data = {
                "text": text,
                "model": embedding_model,
                "embeddings": embeddings.tolist(),
                "shape": list(embeddings.shape),
                "dimension": int(embeddings.shape[-1]) if len(embeddings.shape) > 0 else None
            }
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(embeddings_data, f, indent=2, ensure_ascii=False)
            print(f"Embeddings saved to: {output_path} (JSON format)")
        else:
            # Default to JSON
            output_path = str(Path(output_path).with_suffix('.json'))
            embeddings_data = {
                "text": text,
                "model": embedding_model,
                "embeddings": embeddings.tolist(),
                "shape": list(embeddings.shape),
                "dimension": int(embeddings.shape[-1]) if len(embeddings.shape) > 0 else None
            }
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(embeddings_data, f, indent=2, ensure_ascii=False)
            print(f"Embeddings saved to: {output_path} (JSON format)")

        return embeddings
    except Exception as error:
        print(f"Error generating embeddings: {error}")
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
        print("  EMBEDDING_MODEL=intfloat/multilingual-e5-large  # Optional, defaults to this")
        print("  EMBEDDING_PROVIDER=hf-inference  # Optional (e.g., hf-inference, replicate)")
        sys.exit(1)

    # Example usage
    text = sys.argv[1] if len(sys.argv) > 1 else "Today is a sunny day and I will get some ice cream."
    output_file = sys.argv[2] if len(sys.argv) > 2 else None  # Will generate timestamped name if not provided

    try:
        embeddings = generate_embeddings(text, output_file)
        print("\n✅ Embeddings generation completed!")
    except Exception as error:
        print(f"\n❌ Failed to generate embeddings: {error}")
        sys.exit(1)


# Run if this file is executed directly (not imported)
if __name__ == "__main__":
    main()
