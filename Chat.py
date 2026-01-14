import os
import sys
import re
from datetime import datetime
from pathlib import Path
from openai import OpenAI

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

def get_client():
    """
    Get or create the OpenAI client configured for Hugging Face router API.
    
    Returns:
        OpenAI client instance
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set!")
    
    # Create OpenAI client with Hugging Face router API (matching HF example)
    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=token,
    )
    return client


def generate_timestamped_filename(base_name="output_chat", extension="md"):
    """
    Generate a timestamped filename for the chat completion output.
    
    Args:
        base_name: Base filename (without extension)
        extension: File extension (default: "md")
    
    Returns:
        Timestamped filename
    """
    timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-").replace("T", "_")[:-5]
    return f"{base_name}_{timestamp}.{extension}"


def generate_chat_completion(messages, output_path=None, model=None):
    """
    Generate a chat completion using Hugging Face providers.
    
    Args:
        messages: List of message dictionaries with "role" and "content" keys
                  Example: [{"role": "user", "content": "What is the capital of France?"}]
        output_path: Optional path to save the completion (if not provided, generates timestamped name)
        model: Optional model name (if not provided, reads from CHAT_MODEL env var)
    
    Returns:
        The chat completion response
    """
    try:
        # Get configuration from environment variables
        if model is None:
            chat_model = os.getenv("CHAT_MODEL", "moonshotai/Kimi-K2-Thinking:novita")
        else:
            chat_model = model
        
        print(f'Generating chat completion with model: {chat_model}')
        print(f'Number of messages: {len(messages)}')
        print("This may take a while...")

        # Create client (matching HF example)
        client = get_client()
        
        # Create chat completion (matching HF example format)
        completion = client.chat.completions.create(
            model=chat_model,
            messages=messages,
        )

        print("Chat completion generated successfully!")
        
        # Extract the response message
        response_message = completion.choices[0].message
        print(f"Response role: {response_message.role}")
        print(f"Response content: {response_message.content[:100]}..." if len(response_message.content) > 100 else f"Response content: {response_message.content}")

        # Generate output path with timestamp if not provided
        if not output_path:
            output_path = generate_timestamped_filename()
        else:
            # If outputPath is provided but doesn't have extension, add .md
            path_obj = Path(output_path)
            if not path_obj.suffix:
                output_path = f"{output_path}.md"
            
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

        # Save completion to markdown file
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# Chat Completion\n\n")
            f.write(f"**Generated:** {timestamp_str}\n\n")
            f.write(f"**Model:** `{chat_model}`\n\n")
            
            # Write conversation messages
            f.write("## Conversation\n\n")
            for i, msg in enumerate(messages, 1):
                role_emoji = "👤" if msg["role"] == "user" else "🤖" if msg["role"] == "assistant" else "⚙️"
                f.write(f"### {role_emoji} {msg['role'].capitalize()} (Message {i})\n\n")
                f.write(f"{msg['content']}\n\n")
            
            # Write response
            f.write("## Response\n\n")
            f.write(f"### {response_message.role.capitalize()}\n\n")
            f.write(f"{response_message.content}\n\n")
            
            # Write usage statistics if available
            if completion.usage:
                f.write("## Usage Statistics\n\n")
                f.write(f"- **Prompt Tokens:** {completion.usage.prompt_tokens}\n")
                f.write(f"- **Completion Tokens:** {completion.usage.completion_tokens}\n")
                f.write(f"- **Total Tokens:** {completion.usage.total_tokens}\n\n")
            
            # Write metadata
            f.write("## Metadata\n\n")
            f.write(f"- **Completion ID:** `{completion.id}`\n")
            f.write(f"- **Created:** {datetime.fromtimestamp(completion.created).strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Object Type:** `{completion.object}`\n")
        
        print(f"Chat completion saved to: {output_path}")

        return completion
    except Exception as error:
        print(f"Error generating chat completion: {error}")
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
        print("  CHAT_MODEL=moonshotai/Kimi-K2-Thinking:novita  # Optional, defaults to this")
        sys.exit(1)

    # Example usage
    # Get prompt from command line or use default
    user_prompt = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    output_file = sys.argv[2] if len(sys.argv) > 2 else None  # Will generate timestamped name if not provided

    # Create messages list
    messages = [
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    try:
        completion = generate_chat_completion(messages, output_file)
        print("\n✅ Chat completion generated!")
        print(f"\nResponse: {completion.choices[0].message.content}")
    except Exception as error:
        print(f"\n❌ Failed to generate chat completion: {error}")
        sys.exit(1)


# Run if this file is executed directly (not imported)
if __name__ == "__main__":
    main()
