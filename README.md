# HF Inference Providers

A Python toolkit for using Hugging Face Inference Providers for various AI tasks including video generation, image generation, embeddings, and chat completions.

## Features

- 🎥 **Video Generation** - Generate videos from text prompts
- 🖼️ **Image Generation** - Generate images from text prompts
- 🔢 **Embeddings** - Generate text embeddings
- 💬 **Chat Completions** - Interactive chat completions using OpenAI-compatible API

## Installation

1. Clone this repository:
```bash
git clone https://github.com/Octavious/HF-InferenceProviders.git
cd HF-InferenceProviders
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file (copy from `.env.example`):
```bash
cp .env.example .env
```

4. Add your Hugging Face token to `.env`:
```
HF_TOKEN=your_huggingface_token_here
```

## Configuration

Edit the `.env` file to configure models and providers for each task:

```env
# Hugging Face Configuration
HF_TOKEN=your_huggingface_token_here

# Video Generation Settings
VIDEO_MODEL=Wan-AI/Wan2.2-T2V-A14B
VIDEO_PROVIDER=wavespeed

# Image Generation Settings
IMAGE_MODEL=Qwen/Qwen-Image-2512
IMAGE_PROVIDER=fal-ai

# Embeddings Generation Settings
EMBEDDING_MODEL=intfloat/multilingual-e5-large
EMBEDDING_PROVIDER=hf-inference

# Chat Completion Settings
CHAT_MODEL=moonshotai/Kimi-K2-Thinking:novita
```

## Usage

### Video Generation
```bash
python video.py "A young man walking on the street" [optional_output_path]
```

### Image Generation
```bash
python Image.py "Astronaut riding a horse" [optional_output_path]
```

### Embeddings
```bash
python Embeddings.py "Today is a sunny day and I will get some ice cream." [optional_output_path]
```

### Chat Completions
```bash
python Chat.py "What is the capital of France?" [optional_output_path]
```

## Output Files

- Videos are saved as `.mp4` files
- Images are saved as `.png` files
- Embeddings are saved as `.json` or `.npy` files
- Chat completions are saved as `.md` (markdown) files

All output files are automatically timestamped to prevent overwrites.

## Requirements

- Python 3.8+
- huggingface-hub>=0.20.0
- python-dotenv>=1.0.0
- requests>=2.31.0
- Pillow>=10.0.0
- numpy>=1.24.0
- openai>=1.0.0

## License

This project is open source and available for use.
