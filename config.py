"""
Configuration file for ANLP Assignment 3.
All paths reference /scratch/akr as base directory.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
# Base directory for all data, models, and outputs
BASE_DIR = Path("/scratch/akr")

# Data paths
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "evaluation"

# Model cache directory (for downloaded pre-trained models)
MODEL_CACHE_DIR = BASE_DIR / "model_cache"

# Model output directories
BART_BASELINE_DIR = OUTPUTS_DIR / "bart_baseline"
ENCODER_DECODER_DIR = OUTPUTS_DIR / "encoder_decoder"
INSTRUCTION_MODEL_DIR = OUTPUTS_DIR / "instruction_model"

# Model save directories
ENCODER_DECODER_MODEL_DIR = MODELS_DIR / "encoder_decoder"
INSTRUCTION_MODEL_MODEL_DIR = MODELS_DIR / "instruction_model"

# Evaluation directories
METRICS_DIR = EVALUATION_DIR / "metrics"
HUMAN_EVAL_DIR = EVALUATION_DIR / "human_eval"

# Model selections
ENCODER_DECODER_MODEL = "google-t5/t5-base"  # Can switch to google-t5/t5-large or google/pegasus-large
INSTRUCTION_MODEL = "meta-llama/Llama-3.2-1B-Instruct"  # Can switch to 3B variants or Qwen

# Hugging Face Hub configuration
HF_TOKEN = os.getenv("HF_TOKEN", None) 
HF_USERNAME = os.getenv("HF_USERNAME", None)  # Set this or configure in your HF account

# Repository names for HF Hub (will be created as {HF_USERNAME}/{repo_name})
ENCODER_DECODER_HF_REPO = f"{HF_USERNAME}/t5-base-xsum" if HF_USERNAME else "t5-base-xsum"
INSTRUCTION_MODEL_HF_REPO = f"{HF_USERNAME}/llama-1b-xsum" if HF_USERNAME else "llama-1b-xsum"

# Dataset configuration
DATASET_NAME = "EdinburghNLP/xsum"
DATASET_CACHE_DIR = DATA_DIR

# Training hyperparameters
class TrainingConfig:
    # General training settings
    learning_rate = 1e-5
    num_epochs = 3
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 8
    gradient_accumulation_steps = 4
    warmup_steps = 500
    weight_decay = 0.01
    max_grad_norm = 1.0
    
    # LoRA configuration
    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.1
    lora_target_modules = None  # Will be set per model type
    
    # Generation settings
    max_input_length = 512
    max_output_length = 64
    num_beams = 4
    early_stopping = True
    
    # Mixed precision
    fp16 = False
    bf16 = False
    
    # Other settings
    gradient_checkpointing = True
    save_strategy = "epoch"
    eval_strategy = "epoch"
    save_total_limit = 3
    load_best_model_at_end = True
    metric_for_best_model = "eval_loss"
    greater_is_better = False
    logging_steps = 100
    seed = 42

# Encoder-decoder specific config
class EncoderDecoderConfig(TrainingConfig):
    lora_target_modules = ["q", "v", "k", "o", "wi", "wo"]  # T5 attention and FFN modules
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 8

# Instruction model specific config
class InstructionModelConfig(TrainingConfig):
    lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # Llama modules
    per_device_train_batch_size = 2
    per_device_eval_batch_size = 4
    # For 3B models, would need 4-bit quantization
    use_4bit = False  # Set to True for 3B models

# Create directories
def create_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_DIR,
        OUTPUTS_DIR,
        MODELS_DIR,
        EVALUATION_DIR,
        MODEL_CACHE_DIR,
        BART_BASELINE_DIR,
        ENCODER_DECODER_DIR,
        INSTRUCTION_MODEL_DIR,
        ENCODER_DECODER_MODEL_DIR,
        INSTRUCTION_MODEL_MODEL_DIR,
        METRICS_DIR,
        HUMAN_EVAL_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    print(f"Created all directories under {BASE_DIR}")

if __name__ == "__main__":
    create_directories()

