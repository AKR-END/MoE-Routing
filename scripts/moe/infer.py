"""
MoE Transformer Inference Script
=================================
Runs inference with a trained MoE Transformer for text generation tasks.

Features:
    - Load model from checkpoint directory
    - Greedy decoding for sequence generation
    - Support for HuggingFace datasets or custom datasets
    - JSONL output format with document/reference/prediction
    - Batch processing for efficiency

Usage:
    # Run on test split of XSum
    python -m src.infer_moe \\
        --ckpt runs/moe_topk/epoch_3 \\
        --split test \\
        --save predictions/moe_topk_test.jsonl \\
        --batch_size 16 --max_new_tokens 64

    # Run on custom dataset from disk
    python -m src.infer_moe \\
        --ckpt runs/moe_topk/epoch_3 \\
        --dataset_from_disk data/test_subset \\
        --save predictions/moe_topk_subset.jsonl
"""

from __future__ import annotations

import os
import json
import argparse
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoTokenizer

from src.model import EncoderDecoderModel


# ============================================================================
# Utilities
# ============================================================================

def select_device() -> torch.device:
    """
    Select the best available device for inference.

    Returns:
        torch.device: CUDA if available, otherwise CPU
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[device] Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] Using CPU")

    return device


def normalize_to_string_list(values: List) -> List[str]:
    """
    Convert a list of various types to a list of strings.

    Handles None, lists (joins with spaces), and other types.

    Args:
        values: List of values to normalize

    Returns:
        List of strings
    """
    normalized = []

    for value in values:
        if value is None:
            normalized.append("")
        elif isinstance(value, list):
            # Join list elements with spaces
            normalized.append(" ".join(map(str, value)))
        else:
            # Convert to string
            normalized.append(str(value))

    return normalized


def detect_dataset_columns(dataset: Dataset) -> Tuple[str, str]:
    """
    Automatically detect source and target column names in dataset.

    Common patterns:
        - XSum: document, summary
        - CNN/DailyMail: article, highlights
        - Custom: source, target / text, summary

    Args:
        dataset: HuggingFace Dataset object

    Returns:
        Tuple of (source_column, target_column)
    """
    columns = set(dataset.column_names)

    # Candidates for source column
    source_candidates = ["document", "article", "text", "src", "source"]
    source_column = next(
        (col for col in source_candidates if col in columns),
        "document"  # Default fallback
    )

    # Candidates for target column
    target_candidates = ["summary", "reference", "highlights", "tgt", "target", "gold"]
    target_column = next(
        (col for col in target_candidates if col in columns),
        "summary"  # Default fallback
    )

    print(f"[data] Detected columns: source='{source_column}', target='{target_column}'")

    return source_column, target_column


# ============================================================================
# Dataset Preparation
# ============================================================================

def create_tokenized_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    source_column: str,
    target_column: str,
    max_source_length: int
) -> Dataset:
    """
    Tokenize dataset for inference.

    Creates columns:
        - document (str): Source text
        - reference (str): Target/reference text (ground truth)
        - src_ids (list[int]): Tokenized source
        - src_attn (list[int]): Source attention mask

    Args:
        dataset: Input HuggingFace dataset
        tokenizer: Tokenizer to use
        source_column: Name of source text column
        target_column: Name of target/reference column
        max_source_length: Maximum source sequence length

    Returns:
        Tokenized dataset ready for DataLoader
    """
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    def tokenize_batch(batch):
        """Tokenize a batch of examples."""
        # Normalize text columns to strings
        source_texts = normalize_to_string_list(batch[source_column])
        target_texts = normalize_to_string_list(batch[target_column])

        # Tokenize sources
        encodings = tokenizer(
            source_texts,
            truncation=True,
            max_length=max_source_length,
            padding="max_length"
        )

        return {
            "document": source_texts,
            "reference": target_texts,
            "src_ids": encodings["input_ids"],
            "src_attn": encodings["attention_mask"],
        }

    # Apply tokenization and format for PyTorch
    required_columns = ["document", "reference", "src_ids", "src_attn"]

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names
    ).with_format(
        type="torch",
        columns=required_columns
    )

    return tokenized_dataset


def create_inference_collator(pad_token_id: int):
    """
    Create a collate function for inference DataLoader.

    Args:
        pad_token_id: Padding token ID

    Returns:
        Collate function
    """
    def collate_fn(batch):
        """
        Collate batch for inference.

        Returns:
            documents: List of source texts
            references: List of target texts
            src_ids: Padded source token IDs [batch_size, max_len]
            src_key_padding_mask: Source padding mask [batch_size, max_len]
        """
        # Pad source sequences
        src_ids = torch.nn.utils.rnn.pad_sequence(
            [item["src_ids"] for item in batch],
            batch_first=True,
            padding_value=pad_token_id
        )

        # Pad attention masks
        src_attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["src_attn"] for item in batch],
            batch_first=True,
            padding_value=0
        )

        # Convert attention mask to key padding mask (True = padding)
        src_key_padding_mask = ~src_attention_mask.bool()

        # Extract text fields
        documents = [item["document"] for item in batch]
        references = [item["reference"] for item in batch]

        return documents, references, src_ids, src_key_padding_mask

    return collate_fn


# ============================================================================
# Model Loading
# ============================================================================

def load_model_from_checkpoint(
    checkpoint_dir: str,
    device: torch.device
) -> Tuple[EncoderDecoderModel, AutoTokenizer, dict]:
    """
    Load trained model from checkpoint directory.

    Expected files in checkpoint_dir:
        - config.json: Model configuration
        - pytorch_model.bin: Model weights

    Args:
        checkpoint_dir: Path to checkpoint directory
        device: Device to load model onto

    Returns:
        Tuple of (model, tokenizer, config_dict)
    """
    # Check for required files
    config_path = os.path.join(checkpoint_dir, "config.json")
    weights_path = os.path.join(checkpoint_dir, "pytorch_model.bin")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    print(f"[checkpoint] Loading from: {checkpoint_dir}")

    # Load configuration
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"[config] Model: d_model={config['d_model']}, n_layers={config['n_layers']}")
    print(f"[config] Router: {config['router_type']}, top_k={config['top_k']}")

    # Load tokenizer
    tokenizer_id = config["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("[tokenizer] Set pad_token = eos_token")

    # Reconstruct model architecture
    model = EncoderDecoderModel(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        d_ff=config["d_ff"],
        max_len=config.get("max_pos", 512),
        use_moe=True,
        moe_kwargs=dict(
            router_type=config["router_type"],
            top_k=config["top_k"],
            capacity_factor=config["capacity_factor"],
            use_load_balancer=config["use_load_balancer"],
            lb_alpha_importance=config["lb_alpha_importance"],
            lb_alpha_load=config["lb_alpha_load"],
        ),
    ).to(device)

    # Load weights
    print(f"[weights] Loading from: {weights_path}")
    checkpoint = torch.load(weights_path, map_location=device)

    # Handle different checkpoint formats
    state_dict = checkpoint.get("model", checkpoint)

    model.load_state_dict(state_dict, strict=True)
    model.eval()  # Set to evaluation mode

    print("[model] Successfully loaded and set to eval mode")

    return model, tokenizer, config


# ============================================================================
# Inference
# ============================================================================

def run_inference(
    *,
    checkpoint_dir: str,
    dataset_from_disk: str | None = None,
    split: str = "test",
    save_path: str,
    batch_size: int = 16,
    max_new_tokens: int = 64,
):
    """
    Run inference on a dataset and save predictions.

    Args:
        checkpoint_dir: Path to checkpoint directory
        dataset_from_disk: Optional path to dataset saved via save_to_disk
        split: Dataset split to use if not loading from disk
        save_path: Output path for JSONL predictions
        batch_size: Batch size for inference
        max_new_tokens: Maximum tokens to generate per example
    """
    # --- Setup ---
    device = select_device()

    # --- Load Model ---
    model, tokenizer, config = load_model_from_checkpoint(checkpoint_dir, device)

    # --- Load Dataset ---
    if dataset_from_disk:
        print(f"[data] Loading dataset from disk: {dataset_from_disk}")
        dataset = load_from_disk(dataset_from_disk)
    else:
        print(f"[data] Loading XSum split: {split}")
        dataset = load_dataset("EdinburghNLP/xsum", split=split)

    print(f"[data] Dataset size: {len(dataset)} examples")

    # --- Prepare Dataset ---
    source_col, target_col = detect_dataset_columns(dataset)

    # Use config's max_src_len if available, otherwise use a sensible default
    max_src_len = int(config.get("max_src_len", min(512, config.get("max_pos", 512))))

    tokenized_dataset = create_tokenized_dataset(
        dataset, tokenizer, source_col, target_col, max_src_len
    )

    # --- Create DataLoader ---
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    data_loader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=create_inference_collator(pad_token_id),
    )

    # --- Special Token IDs ---
    bos_id = (
        tokenizer.bos_token_id
        if tokenizer.bos_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_id = tokenizer.eos_token_id

    # --- Run Inference ---
    print(f"[inference] Starting inference (batch_size={batch_size})")
    print(f"[inference] Output will be saved to: {save_path}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    example_id = 0

    with open(save_path, "w", encoding="utf-8") as output_file, torch.no_grad():
        for batch_idx, (documents, references, src_ids, src_key_padding_mask) in enumerate(data_loader, start=1):
            # Move to device
            src_ids = src_ids.to(device)
            src_key_padding_mask = src_key_padding_mask.to(device)

            # Generate predictions via greedy decoding
            generated_ids = model.greedy_decode(
                src_ids=src_ids,
                src_key_padding_mask=src_key_padding_mask,
                bos_id=bos_id,
                eos_id=eos_id,
                max_new_tokens=max_new_tokens,
            )

            # Decode token IDs to text
            predictions = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )

            # Write predictions to JSONL
            for document, reference, prediction in zip(documents, references, predictions):
                output_record = {
                    "id": example_id,
                    "document": document,
                    "reference": reference,
                    "prediction": prediction.strip()
                }

                output_file.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                example_id += 1

            # Progress update
            if batch_idx % 10 == 0:
                print(f"  Processed {example_id} / {len(dataset)} examples...")

    print(f"\n[inference] Complete! Saved {example_id} predictions to: {save_path}")


# ============================================================================
# Command-Line Interface
# ============================================================================

def build_argument_parser():
    """Create argument parser for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Run inference with trained MoE Transformer"
    )

    # Required arguments
    parser.add_argument(
        "--ckpt", required=True, type=str,
        help="Path to checkpoint directory (contains config.json and pytorch_model.bin)"
    )

    parser.add_argument(
        "--save", required=True, type=str,
        help="Output path for JSONL predictions"
    )

    # Data source (mutually exclusive: either from disk or HF split)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--dataset_from_disk", default=None, type=str,
        help="Path to dataset saved via datasets.save_to_disk"
    )

    # Optional arguments
    parser.add_argument(
        "--split", default="test", type=str,
        help="HuggingFace dataset split to use (default: test)"
    )

    parser.add_argument(
        "--batch_size", default=16, type=int,
        help="Batch size for inference (default: 16)"
    )

    parser.add_argument(
        "--max_new_tokens", default=64, type=int,
        help="Maximum tokens to generate per example (default: 64)"
    )

    return parser


def main():
    """Main entry point for inference script."""
    parser = build_argument_parser()
    args = parser.parse_args()

    # Run inference
    run_inference(
        checkpoint_dir=args.ckpt,
        dataset_from_disk=args.dataset_from_disk,
        split=args.split,
        save_path=args.save,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
