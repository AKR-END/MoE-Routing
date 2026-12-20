"""
MoE Transformer Training Script
================================
Trains an Encoder-Decoder transformer with Mixture-of-Experts on text summarization.

Features:
    - XSum dataset (or custom subset via save_to_disk)
    - HuggingFace tokenizer support (T5, BART, etc.)
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Load balancing loss for MoE
    - Checkpoint saving with config
    - Optional HuggingFace Hub upload
    - Expert usage visualization

Usage:
    python -m src.train_moe \\
        --tokenizer google/t5-base \\
        --d_model 384 --n_heads 6 --n_layers 4 \\
        --router_type topk --top_k 2 \\
        --batch_size 32 --grad_accum 2 \\
        --num_epochs 3 --lr 3e-4 \\
        --output_dir runs/moe_topk \\
        --viz_out figures/moe_analysis.png
"""

from __future__ import annotations
import os
import json
import math
import argparse
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_from_disk, load_dataset
from transformers import AutoTokenizer

from src.visualization import plot_expert_usage_from_jsonl
from src.model import EncoderDecoderModel


# ============================================================================
# Device & Data Loading Utilities
# ============================================================================

def select_device() -> torch.device:
    """
    Select the best available device for training.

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


def load_dataset_split(
    path_from_disk: Optional[str],
    split_name: str
):
    """
    Load a dataset split from disk or HuggingFace Hub.

    Args:
        path_from_disk: Path to locally saved dataset (via save_to_disk)
                       If None, loads from HuggingFace Hub
        split_name: Split name ("train", "validation", "test")

    Returns:
        Dataset object
    """
    if path_from_disk:
        print(f"[data] Loading {split_name} from disk: {path_from_disk}")
        return load_from_disk(path_from_disk)
    else:
        print(f"[data] Loading {split_name} from HuggingFace: EdinburghNLP/xsum")
        return load_dataset("EdinburghNLP/xsum", split=split_name)


# ============================================================================
# Learning Rate Schedule
# ============================================================================

def compute_linear_warmup_decay_lr(
    current_step: int,
    total_steps: int,
    warmup_steps: int
) -> float:
    """
    Compute learning rate multiplier with linear warmup and decay.

    Schedule:
        - Steps 0 to warmup_steps: Linear increase from 0 to 1
        - Steps warmup_steps to total_steps: Linear decrease from 1 to 0

    Args:
        current_step: Current training step
        total_steps: Total number of training steps
        warmup_steps: Number of warmup steps

    Returns:
        Learning rate multiplier (0.0 to 1.0)
    """
    if current_step < warmup_steps:
        # Linear warmup phase
        return current_step / max(1, warmup_steps)
    else:
        # Linear decay phase
        remaining_steps = total_steps - current_step
        decay_steps = total_steps - warmup_steps
        return max(0.0, remaining_steps / max(1, decay_steps))


# ============================================================================
# Dataset & DataLoader
# ============================================================================

class Seq2SeqDataset(Dataset):
    """
    PyTorch Dataset for sequence-to-sequence tasks.

    Tokenizes source and target sequences, preparing them for encoder-decoder training.

    Returns:
        - src_ids: Source token IDs (padded to max_src_len)
        - src_mask: Source attention mask (1=keep, 0=pad)
        - tgt_in_ids: Target input IDs (BOS + target[:-1])
        - labels: Target labels (target, with pad=-100 for loss masking)
    """

    def __init__(
        self,
        hf_dataset,
        tokenizer,
        max_src_len: int,
        max_tgt_len: int,
        prefix: str = ""
    ):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.prefix = prefix

        # Special tokens
        self.pad_token_id = tokenizer.pad_token_id
        self.bos_token_id = (
            tokenizer.bos_token_id
            if tokenizer.bos_token_id is not None
            else tokenizer.eos_token_id
        )
        self.eos_token_id = tokenizer.eos_token_id

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int):
        example = self.dataset[index]

        # Extract source and target text
        source_text = (
            self.prefix + str(example["document"])
            if self.prefix else str(example["document"])
        )
        target_text = str(example["summary"])

        # Tokenize source (with padding)
        source_encoding = self.tokenizer(
            source_text,
            truncation=True,
            max_length=self.max_src_len,
            padding="max_length",
            return_tensors=None
        )

        # Tokenize target (with padding)
        target_encoding = self.tokenizer(
            target_text,
            truncation=True,
            max_length=self.max_tgt_len,
            padding="max_length",
            return_tensors=None
        )

        # Convert to tensors
        src_ids = torch.tensor(source_encoding["input_ids"], dtype=torch.long)
        src_mask = torch.tensor(source_encoding["attention_mask"], dtype=torch.bool)
        tgt_ids = torch.tensor(target_encoding["input_ids"], dtype=torch.long)

        # Create decoder input: [BOS] + target[:-1]
        tgt_input_ids = torch.cat([
            torch.tensor([self.bos_token_id], dtype=torch.long),
            tgt_ids[:-1]
        ], dim=0)

        # Create labels for loss computation (mask padding with -100)
        labels = tgt_ids.clone()
        labels[labels == self.pad_token_id] = -100

        return {
            "src_ids": src_ids,
            "src_mask": src_mask,
            "tgt_in_ids": tgt_input_ids,
            "labels": labels,
        }


def collate_batch(batch, pad_token_id: int):
    """
    Collate batch items into tensors.

    Converts attention masks to key padding masks (True=padding).

    Args:
        batch: List of dataset items
        pad_token_id: Padding token ID

    Returns:
        Tuple of (src_ids, tgt_in_ids, labels, src_key_padding_mask, tgt_key_padding_mask)
    """
    # Stack batch items
    src_ids = torch.stack([item["src_ids"] for item in batch])
    src_mask = torch.stack([item["src_mask"] for item in batch])
    tgt_in_ids = torch.stack([item["tgt_in_ids"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])

    # Convert to key padding masks (True=padding, False=keep)
    src_key_padding_mask = ~src_mask
    tgt_key_padding_mask = (tgt_in_ids == pad_token_id)

    return src_ids, tgt_in_ids, labels, src_key_padding_mask, tgt_key_padding_mask


# ============================================================================
# Main Training Function
# ============================================================================

def train(
    *,
    # Data & Tokenizer
    tokenizer_id: str = "google/t5-base",
    train_from_disk: Optional[str] = None,
    eval_from_disk: Optional[str] = None,
    max_src_len: int = 256,
    max_tgt_len: int = 64,
    # Model Architecture
    d_model: int = 384,
    n_heads: int = 6,
    n_layers: int = 4,
    d_ff: int = 1536,
    num_experts: int = 4,
    # MoE Configuration
    router_type: str = "topk",
    top_k: int = 2,
    capacity_factor: float = 1.25,
    use_load_balancer: bool = True,
    lb_alpha_importance: float = 1.0,
    lb_alpha_load: float = 1.0,
    # Training Hyperparameters
    batch_size: int = 32,
    grad_accum: int = 2,
    num_epochs: int = 3,
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    warmup_steps: int = 500,
    use_mixed_precision: bool = True,
    # Logging & Checkpointing
    log_every: int = 100,
    output_dir: str = "runs/moe_topk",
    # HuggingFace Hub
    push_to_hub: bool = False,
    hub_repo: Optional[str] = None,
    # Misc
    seed: int = 42,
    viz_out: Optional[str] = None,
):
    """
    Main training loop for MoE Transformer.

    Args:
        See argument parser below for detailed descriptions.

    Returns:
        output_dir: Path to saved checkpoints
    """
    # --- Setup ---
    torch.manual_seed(seed)
    device = select_device()

    # --- Tokenizer ---
    print(f"[tokenizer] Loading: {tokenizer_id}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("[tokenizer] Set pad_token = eos_token")

    # --- Load Data ---
    train_dataset_hf = load_dataset_split(train_from_disk, "train")
    val_dataset_hf = load_dataset_split(eval_from_disk, "validation")

    train_dataset = Seq2SeqDataset(
        train_dataset_hf, tokenizer, max_src_len, max_tgt_len
    )
    val_dataset = Seq2SeqDataset(
        val_dataset_hf, tokenizer, max_src_len, max_tgt_len
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )

    print(f"[data] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # --- Build Model ---
    print("[model] Building Encoder-Decoder with MoE...")

    moe_config = dict(
        router_type=router_type,
        top_k=top_k,
        capacity_factor=capacity_factor,
        use_load_balancer=use_load_balancer,
        lb_alpha_importance=lb_alpha_importance,
        lb_alpha_load=lb_alpha_load,
    )

    model = EncoderDecoderModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        use_moe=True,
        moe_kwargs=moe_config,
        max_len=max_src_len + max_tgt_len + 10,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Total parameters: {total_params:,}")
    print(f"[model] Trainable parameters: {trainable_params:,}")

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    # Calculate total training steps
    steps_per_epoch = math.ceil(len(train_loader) / max(1, grad_accum))
    total_training_steps = steps_per_epoch * num_epochs

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: compute_linear_warmup_decay_lr(
            step, total_training_steps, warmup_steps
        )
    )

    print(f"[training] Total steps: {total_training_steps}, Warmup: {warmup_steps}")

    # --- Mixed Precision Scaler ---
    use_amp = use_mixed_precision and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if use_amp:
        print("[training] Using mixed precision (AMP)")

    # --- Loss Function ---
    cross_entropy_loss = nn.CrossEntropyLoss(ignore_index=-100)

    # --- Setup Logging ---
    os.makedirs(output_dir, exist_ok=True)
    stats_log_path = os.path.join(output_dir, "moe_stats.jsonl")

    # --- Training Loop ---
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*60}")

        model.train()

        # Accumulators for logging
        epoch_stats = {"loss": 0.0, "ce_loss": 0.0, "lb_loss": 0.0}

        for iteration, batch in enumerate(train_loader, start=1):
            # Move batch to device
            src_ids, tgt_in_ids, labels, src_key_padding_mask, tgt_key_padding_mask = [
                tensor.to(device) for tensor in batch
            ]

            # --- Forward Pass (with mixed precision) ---
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Get model predictions and auxiliary info
                logits, auxiliary_outputs = model(
                    src_ids, tgt_in_ids, src_key_padding_mask, tgt_key_padding_mask
                )

                # Compute main loss (cross-entropy)
                main_loss = cross_entropy_loss(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1)
                )

                # Collect load balancing losses from all MoE layers
                lb_losses = []
                expert_statistics = {
                    "tokens_per_expert": None,
                    "overflow_drops": None
                }
                importance_cv2 = None
                load_cv2 = None

                for aux_dict in auxiliary_outputs:
                    # Extract load balancer loss
                    if aux_dict.get("lb_loss") is not None:
                        lb_losses.append(aux_dict["lb_loss"])

                        # Extract statistics
                        if aux_dict.get("stats"):
                            stats = aux_dict["stats"]

                            importance_cv2 = stats.get("importance_cv2", importance_cv2)
                            load_cv2 = stats.get("load_cv2", load_cv2)

                            # Aggregate tokens_per_expert across layers
                            if "tokens_per_expert" in stats:
                                tokens = stats["tokens_per_expert"]
                                overflows = stats["overflow_drops"]

                                if expert_statistics["tokens_per_expert"] is None:
                                    expert_statistics["tokens_per_expert"] = tokens
                                    expert_statistics["overflow_drops"] = overflows
                                else:
                                    expert_statistics["tokens_per_expert"] += tokens
                                    expert_statistics["overflow_drops"] += overflows

                # Average load balancer loss across layers
                if lb_losses:
                    lb_loss = torch.stack(lb_losses).mean()
                else:
                    lb_loss = torch.tensor(0.0, device=device)

                # Total loss
                total_loss = main_loss + lb_loss

            # --- Backward Pass (with gradient scaling) ---
            scaled_loss = total_loss / grad_accum
            scaler.scale(scaled_loss).backward()

            # --- Optimizer Step (every grad_accum iterations) ---
            if iteration % grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                global_step += 1

                # Accumulate metrics for logging
                epoch_stats["loss"] += total_loss.item()
                epoch_stats["ce_loss"] += main_loss.item()
                epoch_stats["lb_loss"] += float(lb_loss.item())

                # --- Periodic Logging ---
                if global_step % log_every == 0:
                    # Compute token drop rate
                    drop_rate = 0.0
                    if (expert_statistics["overflow_drops"] is not None and
                        expert_statistics["tokens_per_expert"] is not None):
                        total_drops = expert_statistics["overflow_drops"].sum().item()
                        total_routed = expert_statistics["tokens_per_expert"].sum().item()
                        drop_rate = total_drops / max(1, total_drops + total_routed)

                    # Write statistics to JSONL
                    with open(stats_log_path, "a", encoding="utf-8") as log_file:
                        log_entry = {
                            "step": global_step,
                            "train_loss": epoch_stats["loss"] / log_every,
                            "loss_ce": epoch_stats["ce_loss"] / log_every,
                            "loss_lb": epoch_stats["lb_loss"] / log_every,
                            "tokens_per_expert": (
                                expert_statistics["tokens_per_expert"].tolist()
                                if expert_statistics["tokens_per_expert"] is not None
                                else None
                            ),
                            "overflow_per_expert": (
                                expert_statistics["overflow_drops"].tolist()
                                if expert_statistics["overflow_drops"] is not None
                                else None
                            ),
                            "importance_cv2": (
                                float(importance_cv2.item())
                                if importance_cv2 is not None else None
                            ),
                            "load_cv2": (
                                float(load_cv2.item())
                                if load_cv2 is not None else None
                            ),
                            "drop_rate": drop_rate,
                            "lr": optimizer.param_groups[0]["lr"],
                        }
                        log_file.write(json.dumps(log_entry) + "\n")

                    # Print progress
                    print(
                        f"  Step {global_step:5d} | "
                        f"Loss: {epoch_stats['loss']/log_every:.4f} | "
                        f"CE: {epoch_stats['ce_loss']/log_every:.4f} | "
                        f"LB: {epoch_stats['lb_loss']/log_every:.4f} | "
                        f"Drop: {drop_rate:.2%} | "
                        f"LR: {optimizer.param_groups[0]['lr']:.2e}"
                    )

                    # Reset accumulators
                    epoch_stats = {"loss": 0.0, "ce_loss": 0.0, "lb_loss": 0.0}

        # --- End of Epoch: Save Checkpoint ---
        checkpoint_dir = os.path.join(output_dir, f"epoch_{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save model weights
        torch.save(
            {
                "model": model.state_dict(),
                "tokenizer": tokenizer.name_or_path,
            },
            os.path.join(checkpoint_dir, "pytorch_model.bin"),
        )

        # Save configuration
        config = {
            "tokenizer": tokenizer.name_or_path,
            "vocab_size": tokenizer.vocab_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "router_type": router_type,
            "top_k": top_k,
            "capacity_factor": capacity_factor,
            "use_load_balancer": use_load_balancer,
            "lb_alpha_importance": lb_alpha_importance,
            "lb_alpha_load": lb_alpha_load,
            "max_pos": max_src_len + max_tgt_len + 10,
        }

        with open(os.path.join(checkpoint_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        print(f"\n[checkpoint] Saved to: {checkpoint_dir}")

        # --- Optional: Push to HuggingFace Hub ---
        if push_to_hub and hub_repo:
            try:
                from huggingface_hub import upload_folder

                upload_folder(
                    repo_id=hub_repo,
                    folder_path=checkpoint_dir,
                    path_in_repo=os.path.basename(checkpoint_dir),
                    commit_message=f"Add {os.path.basename(checkpoint_dir)}",
                    create_pr=False,
                    repo_type="model",
                )
                print(f"[hub] Uploaded to: {hub_repo}/{os.path.basename(checkpoint_dir)}")
            except Exception as e:
                print(f"[hub] Upload failed: {e}")

    # --- Generate Visualizations ---
    if viz_out is not None:
        try:
            print(f"\n[viz] Generating plots from: {stats_log_path}")
            plot_expert_usage_from_jsonl(stats_log_path, viz_out)
        except Exception as e:
            print(f"[viz] Plotting failed: {e}")

    print(f"\n{'='*60}")
    print("[training] Training complete!")
    print(f"[training] Checkpoints saved to: {output_dir}")
    print(f"{'='*60}\n")

    return output_dir


# ============================================================================
# Command-Line Interface
# ============================================================================

def build_argument_parser():
    """Create argument parser for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Train Encoder-Decoder Transformer with Mixture-of-Experts on XSum"
    )

    # --- Data & Tokenizer ---
    data_group = parser.add_argument_group("Data & Tokenizer")
    data_group.add_argument(
        "--tokenizer", type=str, default="google/t5-base",
        help="HuggingFace tokenizer ID (default: google/t5-base)"
    )
    data_group.add_argument(
        "--train_from_disk", type=str, default=None,
        help="Path to training dataset saved via datasets.save_to_disk"
    )
    data_group.add_argument(
        "--eval_from_disk", type=str, default=None,
        help="Path to validation dataset saved via datasets.save_to_disk"
    )
    data_group.add_argument(
        "--max_src_len", type=int, default=256,
        help="Maximum source sequence length (default: 256)"
    )
    data_group.add_argument(
        "--max_tgt_len", type=int, default=64,
        help="Maximum target sequence length (default: 64)"
    )

    # --- Model Architecture ---
    model_group = parser.add_argument_group("Model Architecture")
    model_group.add_argument(
        "--d_model", type=int, default=384,
        help="Model dimension (default: 384)"
    )
    model_group.add_argument(
        "--n_heads", type=int, default=6,
        help="Number of attention heads (default: 6)"
    )
    model_group.add_argument(
        "--n_layers", type=int, default=4,
        help="Number of encoder/decoder layers (default: 4)"
    )
    model_group.add_argument(
        "--d_ff", type=int, default=1536,
        help="FFN hidden dimension (default: 1536)"
    )

    # --- MoE Configuration ---
    moe_group = parser.add_argument_group("Mixture-of-Experts")
    moe_group.add_argument(
        "--router_type", type=str, default="topk", choices=["topk", "hash"],
        help="Router type: topk or hash (default: topk)"
    )
    moe_group.add_argument(
        "--top_k", type=int, default=2,
        help="Number of experts per token (default: 2)"
    )
    moe_group.add_argument(
        "--capacity_factor", type=float, default=1.25,
        help="Expert capacity multiplier (default: 1.25)"
    )
    moe_group.add_argument(
        "--use_load_balancer", type=lambda x: x.lower() == "true", default=True,
        help="Enable load balancing loss (default: true)"
    )
    moe_group.add_argument(
        "--lb_alpha_importance", type=float, default=1.0,
        help="Importance loss weight (default: 1.0)"
    )
    moe_group.add_argument(
        "--lb_alpha_load", type=float, default=1.0,
        help="Load loss weight (default: 1.0)"
    )

    # --- Training Hyperparameters ---
    train_group = parser.add_argument_group("Training Hyperparameters")
    train_group.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size (default: 32)"
    )
    train_group.add_argument(
        "--grad_accum", type=int, default=2,
        help="Gradient accumulation steps (default: 2)"
    )
    train_group.add_argument(
        "--num_epochs", type=int, default=3,
        help="Number of training epochs (default: 3)"
    )
    train_group.add_argument(
        "--lr", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)"
    )
    train_group.add_argument(
        "--weight_decay", type=float, default=0.0,
        help="Weight decay (default: 0.0)"
    )
    train_group.add_argument(
        "--warmup_steps", type=int, default=500,
        help="Warmup steps (default: 500)"
    )
    train_group.add_argument(
        "--use_mixed_precision", type=lambda x: x.lower() == "true", default=True,
        help="Enable mixed precision training (default: true)"
    )

    # --- Logging & Checkpointing ---
    log_group = parser.add_argument_group("Logging & Checkpointing")
    log_group.add_argument(
        "--log_every", type=int, default=100,
        help="Log metrics every N steps (default: 100)"
    )
    log_group.add_argument(
        "--output_dir", type=str, default="runs/moe_topk",
        help="Output directory for checkpoints (default: runs/moe_topk)"
    )
    log_group.add_argument(
        "--viz_out", type=str, default=None,
        help="Path for visualization output (optional)"
    )

    # --- HuggingFace Hub ---
    hub_group = parser.add_argument_group("HuggingFace Hub")
    hub_group.add_argument(
        "--push_to_hub", type=lambda x: x.lower() == "true", default=False,
        help="Push checkpoints to HuggingFace Hub (default: false)"
    )
    hub_group.add_argument(
        "--hub_repo", type=str, default=None,
        help="HuggingFace Hub repository ID (e.g., username/model-name)"
    )

    # --- Misc ---
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )

    return parser


def main():
    """Main entry point for training script."""
    parser = build_argument_parser()
    args = parser.parse_args()

    # Call training function with parsed arguments
    train(
        tokenizer_id=args.tokenizer,
        train_from_disk=args.train_from_disk,
        eval_from_disk=args.eval_from_disk,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        router_type=args.router_type,
        top_k=args.top_k,
        capacity_factor=args.capacity_factor,
        use_load_balancer=args.use_load_balancer,
        lb_alpha_importance=args.lb_alpha_importance,
        lb_alpha_load=args.lb_alpha_load,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_epochs=args.num_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        use_mixed_precision=args.use_mixed_precision,
        log_every=args.log_every,
        output_dir=args.output_dir,
        push_to_hub=args.push_to_hub,
        hub_repo=args.hub_repo,
        seed=args.seed,
        viz_out=args.viz_out,
    )


if __name__ == "__main__":
    main()
