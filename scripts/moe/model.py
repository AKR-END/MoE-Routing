"""
Transformer Architecture Components
====================================
Complete transformer implementation with encoder-decoder architecture.
Includes positional encoding, transformer blocks, and full model.

Components:
    - SinusoidalPositionalEncoding: Position encoding for sequences
    - EncoderBlock: Single transformer encoder layer
    - DecoderBlock: Single transformer decoder layer
    - Encoder: Stack of encoder blocks
    - Decoder: Stack of decoder blocks
    - EncoderDecoderModel: Complete seq2seq model

Supports both standard FFN and Mixture-of-Experts variants.
"""

from __future__ import annotations
from typing import Optional, List
import math
import torch
import torch.nn as nn

from src.moe import SparseMoE


# ============================================================================
# Positional Encoding
# ============================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding
    ===============================
    Implements the position encoding scheme from "Attention Is All You Need" (Vaswani et al.).

    Uses sine and cosine functions of different frequencies to encode position information:
    - Even dimensions: sin(pos / 10000^(2i/d_model))
    - Odd dimensions: cos(pos / 10000^(2i/d_model))

    Args:
        d_model: Dimensionality of the model embeddings
        max_len: Maximum sequence length to pre-compute encodings for

    Shape:
        - Input: (batch_size, sequence_length, d_model)
        - Output: (batch_size, sequence_length, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()

        # Create positional encoding matrix [max_len, d_model]
        positional_encoding = torch.zeros(max_len, d_model)

        # Generate position indices [0, 1, 2, ..., max_len-1] shaped as [max_len, 1]
        position_indices = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        # Compute division term for scaling: 10000^(-2i/d_model)
        # This creates different frequencies for different dimensions
        dimension_scale = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )

        # Apply sine to even indices (0, 2, 4, ...)
        positional_encoding[:, 0::2] = torch.sin(position_indices * dimension_scale)

        # Apply cosine to odd indices (1, 3, 5, ...)
        positional_encoding[:, 1::2] = torch.cos(position_indices * dimension_scale)

        # Register as buffer (not a trainable parameter, but part of model state)
        self.register_buffer("pe", positional_encoding, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        Args:
            x: Input tensor of shape [batch_size, sequence_length, d_model]

        Returns:
            Tensor with positional information added, same shape as input
        """
        sequence_length = x.size(1)

        # Extract relevant portion of pre-computed encodings and add to input
        # Match device and dtype of input tensor for compatibility
        positional_info = self.pe[:sequence_length].unsqueeze(0).to(x.dtype).to(x.device)

        return x + positional_info


# ============================================================================
# Transformer Blocks
# ============================================================================

class EncoderBlock(nn.Module):
    """
    Transformer Encoder Block
    ==========================
    Standard transformer encoder layer with self-attention and feed-forward network.
    Optionally uses Mixture-of-Experts (MoE) instead of standard FFN.

    Architecture:
        1. Multi-head self-attention with residual connection
        2. Layer normalization
        3. Feed-forward network (or MoE) with residual connection
        4. Layer normalization

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        d_ff: Feed-forward network hidden dimension
        dropout: Dropout probability
        moe: Optional SparseMoE module to replace standard FFN
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        moe: Optional[SparseMoE] = None,
    ):
        super().__init__()

        # Multi-head self-attention mechanism
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Layer normalization and dropout
        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.layer_norm_2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Feed-forward network: either MoE or standard MLP
        self.moe = moe
        if moe is None:
            # Standard two-layer FFN with GELU activation
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model)
            )
        else:
            self.ffn = None

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ):
        """
        Forward pass through encoder block.

        Args:
            x: Input tensor [batch_size, sequence_length, d_model]
            src_key_padding_mask: Mask for padded positions [batch_size, sequence_length]
                                 (True indicates padding)

        Returns:
            output: Transformed tensor [batch_size, sequence_length, d_model]
            aux: Auxiliary information dict (e.g., MoE routing stats)
        """
        # --- Self-Attention Sub-layer ---
        # Apply attention over the sequence
        attention_output, _ = self.self_attn(
            x, x, x,
            key_padding_mask=src_key_padding_mask
        )

        # Add residual connection and normalize
        x = self.layer_norm_1(x + self.dropout(attention_output))

        # --- Feed-Forward Sub-layer ---
        aux = {}  # Store auxiliary info (e.g., from MoE)

        if self.moe is not None:
            # Use Mixture-of-Experts
            # Invert mask: MoE expects True for valid tokens
            valid_token_mask = (
                ~src_key_padding_mask if src_key_padding_mask is not None else None
            )
            ffn_output, aux = self.moe(x, attn_mask=valid_token_mask)
        else:
            # Use standard FFN
            ffn_output = self.ffn(x)

        # Add residual connection and normalize
        x = self.layer_norm_2(x + self.dropout(ffn_output))

        return x, aux


class DecoderBlock(nn.Module):
    """
    Transformer Decoder Block
    ==========================
    Standard transformer decoder layer with masked self-attention, cross-attention,
    and feed-forward network. Optionally uses Mixture-of-Experts (MoE) instead of standard FFN.

    Architecture:
        1. Masked multi-head self-attention (prevents attending to future tokens)
        2. Layer normalization
        3. Cross-attention to encoder outputs
        4. Layer normalization
        5. Feed-forward network (or MoE)
        6. Layer normalization

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        d_ff: Feed-forward network hidden dimension
        dropout: Dropout probability
        moe: Optional SparseMoE module to replace standard FFN
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        moe: Optional[SparseMoE] = None,
    ):
        super().__init__()

        # Masked self-attention for decoder (prevents looking ahead)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Cross-attention to attend to encoder outputs
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Layer normalization for each sub-layer
        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.layer_norm_2 = nn.LayerNorm(d_model)
        self.layer_norm_3 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Feed-forward network: either MoE or standard MLP
        self.moe = moe
        if moe is None:
            # Standard two-layer FFN with GELU activation
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model)
            )
        else:
            self.ffn = None

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_attention_mask: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass through decoder block.

        Args:
            x: Target sequence tensor [batch_size, target_len, d_model]
            memory: Encoder output [batch_size, source_len, d_model]
            tgt_key_padding_mask: Mask for padded positions in target
                                 [batch_size, target_len] (True = padding)
            memory_key_padding_mask: Mask for padded positions in source
                                    [batch_size, source_len] (True = padding)
            tgt_attention_mask: Causal mask [target_len, target_len]
                               (True = mask position, prevents future attention)

        Returns:
            output: Transformed tensor [batch_size, target_len, d_model]
            aux: Auxiliary information dict (e.g., MoE routing stats)
        """
        # --- Masked Self-Attention Sub-layer ---
        # Prevents decoder from attending to future positions (causal masking)
        self_attn_output, _ = self.self_attn(
            x, x, x,
            attn_mask=tgt_attention_mask,
            key_padding_mask=tgt_key_padding_mask
        )

        # Add residual connection and normalize
        x = self.layer_norm_1(x + self.dropout(self_attn_output))

        # --- Cross-Attention Sub-layer ---
        # Attend to encoder outputs (memory)
        cross_attn_output, _ = self.cross_attn(
            x, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )

        # Add residual connection and normalize
        x = self.layer_norm_2(x + self.dropout(cross_attn_output))

        # --- Feed-Forward Sub-layer ---
        aux = {}  # Store auxiliary info (e.g., from MoE)

        if self.moe is not None:
            # Use Mixture-of-Experts
            # Invert mask: MoE expects True for valid tokens
            valid_token_mask = (
                ~tgt_key_padding_mask if tgt_key_padding_mask is not None else None
            )
            ffn_output, aux = self.moe(x, attn_mask=valid_token_mask)
        else:
            # Use standard FFN
            ffn_output = self.ffn(x)

        # Add residual connection and normalize
        x = self.layer_norm_3(x + self.dropout(ffn_output))

        return x, aux


# ============================================================================
# Helper Functions
# ============================================================================

def _create_causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal (upper triangular) attention mask.

    Prevents the decoder from attending to future positions during training.
    True values indicate positions that should be masked out.

    Args:
        size: Size of the square mask (sequence length)
        device: Device to create the mask on

    Returns:
        Boolean mask of shape [size, size]
    """
    # Create upper triangular matrix (excluding diagonal)
    # True values will be masked out in attention
    mask = torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)
    return mask


# ============================================================================
# Encoder and Decoder Stacks
# ============================================================================

class Encoder(nn.Module):
    """
    Transformer Encoder Stack
    =========================
    Processes the source sequence through multiple encoder layers.

    Architecture:
        - Token embeddings
        - Positional encoding
        - Stack of encoder blocks
        - Final layer normalization

    Args:
        vocab_size: Size of the vocabulary
        d_model: Model dimension
        n_layers: Number of encoder layers
        n_heads: Number of attention heads per layer
        d_ff: Hidden dimension of feed-forward networks
        dropout: Dropout probability
        max_len: Maximum sequence length for positional encoding
        use_moe: Whether to use Mixture-of-Experts instead of standard FFN
        moe_kwargs: Configuration dict for MoE layers
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        use_moe: bool,
        moe_kwargs: dict
    ):
        super().__init__()

        # Token embedding layer
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding to inject position information
        self.positional_encoding = SinusoidalPositionalEncoding(d_model, max_len)

        # Stack of encoder blocks
        self.encoder_layers = nn.ModuleList()
        for _ in range(n_layers):
            # Create MoE if enabled, otherwise use standard FFN
            moe_module = (
                SparseMoE(d_model=d_model, d_ff=d_ff, **moe_kwargs)
                if use_moe else None
            )
            self.encoder_layers.append(
                EncoderBlock(d_model, n_heads, d_ff, dropout, moe_module)
            )

        # Final layer normalization
        self.final_layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, List[dict]]:
        """
        Encode the source sequence.

        Args:
            input_ids: Source token IDs [batch_size, source_len]
            padding_mask: Padding mask [batch_size, source_len] (True = padding)

        Returns:
            encoded: Encoded representations [batch_size, source_len, d_model]
            auxiliary_info: List of auxiliary dicts from each layer (e.g., MoE stats)
        """
        # Embed tokens and add positional information
        hidden_states = self.embedding(input_ids)
        hidden_states = self.positional_encoding(hidden_states)

        # Pass through each encoder layer
        auxiliary_info = []
        for encoder_layer in self.encoder_layers:
            hidden_states, aux = encoder_layer(
                hidden_states,
                src_key_padding_mask=padding_mask
            )
            # Collect auxiliary information (e.g., MoE routing statistics)
            if aux:
                auxiliary_info.append(aux)

        # Apply final normalization
        encoded = self.final_layer_norm(hidden_states)

        return encoded, auxiliary_info


class Decoder(nn.Module):
    """
    Transformer Decoder Stack
    =========================
    Generates the target sequence conditioned on encoder outputs.

    Architecture:
        - Token embeddings (tied with encoder)
        - Positional encoding
        - Stack of decoder blocks (with masked self-attention and cross-attention)
        - Final layer normalization
        - Language modeling head (tied with embeddings)

    Args:
        vocab_size: Size of the vocabulary
        d_model: Model dimension
        n_layers: Number of decoder layers
        n_heads: Number of attention heads per layer
        d_ff: Hidden dimension of feed-forward networks
        dropout: Dropout probability
        max_len: Maximum sequence length for positional encoding
        use_moe: Whether to use Mixture-of-Experts instead of standard FFN
        moe_kwargs: Configuration dict for MoE layers
        shared_embeddings: Embedding layer to share with (for weight tying)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        use_moe: bool,
        moe_kwargs: dict,
        shared_embeddings: nn.Embedding
    ):
        super().__init__()

        # Share embeddings with encoder (weight tying)
        self.embedding = shared_embeddings

        # Positional encoding
        self.positional_encoding = SinusoidalPositionalEncoding(d_model, max_len)

        # Stack of decoder blocks
        self.decoder_layers = nn.ModuleList()
        for _ in range(n_layers):
            # Create MoE if enabled, otherwise use standard FFN
            moe_module = (
                SparseMoE(d_model=d_model, d_ff=d_ff, **moe_kwargs)
                if use_moe else None
            )
            self.decoder_layers.append(
                DecoderBlock(d_model, n_heads, d_ff, dropout, moe_module)
            )

        # Final layer normalization
        self.final_layer_norm = nn.LayerNorm(d_model)

        # Language modeling head (projects to vocabulary)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights: language model head uses same weights as embeddings
        self.lm_head.weight = self.embedding.weight

    def forward(
        self,
        target_input_ids: torch.Tensor,
        encoder_outputs: torch.Tensor,
        target_padding_mask: Optional[torch.Tensor],
        source_padding_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, List[dict]]:
        """
        Decode the target sequence given encoder outputs.

        Args:
            target_input_ids: Target token IDs [batch_size, target_len]
            encoder_outputs: Encoder hidden states [batch_size, source_len, d_model]
            target_padding_mask: Target padding mask [batch_size, target_len] (True = padding)
            source_padding_mask: Source padding mask [batch_size, source_len] (True = padding)

        Returns:
            logits: Output logits [batch_size, target_len, vocab_size]
            auxiliary_info: List of auxiliary dicts from each layer
        """
        batch_size, target_len = target_input_ids.shape

        # Embed tokens and add positional information
        hidden_states = self.embedding(target_input_ids)
        hidden_states = self.positional_encoding(hidden_states)

        # Create causal mask to prevent attending to future positions
        causal_mask = _create_causal_mask(target_len, hidden_states.device)

        # Pass through each decoder layer
        auxiliary_info = []
        for decoder_layer in self.decoder_layers:
            hidden_states, aux = decoder_layer(
                hidden_states,
                encoder_outputs,
                tgt_key_padding_mask=target_padding_mask,
                memory_key_padding_mask=source_padding_mask,
                tgt_attention_mask=causal_mask,
            )
            # Collect auxiliary information (e.g., MoE routing statistics)
            if aux:
                auxiliary_info.append(aux)

        # Apply final normalization
        hidden_states = self.final_layer_norm(hidden_states)

        # Project to vocabulary space
        logits = self.lm_head(hidden_states)

        return logits, auxiliary_info


# ============================================================================
# Complete Model
# ============================================================================

class EncoderDecoderModel(nn.Module):
    """
    Complete Encoder-Decoder Transformer
    =====================================
    Full sequence-to-sequence model with optional Mixture-of-Experts.

    Suitable for:
        - Machine translation
        - Text summarization
        - Question answering
        - Any seq2seq task

    Features:
        - Weight tying between encoder/decoder embeddings and LM head
        - Optional Mixture-of-Experts in FFN layers
        - Greedy decoding for inference

    Args:
        vocab_size: Size of the vocabulary
        d_model: Model dimension (default: 384)
        n_heads: Number of attention heads (default: 6)
        n_layers: Number of encoder and decoder layers (default: 4)
        d_ff: FFN hidden dimension (default: 1536)
        dropout: Dropout probability (default: 0.1)
        max_len: Maximum sequence length (default: 1024)
        use_moe: Whether to use Mixture-of-Experts (default: True)
        moe_kwargs: Configuration for MoE layers (default: {})
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 1536,
        dropout: float = 0.1,
        max_len: int = 1024,
        use_moe: bool = True,
        moe_kwargs: dict | None = None,
    ):
        super().__init__()

        # Default MoE configuration if not provided
        moe_kwargs = moe_kwargs or {}

        # Build encoder
        self.encoder = Encoder(
            vocab_size, d_model, n_layers, n_heads, d_ff,
            dropout, max_len, use_moe, moe_kwargs
        )

        # Build decoder (shares embeddings with encoder)
        self.decoder = Decoder(
            vocab_size, d_model, n_layers, n_heads, d_ff,
            dropout, max_len, use_moe, moe_kwargs,
            shared_embeddings=self.encoder.embedding
        )

    def forward(
        self,
        source_ids: torch.Tensor,
        target_input_ids: torch.Tensor,
        source_padding_mask: torch.Tensor | None,
        target_padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, list[dict]]:
        """
        Forward pass for training.

        Args:
            source_ids: Source token IDs [batch_size, source_len]
            target_input_ids: Target input IDs [batch_size, target_len]
                             (typically: [BOS, token1, token2, ...])
            source_padding_mask: Source padding mask (True = padding)
            target_padding_mask: Target padding mask (True = padding)

        Returns:
            logits: Output logits [batch_size, target_len, vocab_size]
            auxiliary_info: Combined auxiliary information from encoder + decoder
        """
        # Encode source sequence
        encoder_outputs, encoder_aux = self.encoder(source_ids, source_padding_mask)

        # Decode target sequence
        logits, decoder_aux = self.decoder(
            target_input_ids,
            encoder_outputs,
            target_padding_mask,
            source_padding_mask
        )

        # Combine auxiliary information from both encoder and decoder
        return logits, encoder_aux + decoder_aux

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 64
    ) -> torch.Tensor:
        """
        Generate sequences using greedy decoding.

        Generates one token at a time by selecting the most probable token
        (argmax) at each step. Stops when all sequences generate EOS or
        reach max_new_tokens.

        Args:
            src_ids: Source token IDs [batch_size, source_len]
            src_key_padding_mask: Source padding mask (True = padding)
            bos_id: Begin-of-sequence token ID
            eos_id: End-of-sequence token ID
            max_new_tokens: Maximum number of tokens to generate (default: 64)

        Returns:
            Generated token IDs [batch_size, generated_len]
            (BOS token is excluded from output)
        """
        # Encode source sequence once
        encoder_outputs, _ = self.encoder(src_ids, src_key_padding_mask)

        batch_size = src_ids.size(0)
        device = src_ids.device

        # Start with BOS token for each sequence
        generated_ids = torch.full(
            (batch_size, 1), bos_id,
            dtype=torch.long, device=device
        )

        # Track which sequences have finished (generated EOS)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        # Generate one token at a time
        for _ in range(max_new_tokens):
            # Decode current sequence
            logits, _ = self.decoder(
                generated_ids,
                encoder_outputs,
                target_padding_mask=None,  # No padding in generated sequence yet
                source_padding_mask=src_key_padding_mask
            )

            # Select most probable next token (greedy)
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)

            # Append to generated sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Mark sequences that just generated EOS
            finished = finished | (next_token.squeeze(1) == eos_id)

            # Stop if all sequences are finished
            if finished.all():
                break

        # Remove initial BOS token from output
        return generated_ids[:, 1:]
