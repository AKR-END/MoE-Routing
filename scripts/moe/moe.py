"""
Mixture-of-Experts Components
==============================
Complete MoE implementation for conditional computation in transformers.

Components:
    - LoadBalancerLoss: Auxiliary loss for balancing expert utilization
    - Route: Data structure for routing results
    - TopKRouter: Learned top-k softmax gating with capacity constraints
    - HashRouter: Deterministic hash-based routing
    - ExpertMLP: Individual expert network (FFN)
    - SparseMoE: Complete MoE layer (drop-in FFN replacement)

Based on:
    - Switch Transformers (Fedus et al., 2021)
    - GShard (Lepikhin et al., 2020)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Load Balancing
# ============================================================================

def _compute_coefficient_of_variation_squared(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the squared coefficient of variation (CV^2).

    CV^2 = (standard_deviation / mean)^2 = variance / mean^2

    This metric measures the relative variability of a distribution.
    Lower values indicate more balanced distributions.

    Args:
        tensor: Input tensor to compute CV^2 for

    Returns:
        Squared coefficient of variation (scalar tensor)
    """
    mean = tensor.mean().clamp_min(1e-9)  # Avoid division by zero
    variance = tensor.var(unbiased=False)

    cv_squared = (variance / (mean * mean)).clamp_min(0.0)
    return cv_squared


class LoadBalancerLoss:
    """
    Load Balancer Loss for Mixture-of-Experts
    ==========================================
    Computes auxiliary loss to balance expert utilization.

    The loss consists of two terms:
        1. Importance Loss: Balances the sum of routing probabilities per expert
        2. Load Loss: Balances the actual number of tokens assigned to each expert

    Total Loss: L_lb = α_importance * CV^2(importance) + α_load * CV^2(load)

    Where CV^2 is the squared coefficient of variation, measuring distribution balance.

    Args:
        alpha_importance: Weight for importance balancing term (default: 1.0)
        alpha_load: Weight for load balancing term (default: 1.0)

    Usage:
        lb_loss = LoadBalancerLoss(alpha_importance=1.0, alpha_load=1.0)
        result = lb_loss(gates_sum, assigned_tokens)
        loss = result["loss"]  # Add this to your main training loss
    """

    def __init__(self, alpha_importance: float = 1.0, alpha_load: float = 1.0):
        self.alpha_importance = alpha_importance
        self.alpha_load = alpha_load

    def __call__(
        self,
        gates_sum: torch.Tensor,
        assigned: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute load balancer loss.

        Args:
            gates_sum: Sum of routing probabilities per expert [num_experts]
                      Represents the "importance" of each expert
            assigned: Number of tokens actually assigned to each expert [num_experts]
                     Represents the actual "load" on each expert

        Returns:
            Dictionary containing:
                - "loss": Combined load balancer loss (scalar)
                - "cv2_importance": CV^2 of importance (detached, for logging)
                - "cv2_load": CV^2 of load (detached, for logging)
        """
        # Compute CV^2 for importance (routing probability sums)
        importance_cv2 = _compute_coefficient_of_variation_squared(gates_sum.float())

        # Compute CV^2 for load (actual token assignments)
        load_cv2 = _compute_coefficient_of_variation_squared(assigned.float())

        # Combine weighted terms
        loss = self.alpha_importance * importance_cv2 + self.alpha_load * load_cv2

        return {
            "loss": loss,
            "cv2_importance": importance_cv2.detach(),  # For monitoring/logging
            "cv2_load": load_cv2.detach(),  # For monitoring/logging
        }


# ============================================================================
# Routing
# ============================================================================

@dataclass
class Route:
    """
    Unified routing result structure.

    Contains all information needed to dispatch tokens to experts
    and combine their outputs.

    Attributes:
        dispatch_mask: Boolean mask [batch*seq_len, num_experts, capacity]
                      Indicates which tokens go to which expert slots
        combine_weights: Float weights [batch*seq_len, num_experts, capacity]
                        Routing weights for combining expert outputs
        gates: Gate probabilities [batch*seq_len, num_experts]
              Softmax probabilities for each expert (used for load balancing)
        capacity: Maximum tokens per expert (scalar)
        stats: Dictionary of routing statistics for monitoring
    """
    dispatch_mask: torch.Tensor
    combine_weights: torch.Tensor
    gates: torch.Tensor
    capacity: int
    stats: Dict[str, torch.Tensor]


def _calculate_expert_capacity(
    top_k: int,
    num_tokens: int,
    num_experts: int,
    capacity_factor: float
) -> int:
    """
    Calculate per-expert capacity with the standard Switch formula.

    Capacity determines the maximum number of tokens an expert can process.
    Higher capacity_factor allows more slack but uses more memory.

    Formula:
        capacity = ceil((num_tokens * top_k / num_experts) * capacity_factor)

    Args:
        top_k: Number of experts each token is routed to
        num_tokens: Total number of tokens in the batch
        num_experts: Total number of experts
        capacity_factor: Multiplier for capacity (typically 1.0-2.0)

    Returns:
        Per-expert capacity (integer)
    """
    # Expected tokens per expert assuming uniform distribution
    expected_load_per_expert = (num_tokens * top_k) / max(1, num_experts)

    # Add capacity slack and ceiling
    capacity = int((expected_load_per_expert * capacity_factor) + 0.9999)

    return capacity


class TopKRouter(nn.Module):
    """
    Top-K Learned Router
    ====================
    Learns to route tokens to the top-k experts based on a learned gating function.

    Each token:
        1. Computes affinity scores for all experts via a linear projection
        2. Applies softmax to get routing probabilities
        3. Selects top-k experts with highest probabilities
        4. Assigns token to expert slots (respecting capacity constraints)

    Features:
        - Learned routing (trainable gating weights)
        - Capacity constraints prevent expert overload
        - Optional Gumbel noise for exploration during training
        - Load-aware assignment (higher-probability tokens get priority)

    Args:
        d_model: Input hidden dimension
        num_experts: Total number of expert modules
        k: Number of experts to route each token to (default: 2)
        capacity_factor: Capacity multiplier (default: 1.25)
                        1.0 = tight, 1.5-2.0 = more slack
        temperature: Softmax temperature for gating (default: 1.0)
                    Lower = sharper, higher = softer
        noisy_gate: Add Gumbel noise to logits during training (default: False)
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        k: int = 2,
        capacity_factor: float = 1.25,
        temperature: float = 1.0,
        noisy_gate: bool = False
    ):
        super().__init__()

        # Learnable gating function: hidden_state -> expert_scores
        self.gate_network = nn.Linear(d_model, num_experts, bias=False)

        self.num_experts = num_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.temperature = temperature
        self.noisy_gate = noisy_gate

    @torch.no_grad()
    def _extract_topk_mask(
        self,
        probabilities: torch.Tensor,
        k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract top-k experts for each token.

        Args:
            probabilities: Gate probabilities [num_tokens, num_experts]
            k: Number of top experts to select

        Returns:
            topk_indices: Indices of top-k experts [num_tokens, k]
            topk_mask: Boolean mask [num_tokens, num_experts] (True for top-k)
        """
        # Get top-k values and indices
        topk_values, topk_indices = probabilities.topk(k, dim=-1)

        # Create boolean mask for top-k experts
        topk_mask = torch.zeros_like(probabilities, dtype=torch.bool)
        topk_mask.scatter_(1, topk_indices, True)

        return topk_indices, topk_mask

    def forward(self, hidden_states: torch.Tensor) -> Route:
        """
        Route tokens to top-k experts.

        Args:
            hidden_states: Input tensor [num_tokens, d_model]
                          (typically flattened from [batch, seq_len, d_model])

        Returns:
            Route object containing dispatch/combine tensors and statistics
        """
        num_tokens = hidden_states.size(0)
        device = hidden_states.device

        # --- Step 1: Compute routing probabilities ---
        # Project to expert scores
        logits = self.gate_network(hidden_states) / self.temperature

        # Optional: Add Gumbel noise for exploration (training only)
        if self.training and self.noisy_gate:
            gumbel_noise = -torch.log(-torch.log(
                torch.rand_like(logits).clamp_min(1e-6)
            ))
            logits = logits + gumbel_noise

        # Softmax to get probabilities
        probabilities = F.softmax(logits, dim=-1)

        # --- Step 2: Select top-k experts ---
        topk_indices, topk_mask = self._extract_topk_mask(probabilities, self.k)

        # Zero out non-top-k experts and renormalize
        gates = probabilities * topk_mask.float()
        gates_sum = gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        gates = gates / gates_sum  # Renormalize to sum to 1

        # --- Step 3: Assign tokens to expert capacity slots ---
        capacity = _calculate_expert_capacity(
            self.k, num_tokens, self.num_experts, self.capacity_factor
        )

        # Initialize dispatch and combine tensors
        dispatch_mask = torch.zeros(
            (num_tokens, self.num_experts, capacity), device=device
        )
        combine_weights = torch.zeros(
            (num_tokens, self.num_experts, capacity), device=device
        )

        # Track assignments and overflows per expert
        tokens_assigned = torch.zeros(self.num_experts, dtype=torch.long, device=device)
        tokens_overflow = torch.zeros(self.num_experts, device=device)

        # Process tokens in order of gate weight (high to low) to reduce drops
        chosen_pairs = torch.nonzero(topk_mask, as_tuple=False)  # [N, 2] (token, expert)
        token_expert_weights = gates[chosen_pairs[:, 0], chosen_pairs[:, 1]]

        # Sort by weight descending
        sorted_order = torch.argsort(token_expert_weights, descending=True)
        chosen_pairs = chosen_pairs[sorted_order]

        # Assign each (token, expert) pair to a capacity slot
        for pair in chosen_pairs:
            token_idx = int(pair[0].item())
            expert_idx = int(pair[1].item())

            current_slot = int(tokens_assigned[expert_idx].item())

            if current_slot < capacity:
                # Expert has capacity: assign token
                dispatch_mask[token_idx, expert_idx, current_slot] = 1.0
                combine_weights[token_idx, expert_idx, current_slot] = gates[token_idx, expert_idx]
                tokens_assigned[expert_idx] += 1
            else:
                # Expert is full: token dropped
                tokens_overflow[expert_idx] += 1

        # --- Step 4: Collect statistics ---
        stats = {
            "capacity": torch.tensor(capacity, device=device),
            "tokens_per_expert": tokens_assigned.clone(),
            "overflow_drops": tokens_overflow,
            "assigned": tokens_assigned.clone(),
            "overflow": tokens_overflow,
            "gates_sum": gates.sum(dim=0),  # Total importance per expert
        }

        return Route(dispatch_mask, combine_weights, gates, capacity, stats)


class HashRouter(nn.Module):
    """
    Hash-Based Deterministic Router
    ================================
    Routes tokens to experts using deterministic hashing (no learned parameters).

    Each token:
        1. Projects to a high-dimensional space via random projection
        2. Selects bucket by argmax of projection
        3. Maps bucket to expert via modulo operation

    This provides:
        - Deterministic routing (same input -> same expert)
        - No learned parameters (routing is fixed)
        - Computational efficiency (no gradient computation needed)

    Use cases:
        - Baseline comparisons
        - Scenarios where routing shouldn't be learned
        - Inference with fixed assignments

    Args:
        d_model: Input hidden dimension
        num_experts: Total number of expert modules
        num_buckets: Number of hash buckets (default: 16)
                    Should be >= num_experts for good distribution
        k: Number of experts per token (default: 1, typically not changed)
        capacity_factor: Capacity multiplier (default: 1.25)
        seed: Random seed for projection matrix (default: 42)
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        num_buckets: int = 16,
        top_k: int = 1,
        capacity_factor: float = 1.25,
        seed: int = 42
    ):
        super().__init__()

        # Create fixed random projection matrix (not trainable)
        generator = torch.Generator()
        generator.manual_seed(seed)

        # Random projection: [d_model, num_buckets]
        # Scaled by 1/sqrt(d_model) for stability
        random_projection = torch.randn(
            d_model, num_buckets,
            generator=generator
        ) * (1.0 / (d_model ** 0.5))

        self.projection_matrix = nn.Parameter(
            random_projection,
            requires_grad=False  # Fixed, not learned
        )

        self.num_experts = num_experts
        self.num_buckets = num_buckets
        self.k = top_k
        self.capacity_factor = capacity_factor

    def forward(self, hidden_states: torch.Tensor) -> Route:
        """
        Route tokens via deterministic hashing.

        Args:
            hidden_states: Input tensor [num_tokens, d_model]

        Returns:
            Route object containing dispatch/combine tensors and statistics
        """
        num_tokens = hidden_states.size(0)
        device = hidden_states.device

        # --- Step 1: Hash tokens to buckets ---
        # Project to bucket space
        projections = hidden_states @ self.projection_matrix  # [num_tokens, num_buckets]

        # Select bucket by argmax
        bucket_assignments = torch.argmax(projections, dim=-1)  # [num_tokens]

        # Map bucket to expert via modulo
        expert_assignments = bucket_assignments % self.num_experts  # [num_tokens]

        # --- Step 2: Create pseudo-probabilities for load balancing ---
        # Hash routing has uniform "importance" (1.0 if chosen, 0.0 otherwise)
        probabilities = torch.zeros((num_tokens, self.num_experts), device=device)
        probabilities.scatter_(1, expert_assignments.view(-1, 1), 1.0)

        # --- Step 3: Assign tokens to expert capacity slots ---
        capacity = _calculate_expert_capacity(
            self.k, num_tokens, self.num_experts, self.capacity_factor
        )

        # Initialize dispatch and combine tensors
        dispatch_mask = torch.zeros(
            (num_tokens, self.num_experts, capacity), device=device
        )
        combine_weights = torch.zeros(
            (num_tokens, self.num_experts, capacity), device=device
        )

        # Track assignments and overflows
        tokens_assigned = torch.zeros(self.num_experts, dtype=torch.long, device=device)
        tokens_overflow = torch.zeros(self.num_experts, device=device)

        # Assign each token to its expert's next available slot
        for token_idx in range(num_tokens):
            expert_idx = int(expert_assignments[token_idx].item())
            current_slot = int(tokens_assigned[expert_idx].item())

            if current_slot < capacity:
                # Expert has capacity: assign token
                dispatch_mask[token_idx, expert_idx, current_slot] = 1.0
                combine_weights[token_idx, expert_idx, current_slot] = 1.0  # Uniform weight
                tokens_assigned[expert_idx] += 1
            else:
                # Expert is full: token dropped
                tokens_overflow[expert_idx] += 1

        # --- Step 4: Collect statistics ---
        stats = {
            "capacity": torch.tensor(capacity, device=device),
            "tokens_per_expert": tokens_assigned.clone(),
            "overflow_drops": tokens_overflow,
            "assigned": tokens_assigned.clone(),
            "overflow": tokens_overflow,
            "gates_sum": probabilities.sum(dim=0),  # For load balancing
        }

        return Route(dispatch_mask, combine_weights, probabilities, capacity, stats)


# ============================================================================
# Expert Networks
# ============================================================================

class ExpertMLP(nn.Module):
    """
    Individual Expert Network
    =========================
    A simple two-layer feed-forward network with GELU activation.

    Architecture:
        Linear(d_model -> d_ff) -> GELU -> Dropout -> Linear(d_ff -> d_model)

    Each expert is an independent MLP that specializes in processing
    certain types of tokens (learned during training).

    Args:
        d_model: Input/output dimension
        d_ff: Hidden layer dimension (typically 4x d_model)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # First linear layer: expand dimension
        self.fc1 = nn.Linear(d_model, d_ff)

        # Second linear layer: project back to d_model
        self.fc2 = nn.Linear(d_ff, d_model)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process tokens through the expert MLP.

        Args:
            x: Input tensor [any_shape, d_model]

        Returns:
            Output tensor [any_shape, d_model]
        """
        # Expand -> activate -> regularize -> project
        hidden = self.fc1(x)
        hidden = F.gelu(hidden)
        hidden = self.dropout(hidden)
        output = self.fc2(hidden)

        return output


# ============================================================================
# Complete MoE Layer
# ============================================================================

class SparseMoE(nn.Module):
    """
    Sparse Mixture-of-Experts Module
    ================================
    Implements conditional computation via expert routing.

    Key Features:
        - Multiple expert networks (MLPs)
        - Learned or hash-based routing
        - Capacity constraints (prevents expert overload)
        - Optional load balancing loss
        - Drop-in replacement for standard FFN

    The module routes each token to its top-k most relevant experts,
    processes the token through those experts, and combines the outputs
    using learned routing weights.

    Args:
        d_model: Model dimension
        d_ff: Expert FFN hidden dimension (typically 4x d_model)
        num_experts: Number of expert networks (default: 4)
        router_type: Routing strategy - "topk" or "hash" (default: "topk")
        top_k: Number of experts per token (default: 2)
        capacity_factor: Expert capacity multiplier (default: 1.25)
                        Higher values reduce token dropping but increase memory
        dropout: Expert dropout probability (default: 0.1)
        use_load_balancer: Enable load balancing loss (default: True)
        lb_alpha_importance: Weight for importance balancing (default: 1.0)
        lb_alpha_load: Weight for load balancing (default: 1.0)
        **router_kwargs: Additional arguments passed to the router
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        router_type: str = "topk",
        top_k: int = 2,
        capacity_factor: float = 1.25,
        dropout: float = 0.1,
        use_load_balancer: bool = True,
        lb_alpha_importance: float = 1.0,
        lb_alpha_load: float = 1.0,
        **router_kwargs,
    ):
        super().__init__()

        self.num_experts = num_experts
        self.use_load_balancer = use_load_balancer

        # --- Create Expert Networks ---
        # Each expert is an independent MLP
        self.experts = nn.ModuleList([
            ExpertMLP(d_model, d_ff, dropout)
            for _ in range(num_experts)
        ])

        # --- Create Router ---
        router_type_lower = router_type.lower()

        if router_type_lower == "topk":
            # Learned top-k routing
            self.router = TopKRouter(
                d_model, num_experts,
                k=top_k,
                capacity_factor=capacity_factor,
                **router_kwargs
            )
        elif router_type_lower == "hash":
            # Deterministic hash routing
            self.router = HashRouter(
                d_model, num_experts,
                top_k=top_k if top_k is not None else 1,
                capacity_factor=capacity_factor,
                **router_kwargs
            )
        else:
            raise ValueError(
                f"router_type must be 'topk' or 'hash', got '{router_type}'"
            )

        # --- Create Load Balancer ---
        self.load_balancer = LoadBalancerLoss(
            alpha_importance=lb_alpha_importance,
            alpha_load=lb_alpha_load
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict]:
        """
        Forward pass through the Mixture-of-Experts layer.

        Process:
            1. Flatten batch and sequence dimensions
            2. Route tokens to experts
            3. Dispatch tokens to expert capacity slots
            4. Apply experts to their assigned tokens
            5. Combine expert outputs using routing weights
            6. Reshape back to original dimensions

        Args:
            x: Input tensor [batch_size, sequence_length, d_model]
            attn_mask: Optional mask [batch_size, sequence_length]
                      (True for valid tokens, False for padding)
                      Currently unused but kept for interface compatibility

        Returns:
            output: Transformed tensor [batch_size, sequence_length, d_model]
            auxiliary: Dictionary containing:
                - "lb_loss": Load balancing loss (or None)
                - "stats": Routing statistics (token counts, overflows, etc.)
        """
        batch_size, sequence_length, d_model = x.shape

        # --- Step 1: Flatten and route ---
        # Reshape to [num_tokens, d_model] for routing
        x_flat = x.view(-1, d_model)
        num_tokens = x_flat.size(0)

        # Get routing decision
        route: Route = self.router(x_flat)

        dispatch_mask = route.dispatch_mask  # [num_tokens, num_experts, capacity]
        combine_weights = route.combine_weights  # [num_tokens, num_experts, capacity]
        capacity = route.capacity

        # --- Step 2: Dispatch tokens to experts ---
        # Gather tokens for each expert across capacity slots
        expert_inputs = []

        for expert_idx in range(self.num_experts):
            # Get dispatch mask for this expert: [num_tokens, capacity]
            expert_dispatch = dispatch_mask[:, expert_idx, :]  # [num_tokens, capacity]

            # Weighted sum of tokens for each capacity slot
            # x_flat: [num_tokens, d_model]
            # expert_dispatch: [num_tokens, capacity]
            # Result: [capacity, d_model]
            expert_input = torch.einsum(
                'td,tc->cd',
                x_flat, expert_dispatch
            )

            # Normalize by number of tokens per slot (avoid division by zero)
            tokens_per_slot = expert_dispatch.sum(dim=0, keepdim=True).clamp_min(1.0)  # [1, capacity]
            expert_input = expert_input / tokens_per_slot.T  # [capacity, d_model]

            expert_inputs.append(expert_input)

        # Stack all expert inputs: [num_experts, capacity, d_model]
        expert_inputs = torch.stack(expert_inputs, dim=0)

        # --- Step 3: Apply experts ---
        # Process each expert's tokens independently
        expert_outputs = torch.empty_like(expert_inputs)

        for expert_idx, expert in enumerate(self.experts):
            expert_outputs[expert_idx] = expert(expert_inputs[expert_idx])

        # expert_outputs: [num_experts, capacity, d_model]

        # --- Step 4: Combine expert outputs ---
        # Weighted combination of expert outputs back to tokens
        output_flat = torch.zeros_like(x_flat)  # [num_tokens, d_model]

        for expert_idx in range(self.num_experts):
            # combine_weights for this expert: [num_tokens, capacity]
            expert_combine = combine_weights[:, expert_idx, :]

            # expert_outputs for this expert: [capacity, d_model]
            expert_out = expert_outputs[expert_idx]

            # Weighted combination: [num_tokens, d_model]
            contribution = torch.einsum(
                'tc,cd->td',
                expert_combine, expert_out
            )

            output_flat = output_flat + contribution

        # --- Step 5: Reshape back to original dimensions ---
        output = output_flat.view(batch_size, sequence_length, d_model)

        # --- Step 6: Compute load balancing loss (if enabled) ---
        auxiliary = {"lb_loss": None, "stats": {}}

        if self.use_load_balancer:
            # Compute load balancing loss
            lb_result = self.load_balancer(
                route.gates.sum(dim=0),  # Sum of routing probabilities per expert
                route.stats["assigned"]  # Actual token counts per expert
            )

            # Store loss and statistics
            auxiliary["lb_loss"] = lb_result["loss"]
            auxiliary["stats"] = {
                **route.stats,  # Original routing stats
                "importance_cv2": lb_result["cv2_importance"],
                "load_cv2": lb_result["cv2_load"],
            }
        else:
            # Just return routing statistics
            auxiliary["stats"] = route.stats

        return output, auxiliary
