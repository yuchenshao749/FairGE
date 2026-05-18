import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GLOBAL_AGE_IMAGE = None
GLOBAL_SEX_IMAGE = None

class NoisyTopKRouter(nn.Module):
    def __init__(self, in_dim: int, num_experts: int, k: int = 2):
        super().__init__()
        if k <= 0 or k > num_experts:
            raise ValueError(f"top-k must be between 1 and num_experts, got k={k}, E={num_experts}")
        self.in_dim = in_dim
        self.num_experts = num_experts
        self.k = k
        self.w = nn.Linear(in_dim, num_experts, bias=True)
        self.w_noise = nn.Linear(in_dim, num_experts, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.w(x)                                          
        if self.training:
            noise_std = F.softplus(self.w_noise(x))                 
            h = logits + torch.randn_like(logits) * noise_std
        else:
                                     
            h = logits

        topk_val, topk_idx = torch.topk(h, k=self.k, dim=-1)
        gate_logits = torch.full_like(h, float("-inf"))
        gate_logits.scatter_(1, topk_idx, topk_val)
        return F.softmax(gate_logits, dim=-1)


class CLIPMLPMultiAttrdMoE(nn.Module):
    def __init__(
        self,
        base_mlp: nn.Module,
        num_experts: int = 4,
        k: int = 2,
        age_values=(0, 1),
        sex_values=(0, 1),
        age_router_weight: float = 0.5,
        sex_router_weight: float = 0.5,
        prune_final_top_k: bool = True,
    ):
        super().__init__()
        if age_router_weight < 0 or sex_router_weight < 0:
            raise ValueError("Router fusion weights must be non-negative.")
        if age_router_weight + sex_router_weight <= 0:
            raise ValueError("Router fusion weights cannot both be 0.")

        self.num_experts = num_experts
        self.k = k
        self.age_values = [int(a) for a in age_values]
        self.sex_values = [int(s) for s in sex_values]
        self.age_router_weight = float(age_router_weight)
        self.sex_router_weight = float(sex_router_weight)
        self.weight_sum = float(age_router_weight + sex_router_weight)
        self.prune_final_top_k = bool(prune_final_top_k)

                                                 
        experts = [base_mlp]
        for _ in range(num_experts - 1):
            experts.append(copy.deepcopy(base_mlp))
        self.experts = nn.ModuleList(experts)

                                                                             
        if hasattr(base_mlp, "fc1") and isinstance(base_mlp.fc1, nn.Linear):
            in_dim = base_mlp.fc1.in_features
        else:
            lin = None
            for m in base_mlp.modules():
                if isinstance(m, nn.Linear):
                    lin = m
                    break
            if lin is None:
                raise RuntimeError("Could not infer hidden size from the CLIP base MLP.")
            in_dim = lin.in_features
        self.in_dim = int(in_dim)

        self.age_routers = nn.ModuleDict({
            str(a): NoisyTopKRouter(self.in_dim, num_experts, k=k) for a in self.age_values
        })
        self.sex_routers = nn.ModuleDict({
            str(s): NoisyTopKRouter(self.in_dim, num_experts, k=k) for s in self.sex_values
        })

    def _expand_attrs_to_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        global GLOBAL_AGE_IMAGE, GLOBAL_SEX_IMAGE

        orig_shape = tuple(x.shape)
        device = x.device

        if x.ndim == 3:
            B, S, C = x.shape
            x_flat = x.reshape(B * S, C)

            if GLOBAL_AGE_IMAGE is None or GLOBAL_SEX_IMAGE is None:
                age_img = torch.zeros((B,), dtype=torch.long, device=device)
                sex_img = torch.zeros((B,), dtype=torch.long, device=device)
            else:
                age_img = GLOBAL_AGE_IMAGE.to(device=device, dtype=torch.long).view(-1)
                sex_img = GLOBAL_SEX_IMAGE.to(device=device, dtype=torch.long).view(-1)
                if age_img.numel() != B or sex_img.numel() != B:
                    raise RuntimeError(
                        f"Image-level attribute length does not match batch size: "
                        f"B={B}, age={age_img.numel()}, sex={sex_img.numel()}"
                    )

            age_flat = age_img.repeat_interleave(S)
            sex_flat = sex_img.repeat_interleave(S)
            return x_flat, age_flat, sex_flat, orig_shape

        if x.ndim == 2:
            N, C = x.shape
            x_flat = x
            if GLOBAL_AGE_IMAGE is None or GLOBAL_SEX_IMAGE is None:
                age_flat = torch.zeros((N,), dtype=torch.long, device=device)
                sex_flat = torch.zeros((N,), dtype=torch.long, device=device)
            else:
                age_flat = GLOBAL_AGE_IMAGE.to(device=device, dtype=torch.long).view(-1)
                sex_flat = GLOBAL_SEX_IMAGE.to(device=device, dtype=torch.long).view(-1)
                if age_flat.numel() != N or sex_flat.numel() != N:
                    raise RuntimeError(
                        f"For 2D input, attribute length must equal token count N={N}, "
                        f"got age={age_flat.numel()}, sex={sex_flat.numel()}"
                    )
            return x_flat, age_flat, sex_flat, orig_shape

        raise RuntimeError(f"Unexpected MLP input dimensions: {x.shape}")

    def _renorm_and_prune(self, gates: torch.Tensor) -> torch.Tensor:
        gates = gates / max(self.weight_sum, 1e-12)
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if self.prune_final_top_k and self.k < self.num_experts:
            topk_val, topk_idx = torch.topk(gates, k=self.k, dim=-1)
            sparse = torch.zeros_like(gates)
            sparse.scatter_(1, topk_idx, topk_val)
            gates = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return gates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat, age_flat, sex_flat, orig_shape = self._expand_attrs_to_tokens(x)
        out_flat = torch.zeros_like(x_flat)

                                                              
        for age in self.age_values:
            age_mask = age_flat == age
            if not age_mask.any():
                continue
            for sex in self.sex_values:
                mask = age_mask & (sex_flat == sex)
                if not mask.any():
                    continue

                idx = mask.nonzero(as_tuple=False).view(-1)
                x_sub = x_flat[idx]

                gates_age = self.age_routers[str(age)](x_sub)
                gates_sex = self.sex_routers[str(sex)](x_sub)
                gates = (
                    self.age_router_weight * gates_age +
                    self.sex_router_weight * gates_sex
                )
                gates = self._renorm_and_prune(gates)

                expert_outputs = []
                for expert in self.experts:
                    expert_outputs.append(expert(x_sub).unsqueeze(1))
                expert_outputs = torch.cat(expert_outputs, dim=1)                 

                mixed = torch.sum(gates.unsqueeze(-1) * expert_outputs, dim=1)
                out_flat[idx] = mixed

        return out_flat.reshape(orig_shape)
