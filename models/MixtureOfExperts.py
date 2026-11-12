import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)

class SparseExpert(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts=4, top_k=2):
        super().__init__()

        if not 1 <= top_k <= num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts.")

        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts)

        self.experts = nn.ModuleList([
            Expert(dim, hidden_dim)
            for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [B, N, C]
        B, N, C = x.shape
        tokens = x.reshape(B * N, C)

        # Router nhận vector đặc trưng của từng token.
        logits = self.router(tokens)                 # [B*N, E]

        # Chọn K experts cho từng token.
        top_logits, indices = logits.topk(self.top_k, dim=-1)

        # Chuẩn hóa trọng số trên K experts được chọn.
        weights = F.softmax(top_logits, dim=-1)      # [B*N, K]

        output = torch.zeros_like(tokens)

        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(indices == expert_id)

            if token_ids.numel() == 0:
                continue

            expert_output = expert(tokens[token_ids])
            weight = weights[token_ids, slots].unsqueeze(-1)

            contribution = (expert_output * weight).to(output.dtype)
            output.index_add_(0, token_ids, contribution)

        return output.reshape(B, N, C)
     