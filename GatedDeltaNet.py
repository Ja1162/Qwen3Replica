class GatedDeltaNetAttention(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.n_embd = n_embd

        self.q_conv = nn.Conv1d(n_embd, n_embd, kernel_size=4,
                                groups=n_embd, padding=0, bias=False)
        self.k_conv = nn.Conv1d(n_embd, n_embd, kernel_size=4,
                                groups=n_embd, padding=0, bias=False)
        self.v_conv = nn.Conv1d(n_embd, n_embd, kernel_size=4,
                                groups=n_embd, padding=0, bias=False)

        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.alpha_proj = nn.Linear(n_embd, 1, bias=True)
        self.gate_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Causal depthwise Conv1D on Q, K, V
        q = q.transpose(1, 2)
        q = F.pad(q, (3, 0))
        q = self.q_conv(q)
        q = q.transpose(1, 2)

        k = k.transpose(1, 2)
        k = F.pad(k, (3, 0))
        k = self.k_conv(k)
        k = k.transpose(1, 2)

        v = v.transpose(1, 2)
        v = F.pad(v, (3, 0))
        v = self.v_conv(v)
        v = v.transpose(1, 2)

        a = self.alpha_proj(x)  # (B, T, 1)

        outputs = []
        S = torch.zeros(B, self.n_embd, self.n_embd,
                        device=x.device, dtype=x.dtype)

        for t in range(T):
            k_t = k[:, t, :]
            v_t = v[:, t, :]
            q_t = q[:, t, :]
            k_t = F.normalize(k_t, dim=-1)
            q_t = F.normalize(q_t, dim=-1)
            alpha_t = torch.sigmoid(a[:, t, :])

            S_decay = alpha_t.unsqueeze(2) * S
            v_pred = (S_decay.transpose(1, 2) @ k_t.unsqueeze(2)).squeeze(2)
            v_error = v_t - v_pred
            S = S_decay + k_t.unsqueeze(2) @ v_error.unsqueeze(1)
            output = (q_t.unsqueeze(1) @ S).squeeze(1)
            outputs.append(output)

        out = torch.stack(outputs, dim=1)
        out = torch.sigmoid(self.gate_proj(x)) * out
        return self.c_proj(out)


class DeltaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = GatedDeltaNetAttention(config.n_embd)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SWIGLU(config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x