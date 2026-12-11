"""Pre-norm transformer over all residue pairs, biased by distance and sequence separation (``--arch transformer``)."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch

DIST_BINS = 64  # 1-30 A, as in Proteina; the first and last bins are open-ended
MAX_SEPARATION = 63  # signed residue-index difference, clipped
NUM_ANGLES = 4


def chain_angles(pos: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    """(N, 4) sin/cos of the CA virtual bond angle at i and the signed CA torsion (i-1, i, i+1, i+2).

    Distances can't tell a structure from its mirror image; the sign of the torsion can. Zero where the neighbours
    fall outside the chain or are degenerate. Nodes are stored in sequence order; chain breaks are not detected.
    """
    n = pos.size(0)
    idx = torch.arange(n, device=pos.device)
    chain = torch.bucketize(idx, ptr[1:], right=True)
    prev, nxt, nxt2 = (idx - 1).clamp(min=0), (idx + 1).clamp(max=n - 1), (idx + 2).clamp(max=n - 1)
    has_angle = (idx - 1 >= ptr[chain]) & (idx + 1 < ptr[chain + 1])
    has_torsion = has_angle & (idx + 2 < ptr[chain + 1])

    b1, b2, b3 = pos - pos[prev], pos[nxt] - pos, pos[nxt2] - pos[nxt]
    n1, n2 = torch.linalg.cross(b1, b2), torch.linalg.cross(b2, b3)
    lengths = (b1.norm(dim=-1) * b2.norm(dim=-1)).clamp(min=1e-6)
    angle = torch.stack([n1.norm(dim=-1), -(b1 * b2).sum(-1)], dim=-1) / lengths[:, None]
    torsion = torch.stack([b2.norm(dim=-1) * (b1 * n2).sum(-1), (n1 * n2).sum(-1)], dim=-1)
    torsion = torsion / torsion.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.cat([angle * has_angle[:, None], torsion * has_torsion[:, None]], dim=-1)


class Block(torch.nn.Module):
    """Self-attention with QK LayerNorm and an additive pair bias, then a SwiGLU feed-forward; both pre-norm."""

    def __init__(self, dim: int, heads: int, dropout: float, residual_scale: float):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.attn_norm = torch.nn.LayerNorm(dim)
        self.qkv = torch.nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = torch.nn.LayerNorm(dim)
        self.k_norm = torch.nn.LayerNorm(dim)
        self.out = torch.nn.Linear(dim, dim, bias=False)
        ffn_dim = 8 * math.ceil(dim / 3)  # ~8/3 dim: the same parameter count as a 4x MLP
        self.ffn_norm = torch.nn.LayerNorm(dim)
        self.ffn_in = torch.nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.ffn_out = torch.nn.Linear(ffn_dim, dim, bias=False)
        with torch.no_grad():  # keeps the residual stream's variance flat with depth
            self.out.weight *= residual_scale
            self.ffn_out.weight *= residual_scale

    def forward(self, x: torch.Tensor, valid: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """(T, dim) tokens, packed in the order of ``valid`` (B, L), and (B, heads, L, L) attention bias.

        Only attention sees the padded (B, L) layout; norms, projections and the feed-forward skip the padding.
        """
        batch, length = valid.shape
        dim = x.size(-1)

        def dense(t):
            out = t.new_zeros(batch, length, dim)
            out[valid] = t
            return out.reshape(batch, length, self.heads, dim // self.heads).transpose(1, 2)

        q, k, v = self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
        q, k, v = dense(self.q_norm(q)), dense(self.k_norm(k)), dense(v)
        # A float bias rules out flash attention; without this torch may fall back to the kernel that stores the
        # whole L x L attention matrix in every layer
        kernel = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if x.is_cuda else nullcontext()
        with kernel:
            attn = F.scaled_dot_product_attention(q, k, v, bias, self.dropout if self.training else 0.0)
        attn = self.out(attn.transpose(1, 2).reshape(batch, length, dim)[valid])
        x = x + F.dropout(attn, self.dropout, self.training)
        gate, value = self.ffn_in(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + F.dropout(self.ffn_out(F.silu(gate) * value), self.dropout, self.training)


class PairBiasTransformer(torch.nn.Module):
    """Blocks over each protein's residues plus a few register tokens, all sharing one pair bias.

    The bias is a per-head lookup of the binned residue distance and of the signed sequence separation, computed once
    per forward pass; a per-layer bias would keep one (B, heads, L, L) tensor per layer alive for backward.
    """

    def __init__(
        self, dim: int, num_layers: int, heads: int, dropout: float, registers: int = 10, grad_checkpoint: bool = False
    ):
        super().__init__()
        if dim % (8 * heads):
            raise ValueError("hidden_dim / heads must be a multiple of 8 (memory-efficient attention)")
        self.heads = heads
        self.grad_checkpoint = grad_checkpoint
        self.angle_encode = torch.nn.Linear(NUM_ANGLES, dim)
        self.registers = torch.nn.Parameter(torch.randn(registers, dim) * 0.02)
        self.register_buffer("dist_edges", torch.linspace(1, 30, DIST_BINS - 1))
        self.dist_bias = torch.nn.Embedding(DIST_BINS, heads)
        self.sep_bias = torch.nn.Embedding(2 * MAX_SEPARATION + 1, heads)
        torch.nn.init.normal_(self.dist_bias.weight, std=0.02)
        torch.nn.init.normal_(self.sep_bias.weight, std=0.02)
        scale = (2 * num_layers) ** -0.5
        self.blocks = torch.nn.ModuleList([Block(dim, heads, dropout, scale) for _ in range(num_layers)])
        self.norm = torch.nn.LayerNorm(dim)

    def pair_bias(self, pos: torch.Tensor, valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """(B, heads, length, length) bias for the (B, length) token layout [registers, residues, padding]."""
        batch, length = valid.shape
        residues = pos.size(1)
        num_registers = self.registers.size(0)
        # the matrix-product form is several times faster on GPU; precise enough for centred coordinates in fp32
        with torch.autocast(pos.device.type, enabled=False):
            dist = torch.cdist(pos, pos, compute_mode="use_mm_for_euclid_dist")
        index = torch.arange(residues, device=pos.device)
        separation = (index[None, :] - index[:, None]).clamp(-MAX_SEPARATION, MAX_SEPARATION) + MAX_SEPARATION
        pairs = self.dist_bias(torch.bucketize(dist, self.dist_edges)) + self.sep_bias(separation)

        # one copy, already in the attention's precision and layout (the efficient kernel wants it contiguous)
        bias = pairs.new_zeros((batch, self.heads, length, length), dtype=dtype)
        end = num_registers + residues
        bias[:, :, num_registers:end, num_registers:end] = pairs.permute(0, 3, 1, 2)
        # padding is only ever masked as a key, so every query row keeps the registers and no row is all -inf
        return bias.masked_fill_(~valid[:, None, None, :], float("-inf"))

    def forward(self, x: torch.Tensor, batch: Data, layers: list | None = None) -> torch.Tensor:
        """(N, dim) node features in, (N, dim) out; ``layers`` collects the input and every block's output."""
        if batch.batch is None:
            node_batch = batch.x.new_zeros(x.size(0))
            ptr = torch.tensor([0, x.size(0)], device=x.device)
        else:
            node_batch, ptr = batch.batch, batch.ptr
        x = x + self.angle_encode(chain_angles(batch.pos, ptr))
        if layers is not None:
            layers.append(x)

        pos, mask = to_dense_batch(batch.pos, node_batch)
        graphs, num_registers = mask.size(0), self.registers.size(0)
        # the memory-efficient attention kernel wants the length aligned
        length = -(-(num_registers + mask.size(1)) // 8) * 8
        valid = mask.new_zeros(graphs, length)
        valid[:, :num_registers] = True
        valid[:, num_registers : num_registers + mask.size(1)] = mask
        is_residue = valid.clone()
        is_residue[:, :num_registers] = False
        is_residue = is_residue[valid]  # which packed tokens are residues, in node order
        tokens = x.new_empty(is_residue.size(0), x.size(1))
        tokens[is_residue] = x
        tokens[~is_residue] = self.registers.repeat(graphs, 1).to(x.dtype)
        # in the autocast precision from the start: autocast would otherwise make, and keep for backward, a
        # low-precision copy of the bias in every layer
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        bias = self.pair_bias(pos, valid, dtype)

        def residues(h):
            return self.norm(h[is_residue])

        for i, block in enumerate(self.blocks):
            if self.grad_checkpoint and self.training:
                tokens = checkpoint(block, tokens, valid, bias, use_reentrant=False)
            else:
                tokens = block(tokens, valid, bias)
            if layers is not None and i < len(self.blocks) - 1:
                layers.append(residues(tokens))
        out = residues(tokens)
        if layers is not None:
            layers.append(out)
        return out
