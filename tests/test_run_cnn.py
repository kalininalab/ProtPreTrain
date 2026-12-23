"""The one-hot CNN baseline must ignore the padding that batching adds."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_cnn import PAD, build, collate, encode  # noqa: E402


def test_padding_does_not_change_the_embedding():
    """A short sequence embeds the same alone as it does batched with a much longer one."""
    torch.manual_seed(0)
    net = build(16, 3).eval()
    short, long = encode("ACDEFGHIK"), encode("MNPQRSTVWY" * 12)
    with torch.no_grad():
        alone = net.embed(short.unsqueeze(0))
        batched = net.embed(collate([(short, torch.tensor(0)), (long, torch.tensor(1))])[0])
    assert (collate([(short, torch.tensor(0)), (long, torch.tensor(1))])[0][0] == PAD).any()
    assert torch.allclose(alone[0], batched[0], atol=1e-5), (alone[0] - batched[0]).abs().max()


def test_unknown_residues_get_their_own_channel():
    """X is not silently mapped onto a standard amino acid."""
    assert encode("X")[0] == 20 and encode("A")[0] == 0
