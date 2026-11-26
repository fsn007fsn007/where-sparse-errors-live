import torch


def blocks_to_pos(blk, B, SINK):
    blk = blk.to(torch.long)
    rows, k = blk.shape
    B, SINK = int(B), int(SINK)
    device = blk.device
    base = torch.arange(B, dtype=torch.long, device=device)
    pos = blk[:, :, None] * B + base[None, None, :]
    bad = (blk[:, :, None] < 0) | (pos < SINK)
    pos = torch.where(bad, torch.full_like(pos, -1), pos)
    return pos.reshape(rows, k * B).to(torch.int32)
