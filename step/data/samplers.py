from typing import Iterator, List

import numpy as np
import torch.distributed as dist
from torch.utils.data import Sampler


class DynamicBatchSampler(Sampler[List[int]]):
    """Batch indices so that each batch holds at most max_num nodes, sharded evenly across DDP ranks.

    Batching is decided from precomputed lengths, so no sample is loaded to size it. Every rank builds the same batch
    list from a shared per-epoch seed and takes every world_size-th batch, truncated so all ranks run the same number
    of steps (DDP hangs otherwise). Use with use_distributed_sampler=False; Lightning calls set_epoch.
    """

    def __init__(self, lengths: np.ndarray, max_num: int, shuffle: bool = True, seed: int = 0):
        self.lengths = np.asarray(lengths)
        self.max_num = max_num
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.sampler = self  # Lightning calls set_epoch on batch_sampler.sampler, never on the batch sampler itself
        distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if distributed else 0
        self.world_size = dist.get_world_size() if distributed else 1
        self._cache = None

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for a new epoch."""
        self.epoch = epoch

    def _batches(self) -> List[List[int]]:
        if self._cache is not None and self._cache[0] == self.epoch:
            return self._cache[1]
        n = len(self.lengths)
        order = np.random.default_rng(self.seed + self.epoch).permutation(n) if self.shuffle else np.arange(n)
        batches, batch, num = [], [], 0
        for i, size in zip(order.tolist(), self.lengths[order].tolist(), strict=True):
            if batch and num + size > self.max_num:
                batches.append(batch)
                batch, num = [], 0
            batch.append(i)
            num += size
        if batch:
            batches.append(batch)
        steps = len(batches) // self.world_size
        batches = batches[self.rank : steps * self.world_size : self.world_size]
        self._cache = (self.epoch, batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


class BucketBatchSampler(Sampler[list[int]]):
    """Fixed-size batches of similar length, so little of a padded (batch, Lmax) grid is padding.

    Shuffle, sort every pool of ``pool`` global batches by length, cut into batches, shuffle the batches; each rank takes
    every world_size-th one. The remainder (under one global batch) is dropped. Use with use_distributed_sampler=False.
    """

    def __init__(self, lengths: np.ndarray, batch_size: int, pool: int = 100, seed: int = 0):
        self.lengths, self.batch_size, self.pool, self.seed, self.epoch = (
            np.asarray(lengths),
            batch_size,
            pool,
            seed,
            0,
        )
        distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if distributed else 0
        self.world_size = dist.get_world_size() if distributed else 1
        self.sampler = self  # as above, so that epochs reshuffle

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for a new epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.lengths) // (self.batch_size * self.world_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        n, size = len(self.lengths), self.batch_size
        order = rng.permutation(n)
        pools = np.arange(n) // (size * self.world_size * self.pool)
        order = order[np.lexsort((self.lengths[order], pools))]
        batches = order[: len(self) * self.world_size * size].reshape(-1, size)
        for i in rng.permutation(len(batches))[self.rank :: self.world_size]:
            yield batches[i].tolist()


class CellBatchSampler(Sampler[list[int]]):
    """Consecutive batches of at most ``batch_size`` samples whose padded grid ``len * max_length**2`` fits ``max_cells``.

    Keeps the dataset order (embeddings stay aligned with their split) while bounding the memory of all-pairs attention
    biases, which a fixed batch of 256 with one long protein does not. A sample over the budget gets a batch of its own.
    """

    def __init__(self, lengths: np.ndarray, batch_size: int, max_cells: int):
        self.batches, batch, longest = [], [], 0
        for i, size in enumerate(np.asarray(lengths).tolist()):
            if batch and (len(batch) == batch_size or (len(batch) + 1) * max(longest, size) ** 2 > max_cells):
                self.batches.append(batch)
                batch, longest = [], 0
            batch.append(i)
            longest = max(longest, size)
        if batch:
            self.batches.append(batch)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)
