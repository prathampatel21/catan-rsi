"""Compare serial and ordered parallel loaders on real pilot shards."""
import asyncio
import torch
import qualia
from policy.train import load


def main():
    serial, serial_info = load(["data/repair_pilot"], io_workers=1)
    parallel, parallel_info = load(["data/repair_pilot"], io_workers=6)
    metadata_equal = serial_info == parallel_info
    tensors_equal = all(torch.equal(a, b) for split in serial for a, b in zip(serial[split], parallel[split]))
    if not metadata_equal or not tensors_equal:
        raise AssertionError("parallel loader differs from serial loader")
    row = {"games": serial_info["games"], "train_decisions": serial_info["train_decisions"],
           "validation_decisions": serial_info["validation_decisions"],
           "metadata_equal": metadata_equal, "tensors_equal": tensors_equal}
    receipt = asyncio.run(qualia.table("catan-parallel-loader-check", title="Parallel loader equivalence").write(
        [row], row_ids=["real-pilot-serial-vs-parallel"]))
    print("LOADER CHECK", row, "TABLE", receipt, flush=True)


if __name__ == "__main__":
    main()
