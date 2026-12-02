"""Record the current GPU inventory; does not start a model workload."""
import asyncio
import os
import subprocess

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("Run with PYTHONHASHSEED=0")

import qualia


async def main():
    output = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True).stdout
    rows = []
    for index, line in enumerate(output.strip().splitlines()):
        name, memory = line.rsplit(",", 1)
        rows.append({"device_index": index, "device_name": name.strip(), "memory_total_mib": int(memory.strip())})
    table = qualia.table("catan-phase0-gpu-device", title="Inference calibration GPU inventory")
    receipt = await table.write(rows, row_ids=[f"device-{row['device_index']}" for row in rows])
    await table.flush()
    print("GPU inventory", rows)
    print("TABLE RECEIPT", receipt)


if __name__ == "__main__":
    asyncio.run(main())
