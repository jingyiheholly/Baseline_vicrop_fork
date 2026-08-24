"""
Print the UUID of the MIG slice with the most free memory, if it clears
--min_free_gb.  Prints nothing (exit 1) when every slice is busy.

Used to queue a run behind other jobs:

    uuid=$(python find_free_mig.py --min_free_gb 24) && \
        CUDA_VISIBLE_DEVICES=$uuid python run.py ...

The threshold deliberately defaults to "the slice is essentially empty" rather
than "the weights would just fit": squeezing a 16 GB model into the last few GB
of a slice someone else is using is how you OOM their job, not yours.
"""

import argparse
import re
import subprocess
import sys


def mig_uuids():
    """{(gpu_index, mig_device_index): uuid}"""
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    uuids, gpu = {}, None
    for line in out.splitlines():
        g = re.match(r"^GPU (\d+):", line)
        if g:
            gpu = int(g.group(1))
            continue
        m = re.match(r"\s+MIG .*Device\s+(\d+):\s+\(UUID:\s+(MIG-[0-9a-fA-F-]+)\)", line)
        if m and gpu is not None:
            uuids[(gpu, int(m.group(1)))] = m.group(2)
    return uuids


def mig_memory():
    """{(gpu_index, mig_device_index): (used_mib, total_mib)}"""
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    mem = {}
    for line in out.splitlines():
        m = re.match(r"^\|\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+(\d+)MiB\s+/\s+(\d+)MiB", line)
        if m:
            gpu, _gi, _ci, dev, used, total = (int(x) for x in m.groups())
            mem[(gpu, dev)] = (used, total)
    return mem


def best_free_slice(min_free_gb):
    uuids, mem = mig_uuids(), mig_memory()
    best, best_free = None, -1.0
    for key, uuid in uuids.items():
        if key not in mem:
            continue
        used, total = mem[key]
        free = (total - used) / 1024.0
        if free > best_free:
            best, best_free = uuid, free
    if best is not None and best_free >= min_free_gb:
        return best, best_free
    return None, best_free


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--min_free_gb", type=float, default=24.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    uuid, free = best_free_slice(args.min_free_gb)
    if args.verbose:
        print(f"best slice has {free:.1f} GB free (threshold {args.min_free_gb})",
              file=sys.stderr)
    if uuid is None:
        sys.exit(1)
    print(uuid)
