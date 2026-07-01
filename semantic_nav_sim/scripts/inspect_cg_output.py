import os
import sys
import json
import gzip
import pickle
from pathlib import Path


def load_file(path):
    path = str(path)

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    if path.endswith(".pkl.gz"):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)

    if path.endswith(".pt"):
        try:
            import torch
            return torch.load(path, map_location="cpu")
        except Exception as e:
            print("Failed to load .pt with torch:", e)
            raise

    raise ValueError(f"Unsupported file type: {path}")


def short_value(v, max_len=120):
    s = repr(v)
    if len(s) > max_len:
        return s[:max_len] + " ..."
    return s


def inspect(obj, name="root", depth=0, max_depth=4):
    indent = "  " * depth
    print(f"{indent}{name}: type={type(obj)}")

    if depth >= max_depth:
        print(f"{indent}  ... max depth reached")
        return

    if isinstance(obj, dict):
        print(f"{indent}  dict keys: {list(obj.keys())[:30]}")
        for k in list(obj.keys())[:10]:
            v = obj[k]
            if isinstance(v, (str, int, float, bool, type(None))):
                print(f"{indent}  {k}: {short_value(v)}")
            else:
                inspect(v, name=str(k), depth=depth + 1, max_depth=max_depth)

    elif isinstance(obj, (list, tuple)):
        print(f"{indent}  length: {len(obj)}")
        for i, item in enumerate(obj[:5]):
            inspect(item, name=f"[{i}]", depth=depth + 1, max_depth=max_depth)

    else:
        try:
            import numpy as np
            if isinstance(obj, np.ndarray):
                print(f"{indent}  ndarray shape={obj.shape}, dtype={obj.dtype}")
                if obj.size > 0:
                    print(f"{indent}  sample={obj.reshape(-1)[:10]}")
                return
        except Exception:
            pass

        try:
            import torch
            if isinstance(obj, torch.Tensor):
                print(f"{indent}  tensor shape={tuple(obj.shape)}, dtype={obj.dtype}")
                if obj.numel() > 0:
                    print(f"{indent}  sample={obj.reshape(-1)[:10]}")
                return
        except Exception:
            pass

        print(f"{indent}  value: {short_value(obj)}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_cg_output.py <file_path>")
        sys.exit(1)

    path = Path(sys.argv[1])
    print("Inspecting:", path)

    if not path.exists():
        print("File does not exist:", path)
        sys.exit(1)

    obj = load_file(path)
    inspect(obj)

    print("\nDone.")


if __name__ == "__main__":
    main()
