import warp as wp
import importlib
from pathlib import Path
import re

def ensure_compiled(module_name: str, device: str | None = None) -> Path:
    wp.init()
    mod = importlib.import_module(module_name)
    dev = wp.get_device(device)
    wp.load_module(module=mod, device=dev)
    return Path(wp.config.kernel_cache_dir)


def find_latest_cache_files(cache_dir: Path, module_name: str) -> list[Path]:
    alt_name = module_name.replace(".", "_")
    result = []
    for ext in ("*.cpp", "*.cu"):
        matches = [
            p for p in cache_dir.rglob(ext)
            if module_name in p.name or alt_name in p.name
        ]
        if matches:
            # Sort oldest -> newest by modification time, take the newest [-1]
            matches.sort(key=lambda p: p.stat().st_mtime)
            result.append(matches[-1])
    return result


FUNC_HEADER_RE = re.compile(
    r"(?:CUDA_GLOBAL\s+|void\s+)([A-Za-z0-9_]+_(?:forward|backward))\s*\([^)]*\)\s*\{",
    re.MULTILINE,
)

def extract_brace_block(text: str, open_brace_pos: int) -> str:
    depth = 0
    for idx in range(open_brace_pos, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_pos : idx + 1]
    return text[open_brace_pos:]

def parse_file(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    records = []
    for match in FUNC_HEADER_RE.finditer(text):
        func_name = match.group(1)
        open_brace_pos = match.end() - 1
        body = extract_brace_block(text, open_brace_pos)

        loads   = len(re.findall(r"wp::(?:load|array_load)\b", body))
        stores  = len(re.findall(r"wp::(?:store|array_store|adj_array_store)\b", body))
        atomics = len(re.findall(r"wp::(?:adj_)?atomic_(?:add|sub)\b", body))

        if loads == 0 and stores == 0 and atomics == 0:
            continue  # skip empty outer CPU launcher wrappers

        records.append({
            "name": func_name,
            "direction": "backward" if "_backward" in func_name else "forward",
            "target": path.suffix,
            "loads": loads,
            "stores": stores,
            "atomics": atomics,
            "source": text[match.start() : open_brace_pos] + body,
        })
    return records

import argparse

def main():
    parser = argparse.ArgumentParser(description="Inspect Warp generated C++/CUDA kernels.")
    parser.add_argument("--module", default="src.warp_engine.kernels",
                        help="Python module containing @wp.kernel definitions")
    parser.add_argument("--device", default=None, help='"cpu" or "cuda:0"')
    parser.add_argument("--dump", default=None,
                        help="Substring of kernel name to print full C++/CUDA code")
    args = parser.parse_args()
    wp.config.quiet = True

    cache_dir = ensure_compiled(args.module, args.device)
    files = find_latest_cache_files(cache_dir, args.module)

    records = []
    for f in files:
        records.extend(parse_file(f))

    print("| Kernel | Dir | Target | Loads | Stores | Atomics |")
    print("|---|---|---|---:|---:|---:|")
    for r in records:
        print(
            f"| `{r['name']}` | {r['direction']} | {r['target']} | "
            f"{r['loads']} | {r['stores']} | {r['atomics']} |"
        )
        
    if args.dump:
        for r in records:
            if args.dump in r["name"]:
                print(f"\n// === {r['name']} ({r['target']}) ===")
                print(r["source"])


if __name__ == "__main__":
    main()