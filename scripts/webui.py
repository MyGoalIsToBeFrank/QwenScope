"""Start the local QwenScope visual_v0 web interface."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="启动 Qwen3-0.6B 逐 token 计算可视化 WebUI。"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="启动后不自动打开浏览器。",
    )
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{display_host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"QwenScope visual_v0：{url}")
    print("按 Ctrl+C 停止。首次打开页面时将模型载入 CUDA。")
    uvicorn.run(
        "visual_v0.backend.app:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
