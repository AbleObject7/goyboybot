"""``python -m ml.studio`` starts the Studio at http://localhost:8001."""
from __future__ import annotations

import argparse
import os
import threading
import webbrowser


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.studio", description="ML Training Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()

    import uvicorn

    from ml.studio import backend
    from ml.studio.server import app

    url = f"http://localhost:{args.port}"
    print(f"ML Training Studio ({backend.name()} backend) at {url}")
    if not args.no_browser and not os.environ.get("STUDIO_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
