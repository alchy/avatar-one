"""CLI entry point: `PYTHONPATH=python/src .venv/bin/python -m avatar_one.web --port 8766`."""

from __future__ import annotations

import argparse
import pathlib

from avatar_one.web.server import REPO_ROOT, create_server


def main() -> None:
    ap = argparse.ArgumentParser(description="Avatar One Studio – lokální prezentační webserver")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--repo", default=str(REPO_ROOT))
    args = ap.parse_args()

    srv = create_server(host=args.host, port=args.port, repo_root=pathlib.Path(args.repo))
    print(f"Avatar One Studio Web běží na http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
