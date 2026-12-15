from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import threading
import webbrowser

from deepsquat.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, VIEWS, ConfigError, load_config

BROWSER_DELAY_SEC = 1.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m deepsquat",
        description="웹캠으로 스쿼트 자세를 판정하는 웹 앱을 실행합니다.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="설정 파일 경로")
    parser.add_argument("--host", help="서버 주소 (기본값은 설정 파일의 server.host)")
    parser.add_argument("--port", type=int, help="서버 포트 (기본값은 설정 파일의 server.port)")
    parser.add_argument("--view", choices=VIEWS, help="시작할 때의 촬영 방향")
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않습니다")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("deepsquat").setLevel(logging.INFO)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    try:
        config = load_config(args.config)
    except ConfigError as error:
        raise SystemExit(f"설정 오류: {error}") from error

    server = dataclasses.replace(
        config.server,
        host=args.host or config.server.host,
        port=args.port or config.server.port,
        open_browser=config.server.open_browser and not args.no_browser,
    )
    config = dataclasses.replace(config, server=server)
    if args.view:
        config = config.with_view(args.view)
    url = f"http://{server.host}:{server.port}"

    def on_ready() -> None:
        print(f"\nDeepSquat 준비 완료: {url}\n종료하려면 Ctrl+C를 누르세요.\n", flush=True)
        if server.open_browser:
            threading.Timer(BROWSER_DELAY_SEC, webbrowser.open, args=(url,)).start()

    import uvicorn

    from deepsquat.server import create_app

    print("관절 인식 모델을 불러오는 중입니다. 처음 실행하면 모델을 내려받느라 몇 분 걸릴 수 있습니다.", flush=True)
    app = create_app(config, on_ready=on_ready)
    uvicorn.run(app, host=server.host, port=server.port, log_level="warning")


if __name__ == "__main__":
    main()
