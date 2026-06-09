import threading
import webbrowser

import uvicorn

from app.config import get_settings


def run_app(import_path: str, port: int) -> None:
    """메인 앱과 튜닝 스튜디오를 HTTP 서버로 실행합니다."""

    settings = get_settings()
    url = f"http://localhost:{port}"

    if settings.open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    print(f"Daily Oneline 서버를 실행합니다: {url}")
    uvicorn.run(import_path, host="0.0.0.0", port=port, reload=False)
