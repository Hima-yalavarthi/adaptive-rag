"""Start the local demo: python -m src.api"""

import uvicorn


def main() -> None:
    """Start the demo on http://127.0.0.1:8000."""
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
