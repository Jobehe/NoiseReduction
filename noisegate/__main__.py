import sys


def main() -> None:
    try:
        from noisegate.app import run
    except ImportError as exc:
        missing = getattr(exc, "name", "") or ""
        if missing == "tkinter" or "tkinter" in str(exc):
            print(
                "Tkinter is required. On Debian/Ubuntu: sudo apt install python3-tk",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        raise
    run()


if __name__ == "__main__":
    main()
