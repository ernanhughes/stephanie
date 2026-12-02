import uvicorn
import os

from dotenv import load_dotenv


def main():
    # Load a repo-root .env before reading SIS_HOST/SIS_PORT so values written
    # there take effect. Real environment variables are not overwritten.
    #
    # Ports (clearly configurable from the environment):
    #   SIS_HOST (default 127.0.0.1) + SIS_PORT (default 9000) -> main SIS app
    #   SIS_PROMPT_HOST (default SIS_HOST) + SIS_PROMPT_PORT (default 9001)
    #     -> isolated prompt-only host (sis/prompt_host.py)
    load_dotenv()
    uvicorn.run(
        "sis.main:app",
        # Keep local development private by default. Remote exposure requires
        # an explicitly configured host and an independently verified auth layer.
        host=os.environ.get("SIS_HOST", "127.0.0.1"),
        port=int(os.environ.get("SIS_PORT", "9000")),
        reload=True,
        reload_dirs=["sis"],
    )


if __name__ == "__main__":
    main()
