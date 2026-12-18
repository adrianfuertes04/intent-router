"""Prepare missing demo artifacts, then serve on loopback."""

from pathlib import Path

import uvicorn

from calibrate import main as calibrate
from train import main

if __name__ == "__main__":
    if not Path("router.joblib").is_file():
        main()
        calibrate()
    uvicorn.run("api:app", host="127.0.0.1", port=18103)
