"""Permite iniciar la API como `python -m api`."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=8010, reload=False)