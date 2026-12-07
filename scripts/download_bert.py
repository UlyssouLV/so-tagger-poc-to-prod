"""Download the fine-tuned DistilBERT weights (too large for git) from the GitHub Release."""
import io
import urllib.request
import zipfile

from so_tagger import config

REPO = "UlyssouLV/so-tagger-poc-to-prod"
ASSET = f"{config.DL_MODEL_DIR.name}.zip"
URL = f"https://github.com/{REPO}/releases/latest/download/{ASSET}"


def main() -> None:
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(config.MODELS_DIR)
    print(f"Model extracted to {config.DL_MODEL_DIR}")


if __name__ == "__main__":
    main()
