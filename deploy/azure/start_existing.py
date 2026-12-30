"""Start on the existing ACA plan using revision-local, verified assets."""

import hashlib
import os
from pathlib import Path
import shutil
import time
from urllib.request import urlopen


ASSETS = Path("/mnt/triadrank")
DICTIONARY = "e0c7164042820f89d75993195971fcdfc9371c422943cdfeaa4eafbb4ff2d1e6"
# Only public artifacts from the existing v1.1.1 repositories, verified before use.
FILES = [
    ("category-encoder", "31bc0db5c80af07a5edaa7afaad658a30c70e880", "best_model.pt",
     "fd561f4df4865f4458b58dedea89779cf70e913c957d2cee23cead864a391fec"),
    ("category-encoder", "31bc0db5c80af07a5edaa7afaad658a30c70e880", "category_mapping.json",
     "b8679d53d2861754eff28893b5343c36c7ace4609ecdb2004d5ec8eb5ef4d957"),
    ("cross-encoder", "fe4526f0dcdb3540ff6f324093ede8498243a1b4", "best_model.pt",
     "659a0f8e0fc33c95f824456f4763ecdd1a1ea8380eb18cd7241b1f255e134f3d"),
]


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Integrity check failed for {path.name}")


def main():
    if not os.environ.get("TRIADRANK_API_KEY", "").strip():
        raise RuntimeError("Missing API key")
    dictionary = ASSETS / "skill_db.json"
    verify(dictionary, DICTIONARY)
    shutil.copyfile(dictionary, "/app/data/skill_db.json")
    for repo, revision, name, digest in FILES:
        target = Path("/app/checkpoints") / repo.replace("-", "_") / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            verify(target, digest)
            continue
        temp = target.with_suffix(".part")
        url = f"https://huggingface.co/Akuma1da/{repo}/resolve/{revision}/{name}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response, temp.open("wb") as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
                verify(temp, digest)
                temp.replace(target)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            finally:
                temp.unlink(missing_ok=True)
        print(f"Verified {repo}/{name}", flush=True)
    os.environ.update(HF_HOME=str(ASSETS), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TRIADRANK_ENV="production")
    os.execvp("uvicorn", ["uvicorn", "api.main:app", "--host", "0.0.0.0",
                         "--port", "8000", "--workers", "1"])


if __name__ == "__main__":
    main()
