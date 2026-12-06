"""Fail loudly when a change would silently invalidate model approval.

The app only admits a model release whose recorded code hashes and Python/NumPy
versions match the running image exactly (knee_demo/bundle.py, admit_release).
If they differ, the app still starts but analysis is quietly switched off.

This check compares the identity of the built image (written by CI as
release-identity.json) with the committed release-lock.json.

    python ops/check_release_lock.py --identity release-identity.json

Standard library only, so it runs on any Python 3.
"""
import argparse
import json
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["adapter_code_hash", "code_hashes", "runtime_versions"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--identity", required=True, help="JSON printed by the image (code hashes and runtime)")
    parser.add_argument("--lock", default=str(APP_ROOT / "release-lock.json"))
    args = parser.parse_args()

    identity = json.loads(Path(args.identity).read_text(encoding="utf-8"))
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    problems = []
    for field in FIELDS:
        if identity.get(field) != lock.get(field):
            problems.append(f"- {field}\n    lock:  {json.dumps(lock.get(field))}\n    image: {json.dumps(identity.get(field))}")

    if problems:
        print("RELEASE LOCK MISMATCH: this change would invalidate model approval.\n")
        print("\n".join(problems))
        print("\nIf the change is intended (agreed with the team):")
        print("  1. update release-lock.json with the image values above in the same pull request;")
        print("  2. re-export the model files with the new code/runtime and re-run release verify/approve;")
        print("  3. rebuild the release with knee-rehab-ml/scripts/build_app_model.py so its adapter_code_hash matches.")
        print("Otherwise, revert the change to knee_demo/{schemas,raw,forest,bundle,exports}.py or the runtime pins.")
        return 1

    release = lock.get("approved_release")
    print("Release lock OK: code and runtime match release-lock.json"
          + (f" (approved release {release})." if release else " (no approved model release recorded yet)."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
