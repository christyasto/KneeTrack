"""Loopback-only test server. Handwritten trees are never a production release."""
import argparse
import secrets
from pathlib import Path

import uvicorn

from knee_demo.app import create_app
from knee_demo.auth import PASSWORDS
from knee_demo.repository import Repository
from knee_demo.settings import Settings
from tests.fixtures import build_test_release


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True)
    parser.add_argument("--cert",required=True)
    parser.add_argument("--key",required=True)
    parser.add_argument("--port",type=int,default=9443)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    settings=Settings(data_dir=root/"data",release_dir=root/"release",signing_secret=secrets.token_urlsafe(32),
                      origin=f"https://localhost:{args.port}",allow_test_release=True)
    build_test_release(settings.release_dir,settings)
    repository=Repository(settings)
    password=PASSWORDS.hash("Correct-test-only-password!")
    patient=repository.provision("patient_a",password,"patient","Synthetic patient A")
    repository.provision("patient_b",password,"patient","Synthetic patient B")
    therapist=repository.provision("therapist",password,"physiotherapist","Synthetic therapist")
    repository.assign(therapist,patient)
    uvicorn.run(create_app(settings),host="127.0.0.1",port=args.port,workers=1,access_log=False,
                ssl_certfile=args.cert,ssl_keyfile=args.key)


if __name__=="__main__":
    main()

