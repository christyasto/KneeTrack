"""Backend operations. Archives copy and verify; they never retire source data."""
import argparse
import contextlib
import getpass
import json
import os
import shutil
import sqlite3
from pathlib import Path

from .auth import PASSWORDS
from .bundle import code_hashes, runtime_versions
from .common import (ServiceLock, canonical, new_id, private_path, read_json, sha256_file, utc_now, write_json)
from .repository import Repository
from .settings import Settings


def reset_sessions(repository, identifiers, apply=False):
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Select explicit unique session IDs")
    with ServiceLock(repository.root):
        selected = []
        for identifier in identifiers:
            row = repository.session(identifier)
            if row["status"] not in ("draft", "upload_failed") or row["source_name"] or row["source_complete"]:
                raise ValueError("Reset accepts only drafts/clean upload_failed sessions; complete sources are retained")
            partials = list((repository.root / "staging").glob(identifier + ".*.part"))
            if partials:
                raise ValueError("Quarantined staging requires inspection; reset will not remove uncertain full bytes")
            selected.append({"id":identifier,"status":row["status"]})
        if apply:
            with repository.transaction() as connection:
                for row in selected:
                    updated = connection.execute(
                        "UPDATE sessions SET status='expired',reserved=0,storage_reserved=0 WHERE id=? AND status=? AND source_name IS NULL",
                        (row["id"],row["status"])).rowcount
                    if updated != 1:
                        raise ValueError("A selected state changed; reset was rolled back")
                repository.audit(connection,"manual_reset",context={"session_ids":identifiers,"count":len(selected)})
        return {"apply":apply,"count":len(selected),"sessions":selected}


def snapshot_plan(repository, destination):
    settings = repository.settings
    source, destination = settings.data_dir.resolve(), Path(destination).resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Choose a separate archive destination outside the application data tree")
    if destination.exists():
        raise ValueError("Choose a new archive directory; existing destinations are never overwritten")
    files = []
    for entry in source.rglob("*"):
        if entry.is_symlink():
            raise ValueError("Archives reject symlinks")
        if entry.is_file() and entry.name not in ("service.lock","knee.sqlite3","knee.sqlite3-wal","knee.sqlite3-shm"):
            if entry.parent.name == "staging" and entry.suffix == ".part":
                row = repository.one("SELECT source_complete FROM sessions WHERE id=?", (entry.name.split(".")[0],))
                if row is None or not row["source_complete"]:
                    raise ValueError("Inspect/clean incomplete staging with the service stopped before archiving")
            files.append(entry)
    return source,destination,files


def verify_archive(path):
    path=Path(path).resolve()
    manifest=read_json(path/"archive-manifest.json")
    actual = set()
    for candidate in path.rglob("*"):
        if candidate.is_symlink():
            raise ValueError("Archive symlinks are prohibited")
        if candidate.is_file() and candidate != path/"archive-manifest.json":
            actual.add(candidate.relative_to(path).as_posix())
    expected = [entry["path"] for entry in manifest["files"]]
    if len(expected) != len(set(expected)) or actual != set(expected):
        raise ValueError("Archive file count/scope verification failed")
    for entry in manifest["files"]:
        candidate=private_path(path,entry["path"])
        if candidate.stat().st_size != entry["size_bytes"] or sha256_file(candidate) != entry["sha256"]:
            raise ValueError("Archive byte verification failed")
    database=path/"data"/"knee.sqlite3"
    connection=sqlite3.connect(database.as_uri()+"?mode=ro&immutable=1",uri=True)
    connection.row_factory=sqlite3.Row
    try:
        if connection.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
            raise ValueError("Archive database integrity check failed")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Archive foreign-key check failed")
        ready=connection.execute("SELECT s.id,f.path,f.size_bytes,f.sha256 FROM sessions s "
                                 "LEFT JOIN files f ON f.session_id=s.id WHERE s.status='ready'").fetchall()
        for row in ready:
            if row["path"] is None:
                raise ValueError("A ready archive row has no result")
            result=private_path(path/"data"/"results",row["path"])
            if result.stat().st_size != row["size_bytes"] or sha256_file(result) != row["sha256"]:
                raise ValueError("A ready result does not match archive metadata")
    finally:
        connection.close()
    return {"verified":True,"files":len(manifest["files"]),"ready_sessions":len(ready),"archive_id":manifest["archive_id"]}


def snapshot(settings,destination,apply=False,operator=None):
    repository=Repository(settings)
    with ServiceLock(settings.data_dir):
        if repository.one("SELECT 1 FROM sessions WHERE status IN ('uploading','verifying','processing')"):
            raise ValueError("Active/interrupted sessions remain; stop the service and run guarded recover before snapshot")
        source,destination,files=snapshot_plan(repository,destination)
        estimate=sum(p.stat().st_size for p in files)+repository.database.stat().st_size
        if not apply:
            return {"apply":False,"destination":str(destination),"scope":"whole stopped application and approved release",
                    "data_file_count":len(files)+1,"data_bytes":estimate}
        if operator is None:
            try:
                operator = getpass.getuser()
            except (ImportError, OSError):
                raise ValueError("Supply an explicit operator identity before creating the archive")
        if not operator:
            raise ValueError("An operator identity is required")
        destination.mkdir(mode=0o700,parents=True,exist_ok=False)
        data=destination/"data";data.mkdir()
        # SQLite backup gives an explicit consistent snapshot, including any WAL.
        with contextlib.closing(repository.connect()) as original:
            with contextlib.closing(sqlite3.connect(data/"knee.sqlite3")) as copied:
                original.backup(copied)
                copied.commit()
        for entry in files:
            output=data/entry.relative_to(source)
            output.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(entry,output)
        if settings.release_dir.exists():
            for entry in settings.release_dir.rglob("*"):
                if entry.is_symlink():
                    raise ValueError("Release symlinks are not archived")
                if entry.is_file():
                    output=destination/"release"/entry.relative_to(settings.release_dir)
                    output.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(entry,output)
        entries=[{"path":p.relative_to(destination).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha256_file(p)}
                 for p in sorted(destination.rglob("*")) if p.is_file()]
        manifest={"archive_id":new_id(),"created_at":utc_now(),"operator":operator,"destination":str(destination),
                  "scope":"whole stopped application; secrets protected separately","code_hashes":code_hashes(),
                  "runtime_versions":runtime_versions(),"files":entries}
        write_json(destination/"archive-manifest.json",manifest)
        verified=verify_archive(destination)
        with repository.transaction() as connection:
            repository.audit(connection,"archive_verified",context={"archive_id":manifest["archive_id"],"count":len(entries)})
        return {**verified,"apply":True,"destination":str(destination),"local_originals_retained":True}


def restore(archive,destination,apply=False):
    archive,destination=Path(archive).resolve(),Path(destination).resolve()
    verified=verify_archive(archive)
    if destination.exists():
        raise ValueError("Restore requires a new empty path; no existing application data is overwritten")
    if destination.is_relative_to(archive) or archive.is_relative_to(destination):
        raise ValueError("Restore destination must be outside the archive tree")
    if not apply:
        return {**verified,"apply":False,"destination":str(destination)}
    shutil.copytree(archive/"data",destination)
    # Byte-by-byte readback uses the already validated archive manifest.
    manifest=read_json(archive/"archive-manifest.json")
    for entry in manifest["files"]:
        if entry["path"].startswith("data/"):
            copied=private_path(destination,entry["path"][5:])
            if copied.stat().st_size != entry["size_bytes"] or sha256_file(copied) != entry["sha256"]:
                raise ValueError("Restored data verification failed; originals and archive remain untouched")
    return {**verified,"apply":True,"destination":str(destination),"source_archive_retained":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    provision=commands.add_parser("provision")
    provision.add_argument("--username",required=True)
    provision.add_argument("--role",choices=["patient","physiotherapist"],required=True)
    provision.add_argument("--display-name",required=True)
    assign=commands.add_parser("assign")
    assign.add_argument("--therapist",required=True);assign.add_argument("--patient",required=True);assign.add_argument("--revoke",action="store_true")
    commands.add_parser("status")
    commands.add_parser("recover")
    reset=commands.add_parser("reset")
    reset.add_argument("--session-id",action="append",required=True);reset.add_argument("--apply",action="store_true")
    for name in ["snapshot","archive"]:
        command=commands.add_parser(name);command.add_argument("--destination",required=True);command.add_argument("--apply",action="store_true")
        command.add_argument("--operator",required=True)
    check=commands.add_parser("verify-archive");check.add_argument("--archive",required=True)
    command=commands.add_parser("restore");command.add_argument("--archive",required=True)
    command.add_argument("--destination",required=True);command.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    settings=Settings.from_env()
    if args.command in ("snapshot","archive"):
        outcome=snapshot(settings,args.destination,args.apply,args.operator)
    elif args.command=="restore":
        outcome=restore(args.archive,args.destination,args.apply)
    elif args.command=="verify-archive":
        outcome=verify_archive(args.archive)
    else:
        repository=Repository(settings)
        if args.command=="provision":
            if not 1<=len(args.username)<=100 or not 1<=len(args.display_name)<=120:
                raise ValueError("Invalid account/display-name length")
            password=getpass.getpass("New password (at least 12 characters): ")
            if len(password)<12 or password!=getpass.getpass("Confirm password: "):
                raise ValueError("Password length/confirmation failed")
            outcome={"user_id":repository.provision(args.username,PASSWORDS.hash(password),args.role,args.display_name)}
        elif args.command=="assign":
            repository.assign(args.therapist,args.patient,args.revoke);outcome={"updated":True}
        elif args.command=="status":
            outcome={"states":repository.all("SELECT status,count(*) count FROM sessions GROUP BY status"),
                     "reservations":repository.one("SELECT COALESCE(sum(reserved),0) pending,count(CASE WHEN job_state='running' THEN 1 END) running FROM sessions"),
                     "private_data_bytes":repository.data_bytes(),
                     "accounts":repository.all("SELECT id,username,role,display_name,active FROM users ORDER BY username")}
        elif args.command=="recover":
            with ServiceLock(settings.data_dir):
                repository.recover()
                with repository.transaction() as connection:repository.audit(connection,"manual_recovery")
            outcome={"recovered":True,"automatic_replay":False}
        else:
            outcome=reset_sessions(repository,args.session_id,args.apply)
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    main()

