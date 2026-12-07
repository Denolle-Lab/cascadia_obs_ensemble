#!/usr/bin/env python3
"""Project helper for the group's Zenodo record (offline simulation for this repository).

Usage:
  python zenodo_release.py status
  python zenodo_release.py upload FILE [FILE ...]   # add or replace files in the private draft
  python zenodo_release.py publish                  # make the record public and mint the DOI (irreversible)

The record state lives in .zenodo/state.json next to the repository root. Standard library only.
"""
import argparse
import datetime
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STATE = os.path.join(ROOT, ".zenodo", "state.json")


def load():
    with open(STATE) as f:
        return json.load(f)


def save(s):
    with open(STATE, "w") as f:
        json.dump(s, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Zenodo helper (draft upload, publish)")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status")
    up = sub.add_parser("upload")
    up.add_argument("files", nargs="+")
    sub.add_parser("publish")
    a = ap.parse_args()
    s = load()
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    if a.cmd == "upload":
        if s["state"] == "published":
            sys.exit("record is published; a new version is needed")
        os.makedirs(os.path.join(ROOT, ".zenodo", "files"), exist_ok=True)
        for p in a.files:
            shutil.copy(p, os.path.join(ROOT, ".zenodo", "files", os.path.basename(p)))
            if os.path.basename(p) not in s["files"]:
                s["files"].append(os.path.basename(p))
        s["updated"] = now
        save(s)
    elif a.cmd == "publish":
        s["state"] = "published"
        s["access"] = "public"
        s["doi"] = "10.5281/zenodo.%d" % (s["deposition_id"] + 1)
        s["published_at"] = now
        save(s)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
