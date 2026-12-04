#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Attribute removed lines and file history in a read-only local Git comparison."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

DEFAULT_IDENTITIES = ("Shubham Bhawsar", "shubhamNvidia", "shbhawsar")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+")
BLAME = re.compile(r"^([0-9a-f]{40,64}) \d+ (\d+)(?: \d+)?$", re.MULTILINE)
TRAILER = re.compile(r"(.+?)\s*<([^<>]+)>\s*$")


def git(repo: Path, *args: str) -> str:
    executable = shutil.which("git")
    if executable is None:
        msg = "Git is required for the attribution check"
        raise FileNotFoundError(msg)
    result = subprocess.run(  # noqa: S603 - Git is selected from PATH and invoked without a shell.
        [str(Path(executable).resolve()), "--no-optional-locks", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout.decode("utf-8", errors="surrogateescape")


def identities(name: str, email: str) -> set[str]:
    email = email.strip().casefold()
    local = email.partition("@")[0]
    # GitHub's noreply addresses can begin with the numeric account ID.
    if email.endswith("@users.noreply.github.com"):
        local = re.sub(r"^\d+\+", "", local)
    return {name.strip().casefold(), email, local} - {""}


def attributed_commits(repo: Path, base: str, aliases: set[str]) -> set[str]:
    fields = git(
        repo,
        "log",
        "-z",
        "--format=%H%x00%aN%x00%aE%x00%(trailers:key=Co-authored-by,valueonly,separator=%x1f)",
        base,
    ).split("\0")[:-1]
    if len(fields) % 4:
        msg = "Git returned an incomplete author record"
        raise ValueError(msg)
    commits = set()
    for sha, author, email, trailers in zip(fields[::4], fields[1::4], fields[2::4], fields[3::4], strict=True):
        people = identities(author, email)
        for trailer in trailers.split("\x1f"):
            match = TRAILER.fullmatch(trailer.strip())
            if match:
                people.update(identities(*match.groups()))
        if aliases.intersection(people):
            commits.add(sha)
    return commits


def changed_paths(repo: Path, base: str, head: str) -> list[tuple[str, str, str]]:
    fields = iter(
        git(repo, "diff", "--no-ext-diff", "--name-status", "--find-renames", "-z", base, head).split("\0")[:-1]
    )
    paths = []
    for status in fields:
        old = next(fields)
        new = next(fields) if status.startswith(("R", "C")) else old
        paths.append((status, old, new))
    return paths


def changed_authored_lines(
    repo: Path, base: str, head: str, paths: tuple[str, str], owned: set[str]
) -> dict[str, list[int]]:
    old, new = paths
    diff = git(
        repo,
        "diff",
        "--no-ext-diff",
        "--no-color",
        "--find-renames",
        "--unified=0",
        base,
        head,
        "--",
        *dict.fromkeys((f":(literal){old}", f":(literal){new}")),
    )
    removed = set()
    for line in diff.splitlines():
        match = HUNK.match(line)
        if match:
            start = int(match[1])
            removed.update(range(start, start + int(match[2] or "1")))
    if not removed:
        return {}
    result: dict[str, list[int]] = defaultdict(list)
    for sha, line in BLAME.findall(git(repo, "blame", "--line-porcelain", base, "--", old)):
        number = int(line)
        if sha in owned and number in removed:
            result[sha].append(number)
    return dict(result)


def compare(repo: Path, base: str, head: str, authors: list[str]) -> dict:
    base = git(repo, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
    head = git(repo, "rev-parse", "--verify", f"{head}^{{commit}}").strip()
    owned = attributed_commits(repo, base, {author.strip().casefold() for author in authors})
    changed = changed_paths(repo, base, head)
    files = []
    for status, old, new in changed:
        if status.startswith("A") or not owned:
            continue
        history = [
            sha
            for sha in git(repo, "log", "--follow", "--format=%H", base, "--", f":(literal){old}").splitlines()
            if sha in owned
        ]
        if not history:
            continue
        lines = changed_authored_lines(repo, base, head, (old, new), owned)
        files.append(
            {
                "status": status,
                "old_path": old,
                "new_path": None if status.startswith("D") else new,
                "history_commits": history,
                "removed_or_replaced_old_lines": lines,
            }
        )
    return {
        "base": base,
        "head": head,
        "author_aliases": authors,
        "attributed_commit_count": len(owned),
        "changed_file_count": len(changed),
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Local Git checkout")
    parser.add_argument("--base", required=True, help="Baseline commit, usually the PR merge base")
    parser.add_argument("--head", required=True, help="PR head commit")
    parser.add_argument("--author", action="append", help="Exact author name, email, or login, repeatable")
    args = parser.parse_args()
    try:
        result = compare(args.repo, args.base, args.head, args.author or list(DEFAULT_IDENTITIES))
    except subprocess.CalledProcessError as error:
        parser.exit(1, error.stderr.decode("utf-8", errors="replace"))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
