"""Fetch the raw files of the downstream datasets and verify them against pinned SHA-256 hashes.

    python scripts/download_downstream.py fluorescence stability homology deeploc   # no names: all of them
    python scripts/download_downstream.py --check                                   # verify only, never downloads

Run from the repository root; files go to data/<dataset>/raw, archives to data/<dataset>/download. A raw file with other
bytes than pinned is an error, never overwritten. Standard library only, so --check also runs on the cluster submit node.

Sources:

- Labels and splits: the JSON files of TAPE (Rao et al. 2019), from its public S3 bucket, no account needed.
- Structures (homology_db, stability_db, the GFP model): release assets of the private GitHub repo DATA_REPO, fetched with
  the gh CLI, so they need `gh auth login` and collaborator access to that repo. The assets are byte-identical copies of
  the original W&B artifacts rindti/<task>/<task>_dataset:v0. AlphaFold DB no longer serves the v4 GFP model, and its
  current v6 has other coordinates, so it cannot stand in.
- DeepLoc: built by scripts/build_deeploc.py, which pins its downloads and needs the project environment.
- Enzyme Class: built by scripts/build_enzymeclass.py from ProteinShake's Zenodo file (needs uv, for fastavro).

DTI has no source: rindti/dti/dti_dataset holds no versions, and nothing else in the repo's history records its files.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DATA_REPO = "ilsenatorov/step-data"
DATA_TAG = "v1"
TAPE = "https://s3.amazonaws.com/songlabdata/proteindata/data_raw_pytorch/{}.tar.gz"

DATASETS = {
    "fluorescence": [
        {
            "url": TAPE.format("fluorescence"),
            "sha256": "3c7caffd28a40f0dc8791fa311f90af4423654bd90c72fdc1e5bb191c79e175a",
            "files": {
                "fluorescence_train.json": "0a57cc0d1424ae67777bf3f836b559acab7f73063f6a928ddb833eb04640a156",
                "fluorescence_valid.json": "7aab37c3b7ff18553d16ce172b828178ecd7fd4968e9b29852192953f9b90a0f",
                "fluorescence_test.json": "54880bbf5007a2fcdcd4c512a595183a938b8f0ef03e4a254554b09aa865c7b4",
            },
        },
        {
            "release": "fluorescence_dataset.tar.gz",
            "sha256": "06474e9d90c35049348b3afa9d19581d7343d911dfa2ccae7de51aec480adb9b",
            "files": {"AF-P42212-F1-model_v4.pdb": "e631a927489eae248fd8f213a5661a4dee7d8d09c0a09a1fdced5442e94f6252"},
        },
    ],
    "stability": [
        {
            "url": TAPE.format("stability"),
            "sha256": "4287f9feae50327f2492a56b2063c597ad42ea2e612703bc7263e22801e335f6",
            "files": {
                "stability_train.json": "f9890515d6891d07abcd59a90ce3c029666e05a812365f51f6c89486ae8aecf6",
                "stability_valid.json": "650eef53159a79c204b47dfd2935ba1f2ad0d16edeed53cb5b8e6781071a8c56",
                "stability_test.json": "5a24af2101c5a7f135cff7eb047329f3aa8d7f8082aeb8214696ec5a67ad89cc",
            },
        },
        {
            "release": "stability_dataset.tar.gz",
            "sha256": "9667c1407cbbe3733386ba004698e3c5d319eaabc7c160ece8713f1918261217",
            "files": {
                "stability_db": "36e827ffc5b6ed33d85f04521d968d6138c15dd234ff761a19290c4b01c53e08",
                "stability_db.index": "5939b834beaabc2b219e6909fe5279d64efc99bae5432b6b056526b5ce97a6e8",
                "stability_db.lookup": "580185663fc84b412f60b0e641de2cf2033c335390aa1b63e8ef70ad156ea359",
                "stability_db.dbtype": "42f4aeb81c1ef81f771f3de8abca9dcf66901c575530e7672e4b1146474ae650",
            },
        },
    ],
    "homology": [
        {
            "url": TAPE.format("remote_homology"),
            "sha256": "49b8917730adabca8fb33878cd6cbe433f95ba9c22ccc06834a0171021c44b61",
            "files": {
                "remote_homology_train.json": "c403df72a169db2b71787725fe2892bb6b145a51e59de2ce8fc5cb77944ac848",
                "remote_homology_valid.json": "100b52cd2ce6a9683ec9352c8afcda9aac066d245f1086b986ba8bd834520847",
                "remote_homology_test_fold_holdout.json": (
                    "ec985619454dce731a4f147807473d12a26e30b2461e6258ef23f180bba76894"
                ),
                "remote_homology_test_superfamily_holdout.json": (
                    "f154577e28af88e86f74f91b203779b1ca6e01fbdee475d55de3c0723134c348"
                ),
                "remote_homology_test_family_holdout.json": (
                    "f51add84ca85d53c5d32d2a7a73412b8200ab1ddcbdd3c81ea8c46f6ef5b72de"
                ),
            },
        },
        {
            "release": "homology_dataset.tar.gz",
            "sha256": "1317ddd6b76fcbb08dcc4d0542a55c6eaa5b5703bbad352dd0f981ad3b6a4dfb",
            "files": {
                "homology_db": "eecb181729f8ea5e5bc3ed9cef723119a10619cb7ada33db0ba27b838bf48c8a",
                "homology_db.index": "2b52376842a0183780dc75cf638da8b07e60a77a03f3a76220f5cc5ef279bf2e",
                "homology_db.lookup": "f4c37908d5e07d0026791eec66cec3d2ee7bc6950d46da2fbb771941ea3a2ffb",
                "homology_db.dbtype": "42f4aeb81c1ef81f771f3de8abca9dcf66901c575530e7672e4b1146474ae650",
            },
        },
    ],
    "deeploc": [
        {
            "build": "build_deeploc.py",
            "files": {
                "deeploc_train.json": "7cb4eaf6fd660304e1522fb22d366ed98f0b6f8a5eb803af9af2522a95fb61df",
                "deeploc_valid.json": "43c88e69f0c1f60152a34c8d35d898122923efa98e852bdc4f0985c392255a1b",
                "deeploc_test.json": "4f59594c7b7fd5178e1966e547f52e75043e478f2bf936b1a34489ebe8d1f1aa",
                "deeploc_structures.h5": "c365eee6fa5d553d5310c3aff1bccfa204c37082ed1558754536a926665fce5f",
            },
        },
    ],
    "enzymeclass": [
        {
            "build": "build_enzymeclass.py",
            "with": "fastavro",
            "files": {
                "enzymeclass_train.json": "00f0151c99aefdd725be7ae3b956420e98eb728ff35e492a84967d27d7d935b1",
                "enzymeclass_valid.json": "75e900574ee4b19af8b0d03bbab673c95e4fe95f9dcd9dfbb917c99817dbd4bd",
                "enzymeclass_test.json": "ab731462a19f74d50bc2a8b439d63bcd632072f5e12017c75031bd42b7aed6c0",
            },
        },
    ],
}


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def missing_files(raw: Path, files: dict) -> list:
    """Pinned files not in raw yet. One present with other bytes raises: results built from it would not be comparable."""
    missing = []
    for name, pin in files.items():
        path = raw / name
        if not path.exists():
            missing.append(name)
        elif sha256(path) != pin:
            raise RuntimeError(
                f"{path}: sha256 {sha256(path)} is not the pinned {pin}. Results built from this file are not comparable; "
                f"delete it and the dataset's processed/ directory to fetch the pinned one."
            )
    return missing


def fetch_archive(source: dict, downloads: Path) -> Path:
    """The source's archive in downloads, fetched unless already there; only ever lands there with the pinned hash."""
    name = source["url"].rsplit("/", 1)[-1] if "url" in source else source["release"]
    path = downloads / name
    tmp = path.with_name(path.name + ".part")
    downloads.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if "url" in source:
            print(f"Downloading {source['url']}")
            with urllib.request.urlopen(source["url"], timeout=120) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
        else:
            print(f"Downloading {name} from {DATA_REPO} release {DATA_TAG}")
            with tempfile.TemporaryDirectory(dir=downloads) as root:
                cmd = ["gh", "release", "download", DATA_TAG, "--repo", DATA_REPO, "--pattern", name, "--dir", root]
                try:
                    failed = subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode != 0
                except FileNotFoundError:
                    failed = True
                if failed:
                    raise RuntimeError(
                        f"Could not fetch {name} from the private repo {DATA_REPO}. It needs the gh CLI, `gh auth login` "
                        "and collaborator access to that repo."
                    )
                shutil.move(str(Path(root) / name), tmp)
        actual = sha256(tmp)
        if actual != source["sha256"]:
            tmp.unlink()
            raise RuntimeError(f"{name}: sha256 {actual} is not the pinned {source['sha256']}: upstream changed")
        tmp.replace(path)
    elif sha256(path) != source["sha256"]:
        raise RuntimeError(f"{path}: sha256 is not the pinned {source['sha256']}; delete it to fetch it again")
    return path


def extract(archive: Path, raw: Path, files: dict, names: list) -> None:
    """Extract the named files flat into raw, matching by basename, so nothing else in the archive gets written."""
    raw.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for name in names:
            tmp = raw / f"{name}.part"
            with tar.extractfile(members[name]) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            actual = sha256(tmp)
            if actual != files[name]:
                tmp.unlink()
                raise RuntimeError(f"{archive}: {name} has sha256 {actual}, not the pinned {files[name]}")
            tmp.replace(raw / name)


def prepare(name: str, sources: list, root: Path, check: bool = False) -> bool:
    """Make data/<name>/raw hold exactly the pinned files. With check, only report; returns whether it is complete."""
    raw, complete = root / name / "raw", True
    for source in sources:
        missing = missing_files(raw, source["files"])
        if missing and check:
            print(f"{name}: missing {', '.join(missing)}")
            complete = False
        elif missing and "build" in source:
            script = Path(__file__).with_name(source["build"])
            # a build needing a package outside the project environment runs in a throwaway uv environment
            python = [sys.executable]
            if "with" in source:
                python = ["uv", "run", "--no-project", "--with", source["with"], "python"]
            subprocess.run([*python, str(script), "--root", str(root / name)], check=True)
            still_missing = missing_files(raw, source["files"])
            if still_missing:
                raise RuntimeError(f"{script.name} did not write {', '.join(still_missing)}")
        elif missing:
            extract(fetch_archive(source, root / name / "download"), raw, source["files"], missing)
    if complete:
        print(f"{name}: {sum(len(s['files']) for s in sources)} files match their pins")
    return complete


def main() -> int:
    """Prepare or check the named datasets; exits non-zero if --check finds one incomplete."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"Default: all of {', '.join(DATASETS)}")
    parser.add_argument("--check", action="store_true", help="Verify what is on disk, never download")
    args = parser.parse_args()
    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        parser.error(f"no pinned source for {', '.join(unknown)}; pinned: {', '.join(DATASETS)}")
    results = [prepare(name, DATASETS[name], Path("data"), args.check) for name in args.datasets or DATASETS]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
