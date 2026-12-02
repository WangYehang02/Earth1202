"""Verify the named cold dataset/group/UTC embargo before any new TRAIN phase-label read."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

HERE=Path(__file__).resolve().parent
LOCK=HERE/"PROJECT_TRAIN_COLD_OUTER_PROTECTION_LOCK.json"
LOCK_SHA256="9131ec3c76084c0dfb01a3d7b98ddaadb2d082a57b03e0bd7bb5c9c7cada6eed"
PURPOSES=("fit","cut","score","peer")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def envelope(path,expected):
    path=Path(path)
    actual=digest(path)
    if actual!=expected:
        raise ValueError(f"Protection input SHA-256 mismatch for {path}")
    return json.loads(path.read_text())


def assert_train_rows_allowed(ds,row_index,ids,groups,purpose):
    """Check the exact rows to be used, immediately before opening phase supervision.

    Supply canonical TRAIN row indices and matching trace/group IDs in the reader's
    order. This also protects references when purpose is peer. The frozen mask
    already expands potential same-station UTC collisions to whole connected groups.
    """
    if purpose not in PURPOSES:
        raise ValueError(f"Unknown protection purpose {purpose!r}")
    hold=envelope(LOCK,LOCK_SHA256)
    if ds not in hold["files"]:
        raise ValueError(f"Unknown canonical TRAIN population {ds!r}")
    entry=hold["files"][ds]["artifact"]
    source=Path(entry["path"])
    if digest(source)!=entry["sha256"]:
        raise ValueError(f"Protection row map SHA-256 mismatch for {ds}")
    rr=np.asarray(row_index)
    qi=np.asarray(ids)
    qg=np.asarray(groups)
    with np.load(source,allow_pickle=False) as bound:
        direct=bound["direct_outer"]
        exclude=bound["exclude"]
        N=len(direct)
        if rr.ndim!=1 or rr.dtype.kind not in "iu" or qi.shape!=rr.shape or qg.shape!=rr.shape:
            raise ValueError(f"Canonical {ds} TRAIN identity arrays differ for {purpose}")
        if (rr<0).any() or (rr>=N).any() or len(set(rr))!=len(rr):
            raise ValueError(f"Canonical {ds} TRAIN row indices are invalid or repeated for {purpose}")
        if not np.array_equal(bound["ids"][rr],qi) or not np.array_equal(bound["groups"][rr],qg):
            raise ValueError(f"Canonical {ds} TRAIN row IDs or groups mismatch for {purpose}")
        blocked=exclude[rr]
        if blocked.any():
            locked_direct=int(direct[rr].sum())
            raise PermissionError(f"{ds} TRAIN {purpose} refused {int(blocked.sum())} rows in "
                f"{len(set(qg[blocked]))} protected groups ({locked_direct} direct cold-outer and "
                f"{int(blocked.sum())-locked_direct} additional same-station embargo rows)")
    return {"dataset":ds,"purpose":purpose,"rows":len(rr),"groups":len(set(qg)),
            "protection_lock_sha256":LOCK_SHA256,"protection_artifact_sha256":entry["sha256"]}


def validate_split(split_file):
    """Replay the same production check for all fit, cut and score arrays in a split."""
    split_file=Path(split_file)
    lock=json.loads(split_file.read_text())
    if lock["role"].split(maxsplit=1)[0].casefold()!="train" or lock["manual_labels_opened"]:
        raise ValueError("Expected a blind TRAIN split")
    report={}
    for ds,d in lock["cohorts"].items():
        f=split_file.parent/d["input"]
        if digest(f)!=d["input_sha"]:
            raise ValueError(f"Split input SHA-256 mismatch for {ds}")
        with np.load(f,allow_pickle=False) as s:
            ids,groups,idx,role=(s[key] for key in ("ids","groups","row_index","role"))
        if not np.isin(role,[0,1,2]).all() or len(set(zip(groups,role)))!=len(set(groups)):
            raise ValueError(f"TRAIN split roles do not close connected groups for {ds}")
        out={}
        for j,tag in enumerate(PURPOSES[:3]):
            m=role==j
            try:
                out[tag]=assert_train_rows_allowed(ds,idx[m],ids[m],groups[m],tag)
            except PermissionError as exc:
                out[tag]={"denied":True,"reason":str(exc),"requested_rows":int(m.sum())}
        report[ds]=out
    return {"split_path":str(split_file),"split_sha256":digest(split_file),"datasets":report,
            "all_roles_allowed":not any(y.get("denied",False) for z in report.values() for y in z.values()),
            "manual_labels_opened":False,"protection_lock_sha256":LOCK_SHA256}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_file",type=Path)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    status=validate_split(args.split_file)
    text=json.dumps(status,indent=2,allow_nan=False)
    if args.receipt:
        with args.receipt.open("x") as f:
            f.write(text+"\n")
    print(text,flush=True)
    return 0 if status["all_roles_allowed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
