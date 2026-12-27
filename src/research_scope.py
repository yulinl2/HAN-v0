"""Current research scope for the retired April HAN proxy benchmark.

One entry gate for historical CLI runners and generators of the old scientific
headlines. It does not authorize a new experiment, validate the old causal
inference, or withdraw primary source observations. The actual accepted #31
correction and actor/channel audit are independently pinned below.
"""
from pathlib import Path
from hashlib import sha1,sha256
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
CORRECTION="2bc80609e3a5799c3b2684e561ebbbf1c7aab26e"
PINS={
    "docs/evidence/2026-12-25-actor-channel/audit.md":(
        "3c344f72ef8947e3ec3fd88630380ae2bbb61f03",
        "3efd774014807f10df835bc4580c712a401501ee7fd85ccb679dd911772d99f3"),
    "reports/BENCHMARK_REPORT.md":(
        "03dcc785435e9ef69b913f610e38ea29a354aafa",
        "799dbf7f5a6fac46e31fbca50b268782e9d7280e4423558c55f30d05d0aebd2f"),
}
FLAG="--historical-reproduction"
ARCHIVE_LABEL="Historical proxy: unmatched observation/supervision; test-selected scores; not causal hierarchy evidence"
_ACTIVE=None

def current_scope():
    for relative,(blob,digest) in PINS.items():
        try: raw=(ROOT/relative).read_bytes()
        except OSError as exc:raise ValueError("missing accepted correction source: "+relative) from exc
        actual=sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        if actual!=blob or sha256(raw).hexdigest()!=digest:
            raise ValueError("accepted correction source drift: "+relative)
    return dict(schema="han-v0-current-research-scope-v1",correction_pr=31,
        correction_commit=CORRECTION,active_dispatch=[],historical_reproduction_only=True,
        causal_architecture_claim="withdrawn_from_current_use",
        negative_control_impossibility_claim="withdrawn_from_current_use",
        exponential_data_efficiency_generalization="not_established",
        successor="Matched observed channels and supervision, train-only vocabulary, separate validation stopping, untouched paired heldout generator compositions and declared practical margins remain unexecuted.",
        source_pins={x:dict(git_blob=v[0],sha256=v[1]) for x,v in PINS.items()},
        execution_authorized=False)

def _outside_output(raw):
    p=Path(raw)
    if not p.is_absolute():raise ValueError("historical output directory must be absolute")
    p=p.resolve(strict=True)
    if not p.is_dir() or p.is_relative_to(ROOT) or ROOT.is_relative_to(p):
        raise ValueError("historical output directory must be outside the source checkout")
    # Avoid accidental writes through a pre-existing redirected subtree.
    seen=0
    for parent,dirs,files in os.walk(p,followlinks=False):
        for name in (*dirs,*files):
            seen+=1
            if seen>100_000:raise ValueError("historical output directory too broad")
            if (Path(parent)/name).is_symlink():raise ValueError("historical output directory contains a symlink")
    return p

def _check_output_overrides(args,p):
    for i,a in enumerate(args):
        for name in ("--output","--output-dir","--output-by-type"):
            if a==name:
                if i+1>=len(args):raise ValueError("missing historical output path")
                value=args[i+1]
            elif a.startswith(name+"="):value=a.split("=",1)[1]
            else:continue
            target=(p/value).resolve()
            if not target.is_relative_to(p):
                raise ValueError("historical output override escapes dedicated directory")

def require_historical_cli(*,change_directory=True):
    """Refuse a default research launch before model import, data or writes.

    This check requires explicit user-selected archival reproduction; it is not
    live scientific admission. The library training/metric primitives remain
    usable for bounded engineering tests, not dispatched research jobs.
    """
    global _ACTIVE
    try:
        current_scope()
        if _ACTIVE is not None:return _ACTIVE
        args=sys.argv[1:]
        if args.count(FLAG)!=1 or args.index(FLAG)+1>=len(args):
            raise ValueError("no reviewed active benchmark dispatch; explicit "+FLAG+" /absolute/output-directory required")
        i=args.index(FLAG);p=_outside_output(args[i+1]);remaining=args[:i]+args[i+2:]
        _check_output_overrides(remaining,p)
        sys.argv[1:]=remaining
        if change_directory:
            os.chdir(p)
            print(ARCHIVE_LABEL,file=sys.stderr)
        _ACTIVE=p
        return p
    except (OSError,ValueError) as exc:
        raise SystemExit("HAN-v0 current scope gate: "+str(exc)) from None

def main():
    if sys.argv[1:]==["--status"]:
        try:print(json.dumps(current_scope(),indent=2))
        except (OSError,ValueError) as exc:raise SystemExit("HAN-v0 current scope gate: "+str(exc)) from None
        return
    p=require_historical_cli(change_directory=False)
    if len(sys.argv)!=1:raise SystemExit("Unexpected arguments to historical shell gate")
    print(p)

if __name__=="__main__":main()
