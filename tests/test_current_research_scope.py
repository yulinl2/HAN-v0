"""Current scope gates: exercise actual default launchers without any training."""
import os
from pathlib import Path
import subprocess
import sys
import json
import shutil

import pytest
from src import research_scope

ROOT=Path(__file__).resolve().parents[1]
PYTHON_LAUNCHERS=(
    "diagnostic.py","scripts/run_experiments.py","scripts/run_full_benchmark.py",
    "scripts/run_rf_experiment.py","scripts/run_two_stage_experiment.py","scripts/generate_analysis.py")
SHELL_LAUNCHERS=(
    "scripts/run_all.sh","scripts/run_tree_parity.sh","scripts/run_segmented_addition.sh",
    "scripts/run_tree_formula.sh","scripts/run_sparse_certificate.sh","scripts/run_crossblock_match.sh",
    "scripts/run_global_hash.sh")
MODULE_LAUNCHERS=("src.training.train","src.training.evaluate",
    "src.plots.plot_budget_frontier","src.plots.plot_length","src.plots.plot_noise",
    "src.plots.plot_depth","src.plots.plot_sample_efficiency")

def _run(command,cwd):
    env={**os.environ,"PYTHONPATH":str(ROOT),"PYTHONDONTWRITEBYTECODE":"1"}
    return subprocess.run(command,cwd=cwd,env=env,capture_output=True,text=True,timeout=15)

def test_scope_status_and_archival_directory_only(tmp_path):
    p=_run([sys.executable,"-B",str(ROOT/"src/research_scope.py"),"--status"],tmp_path)
    assert p.returncode==0,p.stderr
    status=json.loads(p.stdout)
    assert status["correction_pr"]==31 and status["active_dispatch"]==[] and not status["execution_authorized"]
    assert status["historical_reproduction_only"]
    path=_run([sys.executable,"-B",str(ROOT/"src/research_scope.py"),
               "--historical-reproduction",str(tmp_path)],tmp_path)
    assert path.returncode==0 and Path(path.stdout.strip())==tmp_path.resolve()
    assert list(tmp_path.iterdir())==[]
    denied=_run([sys.executable,"-B",str(ROOT/"src/research_scope.py"),
                 "--historical-reproduction",str(ROOT)],tmp_path)
    assert denied.returncode!=0 and "outside the source checkout" in denied.stderr
    # Reject an otherwise explicit runner before heavy imports if output points back into repository.
    escaped=_run([sys.executable,"-B",str(ROOT/"scripts/run_experiments.py"),
        "--historical-reproduction",str(tmp_path),"--output",str(ROOT/"reports/results/latest.json")],tmp_path)
    assert escaped.returncode!=0 and "output override escapes" in escaped.stderr
    assert list(tmp_path.iterdir())==[]

@pytest.mark.parametrize("entry",PYTHON_LAUNCHERS)
def test_python_default_refused_before_side_effect(entry,tmp_path):
    p=_run([sys.executable,"-B",str(ROOT/entry)],tmp_path)
    assert p.returncode!=0 and "current scope gate: no reviewed active benchmark dispatch" in p.stderr,(entry,p.stderr)
    assert list(tmp_path.iterdir())==[]

@pytest.mark.parametrize("entry",SHELL_LAUNCHERS)
def test_shell_default_refused_before_data_generation(entry,tmp_path):
    p=_run(["bash",str(ROOT/entry)],tmp_path)
    assert p.returncode!=0 and "current scope gate: no reviewed active benchmark dispatch" in p.stderr,(entry,p.stderr)
    assert list(tmp_path.iterdir())==[]

@pytest.mark.parametrize("entry",MODULE_LAUNCHERS)
def test_module_default_refused_before_training_import(entry,tmp_path):
    p=_run([sys.executable,"-B","-m",entry],tmp_path)
    assert p.returncode!=0 and "current scope gate: no reviewed active benchmark dispatch" in p.stderr,(entry,p.stderr)
    assert list(tmp_path.iterdir())==[]

def test_correction_drift_fails_closed(monkeypatch,tmp_path):
    for rel in research_scope.PINS:
        p=tmp_path/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,p)
    monkeypatch.setattr(research_scope,"ROOT",tmp_path)
    assert research_scope.current_scope()["active_dispatch"]==[]
    path=tmp_path/"docs/evidence/2026-12-25-actor-channel/audit.md"
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="correction source drift"):
        research_scope.current_scope()

def test_scope_labels_generated_scientific_headline():
    script=(ROOT/"scripts/generate_analysis.py").read_text()
    assert "Historical score contrast — not causal hierarchy evidence" in script
    assert "Hierarchical Separation Signal" not in script
    assert "Legacy p-values/CIs condition on test-selected" in script
    rf=(ROOT/"scripts/run_rf_experiment.py").read_text()
    assert "KEY FINDING: Decomposition provides exponential" not in rf
    assert "does not identify exponential data efficiency" in rf


def test_current_reading_path_does_not_promote_archived_interpretation():
    readme=(ROOT/"README.md").read_text()
    for unsupported in ("Our results match established complexity theory",
                        "DT(12 bits) needs 50k", "Linear model, any features",
                        "They need 50k", "degenerates to a flat transformer",
                        "Classical ML baselines reveal the fundamental structure"):
        assert unsupported.lower() not in readme.lower()
    for distinction in ("representational complexity, not a training-sample lower bound",
                        "neither identifies a necessary training-set size",
                        "suitable nonlinear features can represent XOR",
                        "no empirical proof of necessary sample size"):
        assert distinction in readme
    for path in ("docs/two_stage_training_thesis.md",
                 "docs/parity_learning_complexity.md",
                 "docs/meta_han_demo_story.md",
                 "docs/model_internals_deep_dive.md"):
        prologue=(ROOT/path).read_text().splitlines()[:5]
        notice=" ".join(prologue)
        assert "Archived interpretation after accepted #31" in notice
        assert "source-pinned actor/channel audit" in notice
        assert "current interpretation" in notice
