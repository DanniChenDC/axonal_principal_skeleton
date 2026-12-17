"""Environment configuration checks for the PC-Skeletor Open3D backend."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PCSKT_STACK = {
    "numpy==1.26.4",
    "open3d==0.19.0",
    "pc-skeletor==1.0.0",
    "robust-laplacian==1.0.0",
    "mistree==1.2.0",
}


def test_pc_skeletor_open3d_stack_is_pinned_consistently() -> None:
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    environment = (REPO_ROOT / "environment.yml").read_text(encoding="utf-8")

    for pin in sorted(PCSKT_STACK):
        assert pin in requirements
        assert pin in pyproject

    assert "python=3.10.20" in environment
    assert "-r requirements.txt" in environment
    assert "open3d" in requirements
