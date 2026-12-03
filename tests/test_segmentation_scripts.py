"""Unit tests guarding the segmentation inference, visualizers, requirements, and Gradio apps."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module_without_mmseg(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "rel_path",
    [
        "InternImage/inference/inference_all.py",
        "InternImage/inference/video_demo.py",
        "InternImage/visualization/base.py",
        "MM-Segmentation/inference/video_demo.py",
        "MM-Segmentation/inference/video_demo_all_Networks.py",
        "MM-Segmentation/inference/video_inference_parallel.py",
        "MM-Segmentation/visualization/local_visualizer.py",
        "Webinterface/app-InternImage.py",
        "Webinterface/app-mmsegmentation.py",
    ],
)
def test_segmentation_scripts_parse_and_avoid_tkinter(rel_path: str):
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "turtle" not in imported, f"{rel_path} imports turtle (breaks headless servers)"
    assert "tkinter" not in imported, f"{rel_path} imports tkinter (breaks headless servers)"


def test_internimage_checkpoint_mappings_are_not_swapped():
    inf_all = _load_module_without_mmseg("InternImage/inference/inference_all.py", "inf_all")
    by_tag = {tag: (cfg, ckpt) for tag, cfg, ckpt in inf_all.MODELS}
    assert "upernet_internimage_l" in by_tag["83_68"][0]
    assert "segformer_internimage_l" in by_tag["85_16"][0]
    assert set(inf_all.SCENARIOS) == {"Ueberland", "3Spurig", "NeueMitte", "Spielstrasse"}


def test_extract_filename_handles_posix_windows_and_bare_paths():
    source = (REPO_ROOT / "MM-Segmentation/inference/video_demo_all_Networks.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    fn_nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "extract_filename"
    ]
    assert len(fn_nodes) == 1
    ns: dict = {"Path": Path}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "<extract_filename>", "exec"), ns)
    extract_filename = ns["extract_filename"]

    assert extract_filename(r"..\..\input\MyVideo.mp4") == "MyVideo"
    assert extract_filename("inputs/City.mp4") == "City"
    assert extract_filename("3Spurig.avi") == "3Spurig"


def test_requirements_files_are_valid_pip_specs():
    req_main = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "\n--index-url " not in req_main, "Use --extra-index-url so PyPI packages still resolve"
    assert "--extra-index-url " in req_main

    for fn in ("requirements.txt", "requirements-MM.txt", "requirements-InternImage.txt"):
        for line in (REPO_ROOT / fn).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            assert not stripped.startswith("-r "), f"{fn}: broken nested requirement {stripped}"
            assert "=pypi_0" not in stripped, f"{fn}: raw conda export token in {stripped}"


def test_visualizers_color_rider_class_12():
    for rel_path in (
        "MM-Segmentation/visualization/local_visualizer.py",
        "InternImage/visualization/base.py",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "label == 11 or label == 12 or label == 18" in text
