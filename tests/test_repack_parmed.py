"""repack_parmed.py recompresses ParmEd's nonstandard CCD residue templates
with xz and changes ParmEd's loader to read them."""

from pathlib import Path
import base64
import gzip
import hashlib
import importlib.util
import json
import lzma
import os

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "prereqs/pips/repack_parmed.py"

TEMPLATES = {"ABC": {"atoms": ["C1", "C2"] * 50}, "XYZ": {"atoms": ["N1"]}}


@pytest.fixture(scope="module")
def repack_parmed():
    spec = importlib.util.spec_from_file_location("repack_parmed", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _loader_source(body):
    return (
        "import json\n"
        "from io import TextIOWrapper\n"
        "from pathlib import Path\n"
        "\n"
        "\n"
        "def get_nonstandard_ccd_residues():\n"
        + body +
        "        return json.load(ifh)\n"
    )


def _record_hash(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return digest.rstrip(b"=").decode()


def _parmed(repack_parmed, site_packages, body=None):
    """A ParmEd with the templates gzipped, as its wheel installs them"""
    modeller = site_packages / "parmed/modeller"
    (modeller / "data").mkdir(parents=True)
    loader = modeller / "standardtemplates.py"
    loader.write_text(_loader_source(body or repack_parmed.LOADER_GZIP))
    gz = modeller / "data/nonstandard_ccd_residue_templates.json.gz"
    with gzip.open(gz, "wt") as f:
        json.dump(TEMPLATES, f)
    dist_info = site_packages / "ParmEd-4.2.2.dist-info"
    dist_info.mkdir()
    (dist_info / "RECORD").write_text(
        "parmed/__init__.py,sha256=abc,10\n"
        "parmed/modeller/data/nonstandard_ccd_residue_templates.json.gz,"
        "sha256=old,%d\n"
        "parmed/modeller/standardtemplates.py,sha256=old,%d\n"
        "ParmEd-4.2.2.dist-info/RECORD,,\n"
        % (gz.stat().st_size, loader.stat().st_size))
    return modeller


def _load(modeller):
    """Run the loader the way ParmEd would"""
    namespace = {"__file__": str(modeller / "standardtemplates.py")}
    exec((modeller / "standardtemplates.py").read_text(), namespace)
    return namespace["get_nonstandard_ccd_residues"]()


def test_repack(repack_parmed, tmp_path):
    modeller = _parmed(repack_parmed, tmp_path)

    assert repack_parmed.repack(str(tmp_path))

    data = modeller / "data"
    assert not (data / "nonstandard_ccd_residue_templates.json.gz").exists()
    assert not (data / "nonstandard_ccd_residue_templates.json.xz.tmp").exists()
    xz = data / "nonstandard_ccd_residue_templates.json.xz"
    with lzma.open(xz, "rt") as f:
        assert json.load(f) == TEMPLATES
    assert _load(modeller) == TEMPLATES

    record = (tmp_path / "ParmEd-4.2.2.dist-info/RECORD").read_text().splitlines()
    loader = modeller / "standardtemplates.py"
    assert record == [
        "parmed/__init__.py,sha256=abc,10",
        "parmed/modeller/data/nonstandard_ccd_residue_templates.json.xz,"
        "sha256=%s,%d" % (_record_hash(xz.read_bytes()), xz.stat().st_size),
        "parmed/modeller/standardtemplates.py,sha256=%s,%d"
        % (_record_hash(loader.read_bytes()), loader.stat().st_size),
        "ParmEd-4.2.2.dist-info/RECORD,,",
    ]


def test_repack_twice(repack_parmed, tmp_path):
    modeller = _parmed(repack_parmed, tmp_path)
    assert repack_parmed.repack(str(tmp_path))
    xz = modeller / "data/nonstandard_ccd_residue_templates.json.xz"
    before = xz.read_bytes(), (modeller / "standardtemplates.py").read_text()

    assert repack_parmed.repack(str(tmp_path))

    assert (xz.read_bytes(), (modeller / "standardtemplates.py").read_text()) == before


@pytest.mark.parametrize("loader_already_patched", [False, True])
def test_repack_with_hardlinked_wheel_files(repack_parmed, tmp_path,
                                            loader_already_patched):
    site = tmp_path / "site"
    body = repack_parmed.LOADER_XZ if loader_already_patched else None
    modeller = _parmed(repack_parmed, site, body)
    loader = modeller / "standardtemplates.py"
    record = site / "ParmEd-4.2.2.dist-info/RECORD"
    linked_files = []
    for path in (loader, record):
        cached = tmp_path / path.name
        os.link(path, cached)
        linked_files.append((cached, path.read_bytes()))

    assert repack_parmed.repack(str(site))

    assert _load(modeller) == TEMPLATES
    assert ".json.xz,sha256=" in record.read_text()
    for cached, contents in linked_files:
        assert cached.read_bytes() == contents


def test_finishes_interrupted_repack(repack_parmed, tmp_path):
    """The loader was changed but the gzipped file was not removed yet"""
    modeller = _parmed(repack_parmed, tmp_path)
    data = modeller / "data"
    gz = data / "nonstandard_ccd_residue_templates.json.gz"
    repack_parmed.recompress(str(gz), str(data / "nonstandard_ccd_residue_templates.json.xz"))
    loader = modeller / "standardtemplates.py"
    loader.write_text(_loader_source(repack_parmed.LOADER_XZ))

    assert repack_parmed.repack(str(tmp_path))

    assert not gz.exists()
    assert _load(modeller) == TEMPLATES
    assert ".json.xz,sha256=" in (
        tmp_path / "ParmEd-4.2.2.dist-info/RECORD").read_text()


def test_changed_loader_is_left_alone(repack_parmed, tmp_path, capsys):
    body = ('    import gzip\n'
            '    path = Path(__file__).parent / "data" / "templates.json.gz"\n'
            '    with TextIOWrapper(gzip.open(path, "rb")) as ifh:\n')
    modeller = _parmed(repack_parmed, tmp_path, body)
    loader = modeller / "standardtemplates.py"
    before = loader.read_text()

    assert not repack_parmed.repack(str(tmp_path))

    assert "update LOADER_GZIP" in capsys.readouterr().err
    assert loader.read_text() == before
    assert (modeller / "data/nonstandard_ccd_residue_templates.json.gz").exists()
    assert not (modeller / "data/nonstandard_ccd_residue_templates.json.xz").exists()


def test_recompress_checks_contents(repack_parmed, tmp_path, monkeypatch):
    gz = tmp_path / "t.json.gz"
    with gzip.open(gz, "wb") as f:
        f.write(b"[1, 2, 3]")
    real_open = lzma.open
    reader = None

    def corrupting_open(path, mode="rb", **kw):
        nonlocal reader
        f = real_open(path, mode, **kw)
        if "w" in mode:
            write = f.write
            f.write = lambda data: write(data.replace(b"2", b"9"))
        else:
            reader = f
        return f

    real_remove = repack_parmed.os.remove

    def remove_closed_file(path):
        assert reader.closed
        real_remove(path)

    monkeypatch.setattr(repack_parmed.os, "remove", remove_closed_file)
    monkeypatch.setattr(repack_parmed.lzma, "open", corrupting_open)

    with pytest.raises(RuntimeError):
        repack_parmed.recompress(str(gz), str(tmp_path / "t.json.xz"))
    assert not (tmp_path / "t.json.xz").exists()
    assert not (tmp_path / "t.json.xz.tmp").exists()


def test_no_parmed(repack_parmed, tmp_path):
    assert repack_parmed.repack(str(tmp_path))
