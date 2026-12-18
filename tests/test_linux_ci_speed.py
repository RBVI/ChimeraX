"""Linux cache isolation and build parallelism, without building ChimeraX."""

import importlib.util
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow(name):
    return (ROOT / ".github/workflows" / name).read_text()


@pytest.fixture
def python_cache(tmp_path):
    for name in ("mk/config.make", "prereqs/Python/Makefile",
                 "prereqs/Python/Python.patch", "utils/ci/python_cache_key.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    module = load_module("utils/ci/python_cache_key.py")
    arguments = dict(root=tmp_path, packages="openssl=1\nglibc=2\n",
                     os_release="rocky9", machine="x86_64", compiler="gcc 11",
                     environment={"DEBUG": "", "CFLAGS": ""})
    return module.cache_key, arguments


def test_python_cache_independent_of_package_listing_order(python_cache):
    key, args = python_cache
    assert key(**args) == key(**dict(args, packages="glibc=2\nopenssl=1\n"))


@pytest.mark.parametrize("field,value", [
    ("packages", "openssl=2\nglibc=2\n"), ("os_release", "ubuntu24"),
    ("machine", "aarch64"), ("compiler", "gcc 14"),
    ("environment", {"DEBUG": "1", "CFLAGS": ""}),
])
def test_python_cache_invalidated_by_environment(python_cache, field, value):
    key, args = python_cache
    assert key(**args) != key(**dict(args, **{field: value}))


@pytest.mark.parametrize("name", ["mk/config.make", "prereqs/Python/Makefile",
                                  "prereqs/Python/Python.patch"])
def test_python_cache_invalidated_by_build_recipe(python_cache, name):
    key, args = python_cache
    before = key(**args)
    (args["root"] / name).write_text("changed")
    assert key(**args) != before


def workflow_jobs(name):
    return dict(re.findall(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:|\Z)",
                           workflow(name), re.MULTILINE | re.DOTALL))


def test_flatpak_never_restores_host_python():
    for name, job in (
        ("flatpak_build.yml", "flatpak-build"),
        ("flatpak_arm_build.yml", "flatpak-build"),
        ("check-for-changes.yml", "build-and-test-arm-linux"),
    ):
        flatpak = workflow_jobs(name)[job]
        cache = flatpak.split("uses: ./utils/ci/consolidated_cache", 1)[1].split("      - ", 1)[0]
        assert "cache_native_python: 'false'" in cache


def test_linux_builds_use_official_docker_containers():
    expected = (
        ("ubuntu_build.yml", "build-ubuntu", "image: ${{ matrix.image }}"),
        ("docker_build.yml", "build-docker", "image: ubuntu:24.04"),
        ("docker_arm_build.yml", "build-docker-arm", "image: ubuntu:24.04"),
        ("package-size.yml", "measure-ubuntu", "image: ubuntu:24.04"),
        ("rocky9_build.yml", "build-rocky9-docker", "image: rockylinux:9"),
        ("rocky10_build.yml", "build-rocky10-docker", "image: docker.io/rockylinux/rockylinux:10"),
        ("linux_bundles_build.yml", "build-linux-bundles", "image: rockylinux:9"),
        ("flatpak_build.yml", "flatpak-build", "image: rockylinux:9"),
        ("flatpak_arm_build.yml", "flatpak-build", "image: rockylinux:9"),
        ("check-for-changes.yml", "build-and-test-rocky9-docker", "image: rockylinux:9"),
        ("check-for-changes.yml", "build-and-test-arm-linux", "image: rockylinux:9"),
    )
    for name, job, image in expected:
        body = workflow_jobs(name)[job]
        assert image in body, f"{name}:{job} missing {image}"


def test_ubuntu_installs_jq_before_jobid_action():
    body = workflow_jobs("ubuntu_build.yml")["build-ubuntu"]
    before_jobid = body.split("uses: Tiryoh/gha-jobid-action@", 1)[0]
    assert re.search(r"\bapt-get install\b[^\n]*\bjq\b", before_jobid)


def test_flatpak_builds_install_modern_flatpak_builder():
    installer = (ROOT / "utils/ci/install_flatpak_builder.sh").read_text()
    assert "appstream-compose" in installer
    assert "--prefix=/usr" in installer
    for name, job in (
        ("flatpak_build.yml", "flatpak-build"),
        ("flatpak_arm_build.yml", "flatpak-build"),
        ("check-for-changes.yml", "build-and-test-arm-linux"),
    ):
        body = workflow_jobs(name)[job]
        before_builder = body.split("uses: flatpak/flatpak-github-actions/flatpak-builder@", 1)[0]
        assert "utils/ci/install_flatpak_builder.sh" in before_builder, (
            f"{name}:{job} does not install modern flatpak-builder before building"
        )


@pytest.mark.parametrize("name, setup_jobs", [
    pytest.param("nightly.yml", ["select-builds"], id="nightly.yml"),
    pytest.param("release.yml", ["release-source"], id="release.yml"),
])
def test_linux_consumers_wait_only_for_shared_build(name, setup_jobs):
    jobs = workflow_jobs(name)
    producer = jobs["build-linux-bundles"]
    assert "uses: ./.github/workflows/linux_bundles_build.yml" in producer
    expected = [f"    needs: [{', '.join(setup_jobs)}]"] if setup_jobs else []
    assert re.findall(r"^    needs:.*$", producer, re.MULTILINE) == expected
    consumer_needs = f"    needs: [{', '.join([*setup_jobs, 'build-linux-bundles'])}]"
    for job in ("build-rocky9-docker", "build-rocky10-docker", "build-ubuntu",
                "build-docker", "build-flatpak"):
        assert re.findall(r"^    needs:.*$", jobs[job], re.MULTILINE) == [consumer_needs]


def test_shared_build_handoff_is_run_scoped_and_retry_stable():
    names = ("linux_bundles_build.yml", "rocky9_build.yml", "rocky10_build.yml",
             "ubuntu_build.yml", "docker_build.yml", "flatpak_build.yml")
    keys = []
    for name in names:
        source = workflow(name)
        keys.append(re.search(r"key: (linux-bundles-x64-.*)", source).group(1))
        if name != names[0]:
            assert "fail-on-cache-miss: true" in source
    assert len(set(keys)) == 1
    for field in ("github.run_id", "inputs.branch", "inputs.release_type"):
        assert field in keys[0]
    assert "github.run_attempt" not in keys[0]
    assert "github.sha" not in keys[0]


def test_packaging_and_docs_are_not_on_shared_build_path():
    source = workflow("linux_bundles_build.yml")
    assert "make -j$(nproc) src.install" in source
    assert "post-src-install" not in source
    assert "pytest" not in source
    assert "-package" not in source
    rocky = workflow("rocky9_build.yml")
    for required in ("post-src-install", "make pytest-app", "daily", "-package",
                     "upload_docs.py", "upload_build.py"):
        assert required in rocky


def test_packaging_retains_high_compression():
    assert "'-Zxz', '-z9'" in (ROOT / "mkubuntu.py").read_text()
    assert "%define _binary_payload w9T.xzdio" in (ROOT / "mkcentos.py").read_text()


def test_ubuntu_packaging_avoids_fakeroot_and_caps_container_nofile():
    mkubuntu = (ROOT / "mkubuntu.py").read_text()
    assert "'--root-owner-group'" in mkubuntu
    assert "fakeroot" not in mkubuntu
    for name, job in (
        ("ubuntu_build.yml", "build-ubuntu"),
        ("package-size.yml", "measure-ubuntu"),
    ):
        body = workflow_jobs(name)[job]
        assert "--ulimit nofile=" in body, f"{name}:{job} missing --ulimit nofile="


def test_flatpak_prerequisites_use_parallel_make():
    manifest = (ROOT / "github-flatpak.yaml").read_text()
    commands = [line for line in manifest.splitlines() if "make" in line and "-C prereqs" in line]
    assert len(commands) == 2
    assert all('make -j$(nproc)' in line for line in commands)


@pytest.mark.parametrize("name,arch", [
    ("flatpak_build.yml", "x86_64"),
    ("flatpak_arm_build.yml", "aarch64"),
    ("check-for-changes.yml", "aarch64"),
])
def test_flatpak_cache_can_restore_and_advance(name, arch):
    source = workflow(name)
    key = re.search(r"cache-key: (flatpak-builder-.*)", source).group(1)
    # The upstream action appends the arch and restores by this prefix. An
    # immutable key prevents it from ever saving new compiler cache entries.
    assert key.startswith(f"flatpak-builder-{arch}-")
    assert "github.run_id" in key
    assert "github.run_attempt" in key


def test_flatpak_build_type_updates_the_manifest_that_is_built():
    source = workflow("flatpak_build.yml")
    edit = source.split("Insert the build type into the Flatpak YAML file", 1)[1]
    edit = edit.split("      - name:", 1)[0]
    assert "github-flatpak.yaml" in edit
    assert "arm-flatpak.yml" not in edit
