"""Setuptools operations shared by the XML and TOML bundle builders."""

import os
import subprocess
import sys
import traceback

import setuptools
from setuptools.build_meta import suppress_known_deprecation

from ._entry_points import cached_entry_points

# Hide compiler and linker console windows during setuptools builds on Windows.
try:
    from subprocess import STARTUPINFO
except ImportError:
    MySTARTUPINFO = None
else:
    import _winapi

    class MySTARTUPINFO(STARTUPINFO):
        _original = STARTUPINFO

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.dwFlags |= _winapi.STARTF_USESHOWWINDOW


def package_arguments(entries):
    directories, packages = {}, []
    for name, folder in entries:
        directories[name] = folder
        packages.append(name)
        packages.extend(name + "." + child for child in setuptools.find_packages(folder))
    return directories, packages


def run_setup(builder, cmd, background, build_ext_class, *, report_errors=False, **options):
    cwd, argv = os.getcwd(), sys.argv
    try:
        if MySTARTUPINFO:
            subprocess.STARTUPINFO = MySTARTUPINFO
        os.chdir(builder.path)
        kw = dict(builder.setup_arguments, **options)
        kw["package_dir"], kw["packages"] = builder._make_package_arguments()
        sys.argv = ["setup.py"] + cmd
        if background is not None:
            build_ext = type("build_ext", (build_ext_class,), {"background": background})
            kw["cmdclass"] = dict(kw["cmdclass"], build_ext=build_ext)
            background.start()
        with suppress_known_deprecation(), cached_entry_points():
            dist = setuptools.setup(**kw)
        if background is not None:
            background.wait()
        return dist, True
    except SystemExit:
        if report_errors:
            traceback.print_exc()
        return None, False
    except Exception:
        if not report_errors:
            raise
        traceback.print_exc()
        return None, False
    finally:
        if background is not None:
            background.join()
        sys.argv = argv
        os.chdir(cwd)
        if MySTARTUPINFO:
            subprocess.STARTUPINFO = MySTARTUPINFO._original


def build_archive(builder, args, background=None):
    """Publish only the archive produced by this setuptools command."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    destination = Path(builder.path).resolve() / "dist"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as stage:
        dist, built = builder._run_setup([*args, "--dist-dir", stage], background)
        archives = [path for path in Path(stage).iterdir() if path.is_file()]
        if not built or len(archives) != 1:
            raise RuntimeError(f"Failed to build distribution for {builder.name} with {args}")
        path = destination / archives[0].name
        os.replace(archives[0], path)
    return dist, str(path)


def install_wheel(builder, session, path, user, no_deps):
    from chimerax.core import toolshed
    from chimerax.core.commands import FileNameArg, run

    cmd = "toolshed install " + FileNameArg.unparse(path)
    for name, value in (("user", user), ("noDeps", no_deps)):
        if value is not None:
            cmd += " %s %s" % (name, "true" if value else "false")
    bundle = toolshed.get_toolshed().find_bundle(builder.name, session.logger)
    if bundle is not None and bundle.version == builder.version:
        cmd += " reinstall true"
    run(session, cmd)
