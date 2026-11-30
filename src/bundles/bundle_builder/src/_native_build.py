"""Native library build support shared by the XML and TOML backends."""

import os
import threading

from setuptools.command.build import build as _build


def _compile_libraries(libraries, logger, dependencies, debug=False):
    """Compile and link a bundle's C libraries

    Compiling needs only headers, so all of the libraries' sources compile at
    once; linking can need the libraries before it, so that is done after,
    in order."""
    from concurrent.futures import ThreadPoolExecutor

    if len(libraries) < 2:
        for lib in libraries:
            lib.compile(logger, dependencies, debug=debug)
        return

    def compile_objects(lib):
        return lib.compile_objects(logger, dependencies, lib.static, debug)

    with ThreadPoolExecutor(max_workers=len(libraries)) as pool:
        compiled = list(pool.map(compile_objects, libraries))
    for lib, (compiler, objs, extra_link_args) in zip(libraries, compiled):
        lib.link(compiler, objs, extra_link_args, debug)


def _debug_info_args(compiler, debug):
    """Return the compile arguments that leave out debug information unless
    debug is true.

    Python's compile flags, which every compile starts with, include -g, which
    makes compiling slower.  On macOS its output stays in the object files and
    never reaches the wheel."""
    if not debug and compiler.compiler_type in ("unix", "cygwin", "mingw32"):
        return ["-g0"]
    return []


class _BackgroundBuild:
    """Build a bundle's C libraries and executables in a thread while setup()
    compiles its C modules, which only need the libraries when they link."""

    def __init__(self, work):
        self._work = work
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self._work()
        except BaseException as e:
            self._error = e

    def start(self):
        self._thread.start()

    def join(self):
        if self._thread.ident is not None:
            self._thread.join()

    def wait(self):
        """Wait for the build to finish and raise any error it had."""
        self._thread.join()
        if self._error is not None:
            raise RuntimeError(
                "building the bundle's C libraries failed"
            ) from self._error


class _Build(_build):
    """build that runs build_ext first.

    build_ext waits for the bundle's C libraries (see _BackgroundBuild), which
    build_py, which build would otherwise run first, packages."""

    sub_commands = sorted(
        _build.sub_commands, key=lambda command: command[0] != "build_ext"
    )


def _find_openmp_mac():
    """Return (include_dir, lib_dir) for libomp on macOS, or (None, None) if not found."""
    candidates = [
        "/opt/homebrew/opt/libomp",  # Apple Silicon
        "/usr/local/opt/libomp",  # Intel
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "lib", "libomp.dylib")):
            return (os.path.join(path, "include"), os.path.join(path, "lib"))
    return (None, None)
