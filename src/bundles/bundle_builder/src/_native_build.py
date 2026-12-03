"""Native build support shared by the XML and TOML backends."""

import os
import sys
import threading

from setuptools.command.build import build as _build
from setuptools.command.build_ext import build_ext as _build_ext


def _macro_options(defines, undefines):
    macros = []
    for definition in defines:
        name, separator, value = definition.partition("=")
        if "=" in value:
            raise TypeError("Too many arguments for macro definition: %s" % definition.split("="))
        macros.append((name, value if separator else None))
    macros.extend((name,) for name in undefines)
    return macros


class _NativeTarget:
    def _compiler_dirs(self):
        if any(not os.path.exists(req) for req in self.requires):
            raise ValueError("unused on this platform")
        root = os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))
        return [os.path.join(root, "include")], [os.path.join(root, "lib")]

    def _platform_options(self, inc_dirs, lib_dirs, *, cpp_flags, openmp_subdir):
        libraries = list(self.libraries)
        link_args = []
        if sys.platform == "darwin":
            link_args.extend("-F" + d for d in self.framework_dirs)
            for framework in self.frameworks:
                link_args.extend(["-framework", framework])
        elif sys.platform == "win32":
            libraries = self._windows_libraries()

        if self.uses_openmp:
            if sys.platform == "darwin":
                omp_inc, omp_lib = _find_openmp_mac()
                if omp_inc:
                    inc_dirs.append(omp_inc)
                    lib_dirs.append(os.path.join("src", "lib") if openmp_subdir else omp_lib)
                    cpp_flags.extend(["-Xpreprocessor", "-fopenmp"])
                    libraries.append("omp")
                    link_args.append("-Wl,-rpath,@loader_path" + openmp_subdir)
            elif sys.platform == "win32":
                cpp_flags.append("/openmp")
            else:
                cpp_flags.append("-fopenmp")
                link_args.append("-fopenmp")
        inc_dirs.extend(self.include_dirs)
        lib_dirs.extend(self.library_dirs)
        return inc_dirs, lib_dirs, list(self.macros), link_args + self.link_arguments, libraries, cpp_flags

    def _set_compiler_dirs(self, compiler, inc_dirs, lib_dirs):
        if inc_dirs:
            compiler.set_include_dirs(inc_dirs)
        if lib_dirs:
            compiler.set_library_dirs(lib_dirs)


def _copy_openmp_library(builder, copy):
    import stat
    import subprocess

    _, lib_dir = _find_openmp_mac()
    if not lib_dir:
        return
    destination = os.path.join("src", "lib", "libomp.dylib")
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    copy(os.path.join(lib_dir, "libomp.dylib"), destination)
    os.chmod(destination, os.stat(destination).st_mode | stat.S_IWUSR)
    # Record the bundled library's install name instead of its Homebrew path,
    # then re-sign ad-hoc since install_name_tool invalidates the signature on arm64.
    subprocess.run(["install_name_tool", "-id", "@rpath/libomp.dylib", destination], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", destination], check=True)
    files = builder.setup_arguments["package_data"].setdefault(builder.package, [])
    if "lib/libomp.dylib" not in files:
        files.append("lib/libomp.dylib")


def _extension_options(module, logger, dependencies, library_path):
    try:
        includes, lib_dirs, macros, link_args, libs, cpp_flags = module._compile_options(logger, dependencies)
    except ValueError:
        return None
    macros.extend([("MAJOR_VERSION", module.major), ("MINOR_VERSION", module.minor)])
    if sys.platform == "linux":
        link_args.append("-Wl,-rpath,$ORIGIN" + library_path)
    elif sys.platform == "darwin":
        link_args.append("-Wl,-rpath,@loader_path" + library_path)
    return dict(define_macros=macros, extra_compile_args=cpp_flags + module.compile_arguments,
                include_dirs=includes, library_dirs=lib_dirs, libraries=libs,
                extra_link_args=link_args, sources=module.source_files)


def _filename_compiler():
    import distutils.ccompiler
    import distutils.sysconfig

    compiler = distutils.ccompiler.new_compiler()
    distutils.sysconfig.customize_compiler(compiler)
    return compiler


class _NativeExecutable:
    universal2 = False

    def __init__(self, name, *args):
        super().__init__(name.removesuffix(".exe") if sys.platform == "win32" else name, *args)

    def path(self):
        return _filename_compiler().executable_filename(os.path.join(self.install_dir or "", self.name))

    def compile(self, logger, dependencies, debug=False):
        compiler, objs, args = self.compile_objects(logger, dependencies, False, debug)
        output, install_dir = self.install_locations()
        compiler.mkpath(output)
        if sys.platform == "darwin":
            import platform
            import sysconfig

            args.append("-Wl,-rpath,@loader_path")
            if self.universal2 and "universal2" in sysconfig.get_platform():
                version = tuple(map(int, platform.mac_ver()[0].split(".")[:2]))
                if version >= (10, 15):
                    args.extend(["-arch", "arm64", "-arch", "x86_64"])
        elif sys.platform != "win32":
            args.append("-Wl,-rpath,$ORIGIN" + install_dir)
        compiler.link_executable(objs, self.name, output_dir=output, extra_preargs=args,
                                 target_lang=self.target_lang, debug=debug)
        return compiler.executable_filename(self.name)


class _NativeLibrary:
    def compile(self, logger, dependencies, debug=False):
        compiler, objs, extra_link_args = self.compile_objects(
            logger, dependencies, self.static, debug
        )
        return self.link(compiler, objs, extra_link_args, debug)

    @property
    def link_name(self):
        return "lib" + self.name if sys.platform == "win32" else self.name

    def link(self, compiler, objs, extra_link_args, debug=False):
        output_dir, install_dir = self.install_locations()
        compiler.mkpath(output_dir)
        if self.static:
            return self._archive(compiler, objs, self.link_name, output_dir, debug)
        return self._link_shared(compiler, objs, extra_link_args, self.link_name,
                                 output_dir, install_dir, debug)

    def paths(self):
        compiler = _filename_compiler()
        name = os.path.join(self.install_dir or "", self.link_name)
        if self.static:
            return [compiler.library_filename(name, lib_type="static")]
        if sys.platform == "win32":
            return [compiler.shared_object_filename(name), compiler.library_filename(name, lib_type="static")]
        kind = "dylib" if sys.platform == "darwin" else "shared"
        return [compiler.library_filename(name, lib_type=kind)]

    def _archive(self, compiler, objs, name, output_dir, debug):
        from tempfile import TemporaryDirectory

        lib = compiler.library_filename(name, lib_type="static")
        # Archiving into an existing file would retain objects removed from the manifest.
        with TemporaryDirectory(dir=output_dir) as directory:
            compiler.create_static_lib(objs, name, output_dir=directory,
                                       target_lang=self.target_lang, debug=debug)
            os.replace(os.path.join(directory, lib), os.path.join(output_dir, lib))
        return lib

    def _link_shared(self, compiler, objs, args, name, output_dir, install_dir, debug):
        if sys.platform == "darwin":
            # A bundle's shared libraries must be dylibs, even when Python builds modules.
            for linker in (compiler.linker_so, compiler.linker_so_cxx):
                if "-bundle" in linker:
                    linker[linker.index("-bundle")] = "-dynamiclib"
            lib = compiler.library_filename(name, lib_type="dylib")
            args.extend(["-Wl,-rpath,@loader_path", "-Wl,-install_name,@rpath/%s" % lib])
        elif sys.platform == "win32":
            link_lib = compiler.library_filename(name, lib_type="static")
            args.append("/LIBPATH:%s" % link_lib)
            lib = compiler.shared_object_filename(name)
        else:
            lib = compiler.library_filename(name, lib_type="shared")
            args.append("-Wl,-rpath,$ORIGIN%s" % install_dir)
        compiler.link_shared_object(
            objs, lib, output_dir=output_dir, extra_preargs=args,
            target_lang=self.target_lang, debug=debug,
        )
        return lib


def prepare_native_build(builder, build_targets, debug=False):
    if sys.platform == "darwin" and any(target.uses_openmp for target in (*builder.c_modules, *builder.c_libraries)):
        builder._copy_openmp_lib()
    if not build_targets or not (builder.c_libraries or builder.c_executables):
        return None

    def build():
        _compile_libraries(builder.c_libraries, builder.logger, builder.dependencies, debug=debug)
        for executable in builder.c_executables:
            executable.compile(builder.logger, builder.dependencies, debug=debug)

    return _BackgroundBuild(build)


def _build_selected_extensions(builder, names, debug, package, build_ext, jobs):
    """Build selected extensions without consulting other bundles during installation."""
    from Cython.Build import cythonize

    modules = [cm for cm in builder.c_modules if cm.name in names]
    unknown = set(names) - {cm.name for cm in modules}
    if unknown:
        raise ValueError("no such extension: %s" % ", ".join(sorted(unknown)))
    builder._clear_distutils_cache()
    ext_mods = [cm.ext_mod(builder.logger, package, []) for cm in modules]
    saved = getattr(builder, "setup_arguments", None)
    builder.setup_arguments = {
        "name": builder.name,
        "ext_modules": cythonize([em for em in ext_mods if em is not None]),
        "cmdclass": {"build": _Build, "build_ext": build_ext},
    }
    if builder.version:
        builder.setup_arguments["version"] = builder.version
    setup_args = ["--no-user-cfg", "build_ext", f"-j{jobs}"]
    if debug:
        setup_args.append("--debug")
    try:
        dist, built = builder._run_setup(setup_args)
    finally:
        builder.setup_arguments = saved
    if not built:
        raise RuntimeError("Building extensions failed: %s" % ", ".join(names))


def _native_source(path):
    """A bundle-local .cpp.py script writes its generated C++ source to stdout."""
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryDirectory

    if not os.fspath(path).endswith(".cpp.py"):
        return path
    script = Path(path).resolve()
    relative = script.relative_to(Path.cwd())
    output = Path("build", "generated", relative.with_suffix(""))
    contents = subprocess.check_output([sys.executable, "-I", str(script)])
    if not output.exists() or output.read_bytes() != contents:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory, output.name)
            temporary.write_bytes(contents)
            temporary.replace(output)
    return str(output)


def _compile_objects(target, logger, dependencies, static, debug, compile_in_parallel):
    import sysconfig
    import distutils.ccompiler
    import distutils.sysconfig
    import distutils.log

    distutils.log.set_verbosity(1)
    try:
        (inc_dirs, lib_dirs, macros, extra_link_args, libraries, cpp_flags) = (
            target._compile_options(logger, dependencies)
        )
    except ValueError:
        print("Error when compiling %s" % target.name)
        return None
    compiler = distutils.ccompiler.new_compiler()
    distutils.sysconfig.customize_compiler(compiler)
    target._set_compiler_dirs(compiler, inc_dirs, lib_dirs)
    if libraries:
        compiler.set_libraries(libraries)
    compiler.add_include_dir(distutils.sysconfig.get_python_inc())
    if sys.platform == "win32":
        # Link library directory for Python on Windows
        compiler.add_library_dir(os.path.join(sys.exec_prefix, "libs"))
        py_libdir = sysconfig.get_config_var("LIBDIR")
        if py_libdir:
            compiler.add_library_dir(py_libdir)
    if not static:
        macros.append(("DYNAMIC_LIBRARY", 1))
    # We need to manually separate out C from C++ code here, since clang
    # crashes if -std=c++11 is given as a switch while compiling C code
    c_files = []
    cpp_files = []
    sources = [_native_source(path) for path in target.source_files]
    for f in sources:
        lang = compiler.detect_language(f)
        if lang == "c":
            c_files.append(f)
        elif lang == "c++":
            cpp_files.append(f)
        else:
            raise RuntimeError("Unsupported language for %s" % f)
    if cpp_files:
        target.target_lang = "c++"
    jobs = [(f, cpp_flags + target.compile_arguments) for f in cpp_files]
    jobs.extend((f, target.compile_arguments) for f in c_files)
    # Keep each library's and executable's object files apart, in case
    # they or the C modules share a source file
    object_dir = os.path.join("build", "temp", type(target).__name__, target.name)
    compile_in_parallel(
        compiler,
        jobs,
        output_dir=object_dir,
        macros=macros,
        debug=debug,
        extra_postargs=_debug_info_args(compiler, debug),
    )
    objs = compiler.object_filenames(sources, output_dir=object_dir)
    return compiler, objs, extra_link_args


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


def _compile_sources(compiler, jobs, max_workers, kw):
    """Compile each (source file, extra_preargs) in jobs with its own compiler
    and return the object files, in the order of jobs.

    distutils compiles the sources it is given one at a time, so give it one
    source per call, from a thread per CPU.  Largest files go first so a long
    one does not start last."""
    from concurrent.futures import ThreadPoolExecutor

    if not getattr(compiler, "initialized", True):
        # MSVCCompiler initializes itself on its first compile; don't let the
        # threads race to do it
        compiler.initialize()

    def size(i):
        try:
            return os.path.getsize(jobs[i][0])
        except OSError:
            return 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            i: pool.submit(compiler.compile, [jobs[i][0]], extra_preargs=jobs[i][1], **kw)
            for i in sorted(range(len(jobs)), key=size, reverse=True)
        }
        try:
            for future in futures.values():
                future.result()
        except BaseException:
            # Don't compile the rest of a library that has already failed
            pool.shutdown(cancel_futures=True)
            raise
    return [obj for i in range(len(jobs)) for obj in futures[i].result()]


class _NativeBuildExt(_build_ext):
    """build_ext that compiles each extension's sources in parallel, leaves
    out debug information unless --debug is given, compiles each extension
    into its own folder of object files, and waits for the bundle's C
    libraries before linking."""

    # The _BackgroundBuild of the bundle's C libraries and executables, if any
    background = None

    def build_extensions(self):
        compiler = self.compiler
        compile = compiler.compile

        def compile_sources(
            sources, *args, debug=False, extra_preargs=None, extra_postargs=None,
            **kw
        ):
            if len(sources) > 1 and not args:
                # build_ext -j builds extensions in parallel, but compiles the
                # sources of each one after another.  This calls back here for
                # each source.  (Each gets its own extra_preargs, which MSVC's
                # compile() appends to.)
                jobs = [
                    (source, None if extra_preargs is None else list(extra_preargs))
                    for source in sources
                ]
                return self._compile_in_parallel(
                    compiler, jobs, debug=debug, extra_postargs=extra_postargs, **kw
                )
            extra_postargs = list(extra_postargs or [])
            extra_postargs += _debug_info_args(compiler, debug)
            return compile(
                sources, *args, debug=debug, extra_preargs=extra_preargs,
                extra_postargs=extra_postargs, **kw
            )

        compiler.compile = compile_sources
        background = self.background
        if background is not None:
            link = compiler.link_shared_object

            def link_after_libraries(*args, **kw):
                background.wait()
                return link(*args, **kw)

            compiler.link_shared_object = link_after_libraries
        super().build_extensions()

    def build_extension(self, ext):
        # Extensions that list the same source file would otherwise write the
        # same object file, at the same time under build_ext -j.  build_temp
        # is an option of the command, which the build_ext -j threads share,
        # so change it on a copy.
        from copy import copy

        command = copy(self)
        command.build_temp = os.path.join(self.build_temp, ext.name)
        return super(_NativeBuildExt, command).build_extension(ext)

    def run(self):
        super().run()
        if self.background is not None:
            # build_py, which runs next, packages the libraries
            self.background.wait()


def _clear_distutils_cache():
    """Clear distutils/setuptools directory creation cache.

    Modern setuptools vendors its own distutils at setuptools._distutils,
    which uses a SkipRepeatAbsolutePaths class to cache created directories.
    Older versions used a _path_created dict. We try to clear both.
    """
    # Clear modern setuptools cache (SkipRepeatAbsolutePaths)
    # The cache is a set instance stored as a class attribute
    try:
        from setuptools._distutils import dir_util as st_dir_util

        cache_class = getattr(st_dir_util, "SkipRepeatAbsolutePaths", None)
        if cache_class is not None:
            instance = getattr(cache_class, "instance", None)
            if instance is not None:
                # Directly clear the set (SkipRepeatAbsolutePaths extends set)
                set.clear(instance)
    except Exception:
        pass
    # Clear legacy distutils cache (_path_created dict)
    try:
        import distutils.dir_util

        cache = getattr(distutils.dir_util, "_path_created", None)
        if cache is not None:
            cache.clear()
    except Exception:
        pass
