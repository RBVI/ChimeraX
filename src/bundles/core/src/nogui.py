# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2016 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  For details see:
# https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html
# This notice must be embedded in or attached to all copies,
# including partial copies, of the software or any revisions
# or derivations thereof.
# === UCSF ChimeraX Copyright ===

"""
nogui: Text UI
==============

Text-based user interface.  API-compatible with :py:module:`ui` package.
"""
from .tasks import Task
from .logger import PlainTextLog
import re


_color_output = None

_log_level = {
    PlainTextLog.LEVEL_INFO: 'info',
    PlainTextLog.LEVEL_WARNING: 'warning',
    PlainTextLog.LEVEL_ERROR: 'error',
    PlainTextLog.LEVEL_BUG: 'bug',
}

_colors = {
    "info": "",
    "warning": "",
    "error": "",
    "bug": "",
    "status": "",
    "normal": "",
    "background": "",
    "prompt": "",
    "endprompt": "",
}

# based on https://stackoverflow.com/questions/14693701/how-can-i-remove-the-ansi-escape-sequences-from-a-string-in-python
# 7-bit C1 ANSI sequences
ANSI_ESCAPE = re.compile(r'''
    \x1B  # ESC
    (?:   # 7-bit C1 Fe (except CSI)
        [@-Z\\-_]
    |     # or [ for CSI, followed by a control sequence
        \[
        [0-?]*  # Parameter bytes
        [ -/]*  # Intermediate bytes
        [@-~]   # Final byte
    )
''', re.VERBOSE)
CONTROL = re.compile(r'''
    [\x01-\x08\x0B-\x1F]  # control characters except HT and LF
''', re.VERBOSE)


def escape(text):
    """Remove ANSI sequences and non-printable characters"""
    text = ANSI_ESCAPE.sub('', text)
    text = CONTROL.sub('', text)
    return text


class NoGuiLog(PlainTextLog):

    def log(self, level, msg):
        level_name = _log_level[level]
        import sys
        encoding = sys.stdout.encoding.lower()
        if encoding != 'utf-8' and isinstance(msg, str):
            msg = msg.encode(encoding, 'replace').decode(encoding)
        msg = escape(msg)

        if _color_output:
            print("%s%s%s" % (
                _colors[level_name], msg, _colors["normal"]), end='', flush=True)
        else:
            print("%s:\n%s" % (level_name.upper(), msg), end='', flush=True)
        return True

    def status(self, msg, color, secondary):
        if secondary:
            return False
        if msg:
            msg = escape(msg)
            if _color_output:
                print("%s%s%s" % (_colors["status"], msg, _colors["normal"]), flush=True)
            else:
                print("STATUS:\n%s" % msg, flush=True)
        return True


_TERMINFO_PAD = re.compile(rb'\$<\d+(?:\.\d+)?[/*]?>')


def _terminfo_str(seq):
    if not seq:
        return ""
    return _TERMINFO_PAD.sub(b"", seq).decode("ascii", "ignore")


def _init_terminfo_colors():
    """Fetch color escape sequences from terminfo for the current $TERM.

    Returns the reset sequence on success, or None if the terminal does not
    support color or terminfo/curses is unavailable.
    """
    try:
        import curses
        import sys

        try:
            fd = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):
            fd = 1
        curses.setupterm(fd=fd)
        if curses.tigetnum("colors") <= 0:
            return None

        setaf = curses.tigetstr("setaf")
        setab = curses.tigetstr("setab")
        if setaf:
            # ANSI color indices (curses.COLOR_* match ECMA-48)
            fg_cap = setaf
            fg_map = {
                "green": curses.COLOR_GREEN,
                "yellow": curses.COLOR_YELLOW,
                "red": curses.COLOR_RED,
                "magenta": curses.COLOR_MAGENTA,
                "white": curses.COLOR_WHITE,
                "blue": curses.COLOR_BLUE,
            }
        else:
            setf = curses.tigetstr("setf")
            if not setf:
                return None
            # Legacy terminfo setf uses BGR order (0=black, 1=blue, 2=green,
            # 3=cyan, 4=red, 5=magenta, 6=yellow, 7=white)
            fg_cap = setf
            fg_map = {
                "green": 2,
                "yellow": 6,
                "red": 4,
                "magenta": 5,
                "white": 7,
                "blue": 1,
            }

        def fg(name):
            return _terminfo_str(curses.tparm(fg_cap, fg_map[name]))

        if setab:
            bg_black = _terminfo_str(curses.tparm(setab, curses.COLOR_BLACK))
        else:
            setb = curses.tigetstr("setb")
            bg_black = _terminfo_str(curses.tparm(setb, 0)) if setb else ""

        bold = _terminfo_str(curses.tigetstr("bold"))
        reset_seq = _terminfo_str(curses.tigetstr("sgr0"))

        _colors["info"] = fg("green")
        _colors["warning"] = fg("yellow")
        _colors["error"] = fg("red")
        _colors["bug"] = fg("red") + bold
        _colors["status"] = fg("magenta")
        _colors["normal"] = reset_seq or fg("white")
        _colors["background"] = bg_black
        _colors["prompt"] = fg("blue") + bold
        _colors["endprompt"] = _colors["normal"]
        return reset_seq
    except Exception:
        return None


def _enable_windows_ansi():
    """Enable ANSI/VT100 escape sequence processing on Windows 10+ consoles."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL

        STD_OUTPUT_HANDLE = wintypes.DWORD(-11)
        STD_ERROR_HANDLE = wintypes.DWORD(-12)
        INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        for handle_id in (STD_OUTPUT_HANDLE, STD_ERROR_HANDLE):
            handle = kernel32.GetStdHandle(handle_id)
            if not handle or handle == INVALID_HANDLE_VALUE:
                continue
            mode = wintypes.DWORD()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING)
    except Exception:
        pass


def _init_windows_colors():
    """Enable Windows 10+ VT console processing and populate VT color sequences."""
    _enable_windows_ansi()
    _colors["info"] = "\x1b[32m"           # green
    _colors["warning"] = "\x1b[33m"        # yellow
    _colors["error"] = "\x1b[31m"          # red
    _colors["bug"] = "\x1b[31m\x1b[1m"     # bright red
    _colors["status"] = "\x1b[35m"         # magenta
    _colors["normal"] = "\x1b[0m"          # reset
    _colors["background"] = "\x1b[40m"     # black background
    _colors["prompt"] = "\x1b[34m\x1b[1m"  # bright blue
    _colors["endprompt"] = "\x1b[0m"
    return "\x1b[0m"


class UI:

    _instance = None

    def __new__(cls, session):
        if cls._instance is None:
            cls._instance = super(UI, cls).__new__(cls)
            c = cls._instance
            c.is_gui = False
            c.has_graphics = False
            import weakref
            c._session = weakref.ref(session)
            c._queue = None
        return cls._instance

    @classmethod
    def instance(cls):
        return cls._instance

    def initialize_color_output(self, color_output):
        global _color_output
        _color_output = color_output
        import sys
        if _color_output or (_color_output is None and sys.stdout.isatty()):
            if sys.platform == "win32":
                reset_seq = _init_windows_colors()
            else:
                reset_seq = _init_terminfo_colors()
            if reset_seq is None:
                _color_output = False
                return
            _color_output = True
            if reset_seq:
                import atexit

                def reset():
                    try:
                        if sys.stdout and not sys.stdout.closed:
                            sys.stdout.write(reset_seq)
                            sys.stdout.flush()
                    except (OSError, ValueError):
                        pass

                atexit.register(reset)

    def initialize_offscreen_rendering(self):
        session = self._session()
        from chimerax import graphics
        try:
            c = graphics.OffScreenRenderingContext()
        except Exception as e:
            # EGL library was not found, or no device could render
            if not session.silent:
                session.logger.info('Offscreen rendering is not available.')
                session.logger.info(str(e))
            self.has_graphics = False
            return
        session.main_view.initialize_rendering(c)
        self.has_graphics = True

        # Create an offscreen QApplication so labels will work
        try:
            from Qt.QtWidgets import QApplication
        except ModuleNotFoundError:
            return  # ChimeraX being used without Qt
        import chimerax
        app_name = chimerax.app_dirs.appname if hasattr(chimerax, 'app_dirs') else 'ChimeraX'
        self._app = QApplication([app_name, '-platform', 'offscreen'])

    def splash_info(self, message, splash_step=None, num_splash_steps=None):
        import sys
        if splash_step is None:
            print(message, file=sys.stderr)
        else:
            print("%.2f%% done: %s" % (splash_step / num_splash_steps * 100,
                                       message), file=sys.stderr)

    def build(self):
        pass  # nothing to build

    def quit(self):
        import os
        import sys
        session = self._session()  # resolve back reference
        session.logger.status("Exiting ...", blank_after=0)
        session.logger.clear()   # Clear logging timers
        sys.exit(os.EX_OK)

    def event_loop(self):
        from queue import Queue
        self._queue = Queue()
        session = self._session()  # resolve back reference
        input = _Input(session)
        input.start()
        from .tasks import TaskState
        while input.state not in [TaskState.FINISHED, TaskState.TERMINATED]:
            func, args, kw = self._queue.get()
            try:
                func(*args, **kw)
            finally:
                self._queue.task_done()

    def thread_safe(self, func, *args, **kw):
        if self._queue:
            self._queue.put((func, args, kw))
        else:
            func(*args, **kw)


class _Input(Task):

    SESSION_ENDURING = True

    def __init__(self, session):
        # Initializer, runs in UI thread
        super().__init__(session)
        from .commands import Command
        self._cmd = Command(session)
        from threading import Semaphore
        self._sem = Semaphore()

    def run(self):
        # Actual event loop, runs in our own thread
        # Schedules calls to self.execute in UI thread
        prompt = 'cmd> '
        if _color_output:
            prompt = _colors["prompt"] + prompt + _colors["endprompt"]
        ui = self.session.ui
        while True:
            try:
                self._sem.acquire()
                text = input(prompt)
                ui.thread_safe(self.run_command, text)
            except EOFError:
                # Need to get UI thread to do something
                # in order to detect termination of input thread
                ui.thread_safe(print, "EOF")
                self.session.logger.clear()
                break

    def run_command(self, text):
        # Run command from input queue, runs in UI thread
        # Separate from "execute" to handle input synchronization
        self.execute(text)
        self._sem.release()

    def execute(self, text):
        # Command execution, runs in UI thread
        from . import errors
        text = text.strip()
        if not text:
            return
        logger = self.session.logger
        try:
            self._cmd.run(text)
        except errors.NotABug as err:
            logger.error(str(err))
        except Exception:
            logger.error("\nUnexpected exception, save your work and exit:\n")
            import traceback
            logger.bug(traceback.format_exc())

    #
    # Required State methods, do nothing
    #
    def take_snapshot(self, session, flags):
        return

    @staticmethod
    def restore_snapshot(session, data):
        pass
