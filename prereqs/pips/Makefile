PREREQ_MAKE = 1
TOP	= ../..
include $(TOP)/mk/config.make
-include $(TOP)/.makerc
include Makefile.pip

# Force LANG to UTF-8 so that grako will install successfully
LANG	= en_US.UTF-8

COMMA = ,
EMPTY =
SPACE = $(EMPTY) $(EMPTY)
SOURCE_WHEELS =
SOURCE_VERSIONS =
WHEEL_CFLAGS ?=

CXSERVICES_VER = 1.2.3
CXSERVICES_DEPLOYMENT_VER ?= production

PATCHES = grako.patch
ifeq ($(OS),Windows)
ifneq ($(filter $(MSYSTEM),MSYS MINGW64 UCRT64),)
PATCHES += openmm_metadata.patch
else
PATCHES += openmm_metadata_cygwin.patch
endif
endif
ifeq ($(OS),Linux)
ifneq ($(OSARCH),LinuxArm64)
PATCHES += openmm_metadata.patch
endif
endif

ifeq ($(OSARCH),LinuxArm64)
# pynmrstar publishes no Linux aarch64 wheel.
# Since we use --no-build-isolation, maturin has to be installed beforehand,
# along with puccinialin (which bootstraps a Rust toolchain when none is
# present). The backend shells out to the `maturin` console script by bare
# name, so the directory pip installed the script into has to be on PATH too.
MATURIN_BUILD_TOOLS = maturin puccinialin
MATURIN_BUILD_ENV = PATH="$(shell $(APP_PYTHON_EXE) -c "import sysconfig; print(sysconfig.get_path('scripts'))"):$$PATH"
endif

CXSERVICES_WHEEL = cxservices-$(CXSERVICES_VER)-py3-none-any.whl

ifeq ($(OS),Darwin)
WHEEL_CFLAGS="-Wno-error=int-conversion"
SCIPY_WHEEL = $(subst ==,-,$(shell grep '"scipy' $(TOP)/pyproject.toml | sed -e 's/[\ ",]//g'))-cp314-cp314-macosx_12_0_arm64.whl
endif
PLATO_WHEELS = $(CXSERVICES_WHEEL)

all:

install:

list:
	$(PIP) list

app-list:
	$(APP_PIP) list

upgrade:

app-install: app_requirements.txt $(PLATO_WHEELS) $(SCIPY_WHEEL)
	# What the builds of packages in app_requirements.txt need, installed first
	# (in one install, since each takes a while to start):
	# - Cython, so ndindex builds on Linux ARM64
	# - numpy
	# - On Linux ARM64, what pynmrstar's sdist needs
	# - On macOS, our scipy wheel, rather than the one the requirements would
	#   pick
	$(APP_PIP_INSTALL) \
		$(shell grep Cython $(TOP)/pyproject.toml | sed -e 's/[\ #",]//g') \
		$(shell grep numpy app_requirements.txt | sed -e 's/[\ #",]//g') \
		$(MATURIN_BUILD_TOOLS) \
		$(if $(filter Darwin,$(OS)),./$(SCIPY_WHEEL))
	# With our own wheels too, in the same install
ifeq ($(OS),Windows)
	# OpenMM itself is an explicit requirement. Its CUDA plugin's NVIDIA
	# dependencies are removed by openmm_metadata.patch below; avoid downloading
	# and installing hundreds of MB just to uninstall them again.
	sed '/^openmm-cuda-12==/d' app_requirements.txt > app_requirements-with-deps.txt
	sed -n '/^openmm-cuda-12==/p' app_requirements.txt > app_requirements-no-deps.txt
	CFLAGS+=$(WHEEL_CFLAGS) $(APP_PIP_INSTALL) --no-build-isolation -r app_requirements-with-deps.txt $(PLATO_WHEELS)
	$(APP_PIP_INSTALL) --no-deps -r app_requirements-no-deps.txt
else
	$(MATURIN_BUILD_ENV) CFLAGS+=$(WHEEL_CFLAGS) $(APP_PIP_INSTALL) --no-build-isolation -r app_requirements.txt $(PLATO_WHEELS)
endif
ifdef USE_PYSIDE6
	$(APP_PIP_INSTALL) $(shell grep PySide6 $(TOP)/pyproject.toml | sed -e 's/[\ #",]//g')
	$(APP_PIP_INSTALL) $(shell grep shiboken6 $(TOP)/pyproject.toml | sed -e 's/[\ #",]//g')
endif
ifneq (,$(SOURCE_WHEELS))
	LANG=$(LANG) $(PIP_INSTALL) --no-build-isolation --no-binary $(subst $(SPACE),$(COMMA),$(SOURCE_WHEELS)) $(SOURCE_VERSIONS)
endif
ifdef DEV_DEPENDENCIES
	$(APP_PIP_INSTALL) --no-build-isolation -r dev_requirements.txt
endif
	-for p in $(PATCHES); do \
		patch --ignore-whitespace -d $(APP_PYSITEDIR) -N -p0 < $$p ; \
	done
ifneq (,$(filter $(OS),Windows Linux))
ifneq ($(OSARCH),LinuxArm64)
	# openmm-cuda-12 brings in ~600MB of CUDA dependencies it does not use
	$(APP_PIP) uninstall -y nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cuda-cupti-cu12 nvidia-cufft-cu12
endif
	$(APP_PIP) uninstall -y nvidia-nvjitlink-cu12
endif
	# Build-only tools.  On macOS, uv comes along when the build tree's
	# Python.framework is copied into the app, but is only run from the build
	# tree's Python.
	$(APP_PIP) uninstall -y $(MATURIN_BUILD_TOOLS) uv

app_requirements.txt: ../../pyproject.toml
	$(APP_PYTHON_BIN) make_requirements.py

uv-install: $(PLATO_WHEELS)
	uv pip install -r $(TOP)/pyproject.toml --all-extras
	uvx pip download --platform=macosx_12_0_arm64 --no-deps $(shell grep '"scipy' $(TOP)/pyproject.toml | sed 's/[\ #",]//g')
ifeq ($(OSARCH),DarwinArm64)
	uv pip install ./$(SCIPY_WHEEL)
endif
	-for p in $(PATCHES); do \
		patch --ignore-whitespace -d $(TOP)/.venv/lib/python3.11/site-packages/ -N -p0 < $$p ; \
	done

app-upgrade: app_requirements.txt
	$(APP_PIP_INSTALL) -U -r app_requirements.txt

# Example targets for patching a pip package. These targets would
# be dependencies of the install and app-install targets.
#
# MPL_VERSION	= 1.5.1
#
# $(PYSITEDIR)/matplotlib:
#	LANG=$(LANG) $(PIP) install matplotlib==$(MPL_VERSION)
#	-for p in $(MPL_PATCHES); do \
#		patch -d $(PYSITEDIR) -N -p0 < $$p ; \
#	done
#
# $(APP_PYSITEDIR)/matplotlib:
#	LANG=$(LANG) $(APP_PIP) install matplotlib==$(MPL_VERSION)
#	-for p in $(MPL_PATCHES); do \
#		patch -d $(APP_PYSITEDIR) -N -p0 < $$p ; \
#	done

clean:
	-rm -f pip.log
	-rm -f app_requirements.txt app_requirements-with-deps.txt app_requirements-no-deps.txt
	make -C package_checker clean

outdated:
	$(PIP) list --outdated --format=columns
	@echo ""
	@echo "Known issues:"
	@echo "  distlib 0.2.7 last version that works with 'toolshed uninstall'"
	@echo "  grako (3.16.5 is the last version that works [see #3460])"
	@echo "  lineprofiler 2.1.2, newer versions 3.0 and above require cmake"
	@echo "  jedi (pulled in by line-profiler)"
	@echo "  MarkupSafe (pulled in by Jinja2)"
	@echo "  parso (pulled in by line-profiler via jedi)"
	@echo "  pip, wheel, setuptools versions are set in ../python/Makefile"
	@echo "  pyzmq (pulled in by ipykernel via jupyter-client)"
	@echo "  snowballstemmer (pulled in by Sphinx)"
	@echo "  tornado (pulled in by ipykernel)"

app-outdated:
	$(APP_PIP) list --outdated --format=columns

src-outdated:
	$(PYTHON_EXE) -m package_checker ../../src

# uv has no "pip download" equivalent (astral-sh/uv#3163), so fetch the
# cross-platform scipy wheel with real pip, which the app Python still ships.
ifeq ($(OS),Darwin)
$(SCIPY_WHEEL):
	$(APP_PYTHON_EXE) -m pip download --platform=macosx_12_0_arm64 --no-deps $(shell grep '"scipy' $(TOP)/pyproject.toml | sed 's/[\ ",]//g')
endif

$(CXSERVICES_WHEEL):
	$(call FETCH_PREREQ_TO,$@,$(PREREQS_ARCHIVE)/cxservices/cxservices-$(CXSERVICES_VER)-$(CXSERVICES_DEPLOYMENT_VER)-py3-none-any.whl)
