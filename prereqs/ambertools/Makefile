PREREQ_MAKE = 1
TOP	= ../..
include $(TOP)/mk/config.make

# Using AmberTools distribution from https://ambermd.org

CMAKE_FLAGS = -DCMAKE_INSTALL_PREFIX=$(CMAKE_INSTALL_DIR) -DDOWNLOAD_MINICONDA=FALSE -DBUILD_PYTHON=FALSE -DFORCE_INTERNAL_LIBS=netcdf
ifeq ($(OS),Linux)
CMAKE_FLAGS += -DCOMPILER=GNU
else
CMAKE_FLAGS += -DCOMPILER=CLANG
endif
#ifeq ($(OSARCH),DarwinIntel64)
ifeq ($(OS),Darwin)
VERSION = 20
SRC_VERSION = 20
SRC_NAME = amber
else
VERSION = 26
SRC_VERSION = 26
SRC_NAME = ambertools
endif

# to upload new binary versions, set USE_PREBUILT to false and UPLOAD_PREBUILT to true;
# once all platforms have been successfully built, set USE_PREBUILT to true and UPLOAD_PREBUILT to false
#ifeq ($(OS),Windows)
#USE_PREBUILT=false
#UPLOAD_PREBUILT=true
#else
USE_PREBUILT=true
UPLOAD_PREBUILT=false
#endif
ifeq ($(OS),Linux)
# From the distribution detectOS.make found; the Red Hat family besides CentOS runs Rocky's build
ifdef FLATPAK_DIST
LINUX_FLAVOR = Freedesktop
else ifeq ($(DISTRO_NAME),centos)
LINUX_FLAVOR = CentOS
else ifdef CENTOS_DIST
LINUX_FLAVOR = Rocky
else ifdef UBUNTU_DIST
LINUX_FLAVOR = Ubuntu
else ifdef DEBIAN_DIST
LINUX_FLAVOR = Debian
endif
LINUX_RELEASE = $(firstword $(subst ., ,$(DISTRO_VER)))
AMBERTOOLS_PREBUILT = ambertools-$(VERSION)-$(OS)-$(LINUX_FLAVOR)-$(LINUX_RELEASE).tar.bz2
ifdef FLATPAK_DIST
# Freedesktop 26.08 reuses the AmberTools binaries built on 24.08.
AMBERTOOLS_FLATPAK_RELEASE = $(patsubst 26,24,$(LINUX_RELEASE))
ifeq ($(OSARCH),LinuxArm64)
AMBERTOOLS_PREBUILT = ambertools-24-$(OS)-arm-$(LINUX_FLAVOR)-$(AMBERTOOLS_FLATPAK_RELEASE).tar.bz2
else
AMBERTOOLS_PREBUILT = ambertools-24-$(OS)-$(LINUX_FLAVOR)-$(AMBERTOOLS_FLATPAK_RELEASE).tar.bz2
endif
endif
ifndef LINUX_FLAVOR
USE_PREBUILT=false
endif
else
AMBERTOOLS_PREBUILT = ambertools-$(VERSION)-$(OS).tar.bz2
ifeq ($(OS),Darwin)
AMBERTOOLS_FLIBS_PREBUILT = ambertools-flibs-$(VERSION)-$(OS).tar.bz2
FLIB_NAMES_FILE = $(tmpdir)/mac_flib_names
endif
endif

CMAKE = cmake

DISTRIBUTION = AmberTools$(VERSION).tar.bz2
SOURCE = $(tmpdir)/AmberTools$(VERSION)
AMBERHOME = $(SOURCE)/$(SRC_NAME)$(SRC_VERSION)_src
CMAKE_BUILD_DIR = $(SOURCE)/amber$(SRC_VERSION)_build
CMAKE_INSTALL_DIR = $(SOURCE)/amber$(SRC_VERSION)_install
CMAKE_TOOL_SRC = $(CMAKE_BUILD_DIR)/AmberTools/src
TOOL_SRC = $(AMBERHOME)/AmberTools/src
AMBERBIN_SRC = $(CMAKE_INSTALL_DIR)/bin
AMBERLIB_SRC = $(CMAKE_INSTALL_DIR)/lib
AMBERBIN_DST_HOME = $(app_bindir)/amber$(VERSION)
AMBERBIN_DST = $(AMBERBIN_DST_HOME)/bin
ifeq ($(OS),Windows)
AMBERLIB_DST = $(AMBERBIN_DST)
else
AMBERLIB_DST = $(app_libdir)
endif
AMBERDAT_SRC = $(AMBERHOME)/dat
AMBERDAT_DST = $(AMBERBIN_DST_HOME)/dat
AMBERDAT_ANTECHAMBER_SRC = $(AMBERDAT_SRC)/antechamber
AMBERDAT_ANTECHAMBER_DST = $(AMBERDAT_DST)/antechamber
AMBERDAT_PARM_SRC = $(AMBERDAT_SRC)/leap/parm
AMBERDAT_PARM_DST = $(AMBERDAT_DST)/leap/parm

PATCHES	= $(wildcard AmberTools-*.patch)

test: $(SOURCE)

ENV_OPTS =
ifeq ($(OS),Windows)
CONFIG_ARGS = -cygwin gnu
ENV_OPTS = -u CC -u CXX FFLAGS=-fallow-argument-mismatch
PATCHES += flex-cygwin.patch
else ifeq ($(OS),Linux)
CONFIG_ARGS = gnu
ENV_OPTS = FFLAGS=-fallow-argument-mismatch
ifdef UBUNTU_DIST
ifeq ($(shell expr $(UBUNTU_DIST) '>' 18.04),1)
ENV_OPTS += CC=gcc-9 FC=gfortran-9
endif
endif
else ifeq ($(OS),Darwin)
CONFIG_ARGS = clang
endif

LIBGCCDIR=
ifeq ($(wildcard /usr/local/gfortran/*),)
ifeq ($(wildcard /usr/local/opt/gcc/lib/gcc/current/*),)
ifeq ($(wildcard /opt/homebrew/opt/gcc/lib/gcc/current/*),)
FLIBDIR = /usr/local/lib
else
FLIBDIR = /opt/homebrew/opt/gcc/lib/gcc/current
LIBGCCDIR = /opt/homebrew/opt/gcc/lib/gcc/current
endif
else
FLIBDIR = /usr/local/opt/gcc/lib/gcc/current
endif
else
FLIBDIR = /usr/local/gfortran/lib
endif

ifeq ($(USE_PREBUILT),true)
install:

# Unpack once into each app, since one build may reach app-install more than
# once (on macOS, Python.app-install depends on it; see prereqs/Makefile)
AMBERTOOLS_STAMP = $(AMBERBIN_DST_HOME)/.installed-$(AMBERTOOLS_PREBUILT)
app-install: $(AMBERTOOLS_STAMP)

$(AMBERTOOLS_STAMP): $(AMBERTOOLS_PREBUILT)
	-mkdir -p $(AMBERBIN_DST_HOME)
ifeq ($(OS),Windows)
	# Antechamber complains bitterly about a missing tmp directory otherwise
	-mkdir -p $(AMBERBIN_DST_HOME)/tmp
endif
	 tar xf $(AMBERTOOLS_PREBUILT) -C $(AMBERBIN_DST_HOME) --no-same-owner
ifeq ($(OS),Darwin)
	tar xf $(AMBERTOOLS_FLIBS_PREBUILT) -C $(app_libdir)
endif
	touch $@

# The flibs archive first, so this one existing means both are complete
$(AMBERTOOLS_PREBUILT):
ifeq ($(OS),Darwin)
	$(call FETCH_PREREQ_TO,$(AMBERTOOLS_FLIBS_PREBUILT),$(PREREQS_ARCHIVE)/ambertools/$(AMBERTOOLS_FLIBS_PREBUILT))
endif
	$(call FETCH_PREREQ_TO,$@,$(PREREQS_ARCHIVE)/ambertools/$(AMBERTOOLS_PREBUILT))

else
install: $(SOURCE)
	-mkdir $(CMAKE_BUILD_DIR) $(CMAKE_INSTALL_DIR)
	cd $(CMAKE_BUILD_DIR) && env PATH="$(PATH):/opt/homebrew/bin:/usr/local/bin" $(CMAKE) $(AMBERHOME) $(CMAKE_FLAGS)
	for i in netcdf-4.6.1 netcdf-fortran-4.4.4 arpack sff cifparse lapack blas ; do \
		if [ -e $(CMAKE_TOOL_SRC)/$$i ] ; then \
			cd $(CMAKE_TOOL_SRC)/$$i && $(MAKE) install ; \
		fi ; \
	done
	cd $(CMAKE_TOOL_SRC)/sqm && $(MAKE) install
	cd $(CMAKE_TOOL_SRC)/antechamber && $(MAKE) install

app-install: install
	-mkdir -p $(AMBERBIN_DST) $(AMBERDAT_ANTECHAMBER_DST) $(AMBERDAT_PARM_DST)
	$(RSYNC) $(AMBERBIN_SRC)/* --exclude wrapped_progs $(AMBERBIN_DST)
	# Some executables live directly in bin, but many are shell scripts whose
	# executables are in the "wrapped_progs" subdir; overwrite those...
	$(RSYNC) $(AMBERBIN_SRC)/wrapped_progs/* $(AMBERBIN_DST)
	$(RSYNC) $(AMBERDAT_ANTECHAMBER_SRC)/* $(AMBERDAT_ANTECHAMBER_DST)
	$(RSYNC) $(AMBERDAT_PARM_SRC)/gaff2.dat $(AMBERDAT_PARM_DST)
	$(RSYNC) $(AMBERLIB_SRC)/*.$(SHLIB_EXT) $(AMBERLIB_DST)
ifneq ($(LIBGCCDIR),)
	for gcclib in $(LIBGCCDIR)/libgcc*.$(SHLIB_EXT) ; do \
		$(RSYNC) $$gcclib $(app_libdir); \
		filename=`basename $$gcclib`; \
		install_name_tool -id @executable_path/$$filename $(app_libdir)/$$filename; \
		codesign --force -s - $(app_libdir)/$$filename; \
	done;
endif
ifeq ($(OS),Windows)
	$(RSYNC) /usr/bin/cygwin1.dll /usr/bin/cyggcc_s-seh*.dll /usr/bin/cyggfortran*.dll /usr/bin/cygquadmath*.dll /usr/bin/cygreadline*.dll /usr/bin/cygintl*.dll /usr/bin/cygncursesw*.dll /usr/bin/cygiconv*.dll /bin/sh.exe $(AMBERBIN_DST)
endif
ifeq ($(OS),Darwin)
	install_name_tool -rpath @loader_path/../../lib @loader_path/../../../lib $(AMBERBIN_DST)/antechamber
	install_name_tool -rpath @loader_path/../../lib @loader_path/../../../lib $(AMBERBIN_DST)/atomtype
	install_name_tool -rpath @loader_path/../../lib @loader_path/../../../lib $(AMBERBIN_DST)/bondtype
	install_name_tool -rpath @loader_path/../lib @loader_path/../../../lib $(AMBERBIN_DST)/sqm
	# copy the shared libraries needed by the fortran executables and fix up their paths
	# then do the same for libs that those shared libraries use
	cat /dev/null > $(FLIB_NAMES_FILE)
	cd $(AMBERBIN_DST) && for i in sqm; do \
		echo "rummaging through program" $$i ; \
		for j in `otool -L $$i | awk '(NF > 1 && $$1 ~ /^$(subst /,\/,$(FLIBDIR))/) { print $$1 }'`; do \
			echo "processing direct lib", $$j ; \
			rm -f $(app_libdir)/$$j; \
			cp $$j $(app_libdir); \
			filename=`basename $$j`; \
			echo "$$filename " >> $(FLIB_NAMES_FILE); \
			install_filename=$(app_libdir)/$$filename; \
			install_name_tool -id @executable_path/$$filename $$install_filename; \
			install_name_tool -change $$j @rpath/$$filename $$i; \
			codesign --force -s - $$install_filename ; \
		done; \
	done; \
	for copied_lib in $(AMBERLIB_SRC)/*.$(SHLIB_EXT); do \
		echo "processing copied lib", $$copied_lib ; \
		libname=`basename $$copied_lib`; \
		copy=$(AMBERLIB_DST)/$$libname; \
		for k in `otool -L $$copied_lib | awk '(NF > 1 && $$1 ~ /^$(subst /,\/,$(FLIBDIR))/) { print $$1 }'`; do \
			echo "processing indirect lib", $$k ; \
			subfilename=`basename $$k`; \
			install_name_tool -change $$k @rpath/$$subfilename $$copy; \
			codesign --force -s - $$copy ; \
		done; \
	done; \
	codesign --force -s - $$i ;
endif
ifeq ($(UPLOAD_PREBUILT),true)
	tar cjf $(AMBERTOOLS_PREBUILT) -C "$(AMBERBIN_DST_HOME)" .
ifeq ($(OS),Darwin)
	tar cjf $(AMBERTOOLS_FLIBS_PREBUILT) -C "$(app_libdir)" `cat $(FLIB_NAMES_FILE)`
endif
	$(MAKE) upload-new-binary-version
endif
ifeq ($(OS),Darwin)
	rm $(tmpdir)/mac_flib_names
endif

$(SOURCE): $(DISTRIBUTION)
	-mkdir $(SOURCE)
	tar xf $(DISTRIBUTION) -C $(SOURCE) --no-same-owner
ifneq (,$(PATCHES))
	for p in $(PATCHES); do \
		(cd $(AMBERHOME) && patch -f -p0) < $$p ; \
	done
endif
## BUILD_TYPE is empty for local builds, otherwise one of daily, candidate, production
#ifeq ($(BUILD_TYPE),daily)
#	-cd $(AMBERHOME) && env AMBERHOME='$(AMBERHOME)' ./update_amber --update
#else
#	cd $(AMBERHOME) && env AMBERHOME='$(SOURCE)' ./update_amber --update
#endif
endif

$(DISTRIBUTION):
	$(call FETCH_PREREQ_TO,$@,$(PREREQS_ARCHIVE)/ambertools/$(DISTRIBUTION))

upload-new-source-version:
	$(RSYNC) $(DISTRIBUTION) $(PREREQS_UPLOAD)/ambertools

upload-new-binary-version:
	$(RSYNC) $(AMBERTOOLS_PREBUILT) $(PREREQS_UPLOAD)/ambertools
ifeq ($(OS),Darwin)
	$(RSYNC) $(AMBERTOOLS_FLIBS_PREBUILT) $(PREREQS_UPLOAD)/ambertools
endif

clean:
	rm -rf $(SOURCE) $(AMBERTOOLS_PREBUILT)
ifeq ($(OS),Darwin)
	rm -rf $(AMBERTOOLS_FLIBS_PREBUILT)
endif
