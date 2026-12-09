# Cython modules that use only Python's C API
PREBUILD_EXTENSIONS = mmcif mmcif_write

include ../Makefile.bundle

build wheel install install-editable app-install uv-wheel uv-install:	lib

clean: lib-clean
	rm -f components.cif aa-variants-v1.cif stdresidues.cif variants.cif

prebuild: lib

lib:
	$(MAKE) -C mmcif_cpp source

lib-clean:
	$(MAKE) -C mmcif_cpp clean


stdresidues.cif variants.cif: components.cif aa-variants-v1.cif
	./mkstdres.py || rm stdresidues.cif variants.cif
	cp stdresidues.cif variants.cif src

components.cif:
	wget https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz && \
	gunzip components.cif.gz || rm components.cif

aa-variants-v1.cif:
	wget https://files.wwpdb.org/pub/pdb/data/monomers/aa-variants-v1.cif.gz && \
	gunzip aa-variants-v1.cif.gz || rm aa-variants-v1.cif
