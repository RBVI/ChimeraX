#
# vi:set expandtab shiftwidth=4:
#
# Recompress ParmEd's nonstandard CCD residue templates with xz.
#
# ParmEd ships them as an 18 MB gzipped JSON file, which the disk image
# cannot compress any further.  With xz's extreme preset the same data is
# 7 MB.  ParmEd only reads it when a PDB or PDBx/mmCIF file is parsed with
# all_residue_template_match=True, and its loader is changed to read the
# xz file instead.
#
# If a new ParmEd changes the loader, the script fails and leaves ParmEd
# alone; update LOADER_GZIP and LOADER_XZ to match.
#
# Usage: python repack_parmed.py [SITE_PACKAGES_DIR]
#
import base64
import gzip
import hashlib
import lzma
import os
import shutil
import sys
import sysconfig
import tempfile

DATA = os.path.join("parmed", "modeller", "data")
GZ_NAME = "nonstandard_ccd_residue_templates.json.gz"
XZ_NAME = "nonstandard_ccd_residue_templates.json.xz"
LOADER = os.path.join("parmed", "modeller", "standardtemplates.py")

# The body of parmed.modeller.standardtemplates.get_nonstandard_ccd_residues()
LOADER_GZIP = '''\
    import gzip
    path = Path(__file__).parent / "data" / "nonstandard_ccd_residue_templates.json.gz"
    with TextIOWrapper(gzip.open(path, "rb")) as ifh:
'''
LOADER_XZ = '''\
    import lzma
    path = Path(__file__).parent / "data" / "nonstandard_ccd_residue_templates.json.xz"
    with TextIOWrapper(lzma.open(path, "rb")) as ifh:
'''

# The JSON is very repetitive, so the extreme preset makes it a third
# smaller than -9 does
XZ_PRESET = 9 | lzma.PRESET_EXTREME
CHUNK = 1 << 20


def recompress(gz_path, xz_path):
    """Write the contents of gz_path to xz_path with xz, and check them"""
    tmp = xz_path + ".tmp"
    with gzip.open(gz_path, "rb") as src, \
            lzma.open(tmp, "wb", preset=XZ_PRESET) as dst:
        shutil.copyfileobj(src, dst, CHUNK)
    with gzip.open(gz_path, "rb") as a, lzma.open(tmp, "rb") as b:
        while True:
            chunk = a.read(CHUNK)
            matches = chunk == b.read(CHUNK)
            if not matches or not chunk:
                break
    if not matches:
        os.remove(tmp)
        raise RuntimeError("%s does not match %s" % (tmp, gz_path))
    os.replace(tmp, xz_path)


def record_line(site_packages, relpath):
    """A RECORD line for a file: path, sha256 hash and size"""
    with open(os.path.join(site_packages, relpath), "rb") as f:
        data = f.read()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "%s,sha256=%s,%d" % (relpath.replace(os.sep, "/"),
                                digest.rstrip(b"=").decode(), len(data))


def replace_text(path, text):
    # uv can hardlink installed files to its cache.
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                    dir=os.path.dirname(path), delete=False)
    try:
        with f:
            f.write(text)
        shutil.copymode(path, f.name)
        os.replace(f.name, path)
    finally:
        if os.path.exists(f.name):
            os.remove(f.name)


def update_record(site_packages):
    """Make ParmEd's RECORD list the xz file and the changed loader, so
    pip uninstalls them"""
    gz = (DATA + os.sep + GZ_NAME).replace(os.sep, "/")
    xz = (DATA + os.sep + XZ_NAME).replace(os.sep, "/")
    loader = LOADER.replace(os.sep, "/")
    for fn in os.listdir(site_packages):
        record = os.path.join(site_packages, fn, "RECORD")
        if not fn.endswith(".dist-info") or not os.path.isfile(record):
            continue
        with open(record, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if not any(line.startswith(loader + ",") for line in lines):
            continue
        new_lines = []
        for line in lines:
            if line.startswith((gz + ",", xz + ",")):
                line = record_line(site_packages, xz)
            elif line.startswith(loader + ","):
                line = record_line(site_packages, LOADER)
            new_lines.append(line)
        if new_lines != lines:
            replace_text(record, "\n".join(new_lines) + "\n")


def repack(site_packages):
    """Recompress the templates and change ParmEd's loader, returning
    whether ParmEd is absent, already repacked or now repacked"""
    loader = os.path.join(site_packages, LOADER)
    if not os.path.exists(loader):
        print("repack_parmed: no ParmEd in %s" % site_packages)
        return True
    gz_path = os.path.join(site_packages, DATA, GZ_NAME)
    xz_path = os.path.join(site_packages, DATA, XZ_NAME)
    with open(loader, encoding="utf-8") as f:
        source = f.read()
    uses_xz = LOADER_XZ in source
    if uses_xz and os.path.exists(xz_path) and not os.path.exists(gz_path):
        return True
    if not (uses_xz or LOADER_GZIP in source) or not os.path.exists(gz_path):
        print("repack_parmed: ParmEd no longer loads %s the way"
              " repack_parmed.py expects; update LOADER_GZIP and LOADER_XZ"
              % GZ_NAME, file=sys.stderr)
        return False
    size = os.path.getsize(gz_path)
    if not (uses_xz and os.path.exists(xz_path)):
        recompress(gz_path, xz_path)
    if not uses_xz:
        replace_text(loader, source.replace(LOADER_GZIP, LOADER_XZ))
    update_record(site_packages)
    os.remove(gz_path)
    print("repack_parmed: recompressed %s from %.0f MB to %.0f MB"
          % (GZ_NAME, size / 1e6, os.path.getsize(xz_path) / 1e6))
    return True


if __name__ == "__main__":
    if len(sys.argv) > 1:
        site_packages = sys.argv[1]
    else:
        site_packages = sysconfig.get_path("purelib")
    raise SystemExit(0 if repack(site_packages) else 1)
