#
# vi:set expandtab shiftwidth=4:
#
# Recompress ParmEd's CCD residue templates with xz.
#
# ParmEd ships nonstandard_ccd_residue_templates.json.gz (18 MB gzipped) and
# ccd_residue_templates.json (15 MB uncompressed).  Recompressing both with
# xz's extreme preset shrinks them to ~7 MB and ~0.3 MB respectively, and
# their loaders are changed to read the .xz files instead.
#
# If a new ParmEd changes either loader, the script fails and leaves ParmEd
# alone; update the corresponding LOADER constants to match.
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
STD_JSON_NAME = "ccd_residue_templates.json"
STD_XZ_NAME = "ccd_residue_templates.json.xz"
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

# The body of parmed.modeller.standardtemplates.get_standard_residue_template_library()
STD_LOADER_JSON = '''\
    path = Path(__file__).parent / "data" / "ccd_residue_templates.json"
    with path.open("r") as ifh:
'''
STD_LOADER_XZ = '''\
    import lzma
    path = Path(__file__).parent / "data" / "ccd_residue_templates.json.xz"
    with TextIOWrapper(lzma.open(path, "rb")) as ifh:
'''

TEMPLATES = (
    (GZ_NAME, XZ_NAME, LOADER_GZIP, LOADER_XZ, "LOADER_GZIP and LOADER_XZ"),
    (STD_JSON_NAME, STD_XZ_NAME, STD_LOADER_JSON, STD_LOADER_XZ,
     "STD_LOADER_JSON and STD_LOADER_XZ"),
)

# The JSON is very repetitive, so the extreme preset makes it a third
# smaller than -9 does
XZ_PRESET = 9 | lzma.PRESET_EXTREME
CHUNK = 1 << 20


def _open_source(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def recompress(src_path, xz_path):
    """Write the contents of src_path (plain or gzipped) to xz_path with xz,
    and verify them"""
    tmp = xz_path + ".tmp"
    with _open_source(src_path) as src, \
            lzma.open(tmp, "wb", preset=XZ_PRESET) as dst:
        shutil.copyfileobj(src, dst, CHUNK)
    with _open_source(src_path) as a, lzma.open(tmp, "rb") as b:
        while True:
            chunk = a.read(CHUNK)
            matches = chunk == b.read(CHUNK)
            if not matches or not chunk:
                break
    if not matches:
        os.remove(tmp)
        raise RuntimeError("%s does not match %s" % (tmp, src_path))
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
    """Make ParmEd's RECORD list the xz files and the changed loader, so
    pip uninstalls them"""
    loader = LOADER.replace(os.sep, "/")
    replacements = []
    for src_name, xz_name, _, _, _ in TEMPLATES:
        xz_rel = (DATA + os.sep + xz_name).replace(os.sep, "/")
        if os.path.exists(os.path.join(site_packages, DATA, xz_name)):
            src_rel = (DATA + os.sep + src_name).replace(os.sep, "/")
            replacements.append(((src_rel + ",", xz_rel + ","), xz_rel))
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
            for prefixes, xz_rel in replacements:
                if line.startswith(prefixes):
                    line = record_line(site_packages, xz_rel)
                    break
            else:
                if line.startswith(loader + ","):
                    line = record_line(site_packages, LOADER)
            new_lines.append(line)
        if new_lines != lines:
            replace_text(record, "\n".join(new_lines) + "\n")


def repack(site_packages):
    """Recompress the templates and change ParmEd's loaders, returning
    whether ParmEd is absent, already repacked or now repacked"""
    loader = os.path.join(site_packages, LOADER)
    if not os.path.exists(loader):
        print("repack_parmed: no ParmEd in %s" % site_packages)
        return True
    with open(loader, encoding="utf-8") as f:
        source = f.read()

    pending = []
    for src_name, xz_name, orig_loader, xz_loader, hint in TEMPLATES:
        src_path = os.path.join(site_packages, DATA, src_name)
        xz_path = os.path.join(site_packages, DATA, xz_name)
        uses_xz = xz_loader in source
        if uses_xz and os.path.exists(xz_path) and not os.path.exists(src_path):
            continue
        if not (uses_xz or orig_loader in source) or not os.path.exists(src_path):
            print("repack_parmed: ParmEd no longer loads %s the way"
                  " repack_parmed.py expects; update %s"
                  % (src_name, hint), file=sys.stderr)
            return False
        pending.append((src_name, src_path, xz_path, orig_loader, xz_loader, uses_xz))

    if not pending:
        return True

    new_source = source
    sizes = []
    for src_name, src_path, xz_path, orig_loader, xz_loader, uses_xz in pending:
        sizes.append((src_name, src_path, xz_path, os.path.getsize(src_path)))
        if not (uses_xz and os.path.exists(xz_path)):
            recompress(src_path, xz_path)
        if not uses_xz:
            new_source = new_source.replace(orig_loader, xz_loader)
    if new_source != source:
        replace_text(loader, new_source)
    update_record(site_packages)
    for src_name, src_path, xz_path, before in sizes:
        os.remove(src_path)
        print("repack_parmed: recompressed %s from %.1f MB to %.1f MB"
              % (src_name, before / 1e6, os.path.getsize(xz_path) / 1e6))
    return True


if __name__ == "__main__":
    if len(sys.argv) > 1:
        site_packages = sys.argv[1]
    else:
        site_packages = sysconfig.get_path("purelib")
    raise SystemExit(0 if repack(site_packages) else 1)
