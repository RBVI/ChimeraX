# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2022 Regents of the University of California. All rights reserved.
# The ChimeraX application is provided pursuant to the ChimeraX license
# agreement, which covers academic and commercial uses. For more details, see
# <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
#
# This particular file is part of the ChimeraX library. You can also
# redistribute and/or modify it under the terms of the GNU Lesser General
# Public License version 2.1 as published by the Free Software Foundation.
# For more details, see
# <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
#
# THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
# EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
# LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
# VERSION 2.1
#
# This notice must be embedded in or attached to all copies, including partial
# copies, of the software or any revisions or derivations thereof.
# === UCSF ChimeraX Copyright ===
__version__ = "1.6.1"
import importlib.metadata
import logging
import sys

from collections import defaultdict
from typing import Optional

from packaging.requirements import Requirement

from .bundle_builder import BundleBuilder  # noqa
from .bundle_builder_toml import Bundle as BundleBuilderTOML
from .metadata_templates import metadata_preamble, pure_wheel_platforms

log = logging.getLogger()

if sys.version_info < (3, 11, 0):
    import tomli as tomllib
else:
    import tomllib


# These are entry points for copying files into
# .dist-info directories of wheels when they are built
def copy_distinfo_file(cmd, basename, filename, binary=""):
    """Entry point to copy files into bundle .dist-info directory.

    File is copied as text if binary is '', and as binary if 'b'.
    """
    encoding = None if binary else "utf-8"
    try:
        with open(basename, "r" + binary, encoding=encoding) as fi:
            value = fi.read()
            import logging

            log = logging.getLogger()
            log.info("copying %s" % basename)
            if not cmd.dry_run:
                with open(filename, "w" + binary, encoding=encoding) as fo:
                    fo.write(value)
    except IOError:
        # Missing file is okay
        pass


def copy_distinfo_binary_file(cmd, basename, filename):
    copy_distinfo_file(cmd, basename, filename, binary="b")


package_toolshed_name_map: dict[str, str] = {
    "chimerax.add_charge": "ChimeraX-AddCharge",
    "chimerax.addh": "ChimeraX-AddH",
    "chimerax.alignment_algs": "ChimeraX-AlignmentAlgorithms",
    "chimerax.alignment_headers": "ChimeraX-AlignmentHdrs",
    "chimerax.alphafold": "ChimeraX-AlphaFold",
    "chimerax.altloc_explorer": "ChimeraX-AltlocExplorer",
    "chimerax.amber_info": "ChimeraX-AmberInfo",
    "chimerax.arrays": "ChimeraX-Arrays",
    "chimerax.atomsearch": "ChimeraX-AtomSearch",
    "chimerax.atomic": "ChimeraX-Atomic",
    "chimerax.atomic_lib": "ChimeraX-AtomicLibrary",
    "chimerax.axes_planes": "ChimeraX-AxesPlanes",
    "chimerax.basic_actions": "ChimeraX-BasicActions",
    "chimerax.bild": "ChimeraX-BILD",
    "chimerax.blastprotein": "ChimeraX-BlastProtein",
    "chimerax.bond_rot": "ChimeraX-BondRot",
    "chimerax.bug_reporter": "ChimeraX-BugReporter",
    "chimerax.build_structure": "ChimeraX-BuildStructure",
    "chimerax.bumps": "ChimeraX-Bumps",
    "chimerax.buttonpanel": "ChimeraX-ButtonPanel",
    "chimerax.cage_builder": "ChimeraX-CageBuilder",
    "chimerax.cellpack": "ChimeraX-CellPack",
    "chimerax.centroids": "ChimeraX-Centroids",
    "chimerax.chem_group": "ChimeraX-ChemGroup",
    "chimerax.clashes": "ChimeraX-Clashes",
    "chimerax.cmd_line": "ChimeraX-CommandLine",
    "chimerax.color_actions": "ChimeraX-ColorActions",
    "chimerax.color_globe": "ChimeraX-ColorGlobe",
    "chimerax.color_key": "ChimeraX-ColorKey",
    "chimerax.connect_structure": "ChimeraX-ConnectStructure",
    "chimerax.core": "ChimeraX-Core",
    "chimerax.core_formats": "ChimeraX-CoreFormats",
    "chimerax.coulombic": "ChimeraX-Coulombic",
    "chimerax.crosslinks": "ChimeraX-Crosslinks",
    "chimerax.crystal": "ChimeraX-Crystal",
    "chimerax.crystal_contacts": "ChimeraX-CrystalContacts",
    "chimerax.data_formats": "ChimeraX-DataFormats",
    "chimerax.dist_monitor": "ChimeraX-DistMonitor",
    "chimerax.dssp": "ChimeraX-Dssp",
    "chimerax.dunbrack_rotamer_lib": "ChimeraX-RotamerLibsDunbrack",
    "chimerax.dynameomics_rotamer_lib": "ChimeraX-RotamerLibsDynameomics",
    "chimerax.emdb_sff": "ChimeraX-EMDB-SFF",
    "chimerax.exp_cmd": "ChimeraX-ExperimentalCommands",
    "chimerax.file_history": "ChimeraX-FileHistory",
    "chimerax.function_key": "ChimeraX-FunctionKey",
    "chimerax.geometry": "ChimeraX-Geometry",
    "chimerax.glft": "ChimeraX-gltf",
    "chimerax.graphics": "ChimeraX-Graphics",
    "chimerax.hbonds": "ChimeraX-Hbonds",
    "chimerax.help_viewer": "ChimeraX-Help",
    "chimerax.hkcage": "ChimeraX-HKCage",
    "chimerax.hubmap": "ChimeraX-HuBMAP",
    "chimerax.ihm": "ChimeraX-IHM",
    "chimerax.image_formats": "ChimeraX-ImageFormats",
    "chimerax.imod": "ChimeraX-IMOD",
    "chimerax.interfaces": "ChimeraX-Contacts",
    "chimerax.io": "ChimeraX-IO",
    "chimerax.items_inspection": "ChimeraX-ItemsInspection",
    "chimerax.label": "ChimeraX-Label",
    "chimerax.leap_motion": "ChimeraX-LeapMotion",
    "chimerax.linux": "ChimeraX-LinuxSupport",
    "chimerax.list_info": "ChimeraX-ListInfo",
    "chimerax.log": "ChimeraX-Log",
    "chimerax.looking_glass": "ChimeraX-LookingGlass",
    "chimerax.maestro": "ChimeraX-Maestro",
    "chimerax.map": "ChimeraX-Map",
    "chimerax.map_data": "ChimeraX-MapData",
    "chimerax.map_eraser": "ChimeraX-MapEraser",
    "chimerax.map_filter": "ChimeraX-MapFilter",
    "chimerax.map_fit": "ChimeraX-MapFit",
    "chimerax.map_series": "ChimeraX-MapSeries",
    "chimerax.markers": "ChimeraX-Markers",
    "chimerax.mask": "ChimeraX-Mask",
    "chimerax.match_maker": "ChimeraX-MatchMaker",
    "chimerax.md_crds": "ChimeraX-MDcrds",
    "chimerax.meeting": "ChimeraX-Meeting",
    "chimerax.mlp": "ChimeraX-MLP",
    "chimerax.mmcif": "ChimeraX-mmCIF",
    "chimerax.mmtf": "ChimeraX-MMTF",
    "chimerax.model_panel": "ChimeraX-ModelPanel",
    "chimerax.model_series": "ChimeraX-ModelSeries",
    "chimerax.modeller": "ChimeraX-Modeller",
    "chimerax.mol2": "ChimeraX-Mol2",
    "chimerax.morph": "ChimeraX-Morph",
    "chimerax.mouse_modes": "ChimeraX-MouseModes",
    "chimerax.movie": "ChimeraX-Movie",
    "chimerax.neuron": "ChimeraX-Neuron",
    "chimerax.nih_presets": "ChimeraX-NIHPresets",
    "chimerax.nucleotides": "ChimeraX-Nucleotides",
    "chimerax.open_command": "ChimeraX-OpenCommand",
    "chimerax.pdb": "ChimeraX-PDB",
    "chimerax.pdb_bio": "ChimeraX-PDBBio",
    "chimerax.pdb_images": "ChimeraX-PDBImages",
    "chimerax.pdb_lib": "ChimeraX-PDBLibrary",
    "chimerax.pdb_matrices": "ChimeraX-PDBMatrices",
    "chimerax.phenix": "ChimeraX-Phenix",
    "chimerax.pick_blobs": "ChimeraX-PickBlobs",
    "chimerax.positions": "ChimeraX-Positions",
    "chimerax.preset_mgr": "ChimeraX-PresetMgr",
    "chimerax.pubchem": "ChimeraX-PubChem",
    "chimerax.read_pbonds": "ChimeraX-ReadPbonds",
    "chimerax.realsense": "ChimeraX-RealSense",
    "chimerax.registration": "ChimeraX-Registration",
    "chimerax.remote_control": "ChimeraX-RemoteControl",
    "chimerax.residue_fit": "ChimeraX-ResidueFit",
    "chimerax.rest_server": "ChimeraX-RestServer",
    "chimerax.richardson_rotamer_lib": "ChimeraX-RotamerLibsRichardson",
    "chimerax.rna_layout": "ChimeraX-RNALayout",
    "chimerax.rotamers": "ChimeraX-RotamerLibMgr",
    "chimerax.save_command": "ChimeraX-SaveCommand",
    "chimerax.scheme_mgr": "ChimeraX-SchemeMgr",
    "chimerax.sdf": "ChimeraX-SDF",
    "chimerax.segger": "ChimeraX-Segger",
    "chimerax.segment": "ChimeraX-Segment",
    "chimerax.sel_inspector": "ChimeraX-SelInspector",
    "chimerax.seqalign": "ChimeraX-Alignments",
    "chimerax.seqview": "ChimeraX-SeqView",
    "chimerax.shape": "ChimeraX-Shape",
    "chimerax.shell": "ChimeraX-Shell",
    "chimerax.shortcuts": "ChimeraX-Shortcuts",
    "chimerax.show_attr": "ChimeraX-ShowAttr",
    "chimerax.show_sequences": "ChimeraX-ShowSequences",
    "chimerax.sideview": "ChimeraX-SideView",
    "chimerax.signal_viewer": "ChimeraX-SignalViewer",
    "chimerax.sim_matrices": "ChimeraX-AlignmentMatrices",
    "chimerax.smiles": "ChimeraX-Smiles",
    "chimerax.smooth_lines": "ChimeraX-SmoothLines",
    "chimerax.spacenavigator": "ChimeraX-SpaceNavigator",
    "chimerax.speech": "ChimeraX-SpeechRecognition",
    "chimerax.std_commands": "ChimeraX-StdCommands",
    "chimerax.stl": "ChimeraX-STL",
    "chimerax.storm": "ChimeraX-Storm",
    "chimerax.struct_measure": "ChimeraX-StructMeasure",
    "chimerax.struts": "ChimeraX-Struts",
    "chimerax.surface": "ChimeraX-Surface",
    "chimerax.swap_res": "ChimeraX-SwapRes",
    "chimerax.swapaa": "ChimeraX-SwapAA",
    "chimerax.tape_measure": "ChimeraX-TapeMeasure",
    "chimerax.test": "ChimeraX-Test",
    "chimerax.toolbar": "ChimeraX-Toolbar",
    "chimerax.tug": "ChimeraX-Tug",
    "chimerax.ui": "ChimeraX-UI",
    "chimerax.uniprot": "ChimeraX-uniprot",
    "chimerax.unit_cell": "ChimeraX-UnitCell",
    "chimerax.viewdockx": "ChimeraX-ViewDockX",
    "chimerax.viperdb": "ChimeraX-VIPERdb",
    "chimerax.vive": "ChimeraX-Vive",
    "chimerax.volume_menu": "ChimeraX-VolumeMenu",
    "chimerax.vtk": "ChimeraX-VTK",
    "chimerax.wavefront_obj": "ChimeraX-WavefrontOBJ",
    "chimerax.webcam": "ChimeraX-WebCam",
    "chimerax.webservices": "ChimeraX-WebServices",
    "chimerax.zone": "ChimeraX-Zone",
    "cxwebservices": "ChimeraX-WebServices",
}

toolshed_package_name_map: dict[str, str] = {
    v: k for k, v in package_toolshed_name_map.items()
}


def _extract_license_from_classifiers(classifiers: list[str]) -> Optional[str]:
    license_classifier = None
    for classifier in classifiers:
        if classifier.startswith("License"):
            license_classifier = classifier
            classifiers.remove(classifier)
            break
    if license_classifier:
        license_classifier = (
            license_classifier.replace("License ::", "").rstrip().strip()
        )
    return license_classifier


def _extract_development_status_from_classifiers(
    classifiers: list[str],
) -> Optional[str]:
    development_classifier = None
    for classifier in classifiers:
        if classifier.startswith("Development Status"):
            development_classifier = classifier
            classifiers.remove(classifier)
            break
    return development_classifier


def _hack_build_deps_out_of_dependency_list(bi):
    dependencies = []
    build_dependencies = []
    build_dependencies_as_modules = []
    deps = list(bi.iter("Dependencies"))
    if len(deps) > 0:
        deps = deps[0]
        for e in list(deps.iter("Dependency")):
            pkg = e.get("name", "")
            ver = e.get("version", "")
            build = e.get("build", False)
            req = "%s %s" % (pkg, ver)
            try:
                Requirement(req)
            except ValueError:
                raise ValueError("Bad version specifier (see PEP 440): %r" % req)
            dependencies.append(req)
            if build:
                build_dependencies.append(req)
                build_dependencies_as_modules.append(
                    toolshed_package_name_map.get(pkg, pkg)
                )
    if next(bi.iter("CModule", "CLibrary"), None) is not None:
        core_dep = [dep for dep in dependencies if dep.startswith("ChimeraX-Core")]
        if not core_dep:
            # We are in the arrays bundle which deceptively omits its dependency on the
            # core because XML bundle builder includes core headers automatically. TOML
            # bundle builder on the other hand is a T crossing and I dotting kind of guy.
            core_dep = ["ChimeraX-Core ~=1.0"]
        build_dependencies.append(core_dep[0])
    return dependencies, build_dependencies, build_dependencies_as_modules


def _path_to_source_tree_location(path: str, dir: bool = False) -> str:
    if dir:
        return "/".join(["src", path])
    return "/".join(["src", *path.split("/")[:-1]])


def _extract_data_files(bi) -> dict[str, list[str]]:
    # Once again we are unable to use the bundle builder functions;
    # TOML bundle builder is slightly smarter than XML bundle builder.
    # There is no need to specify the name of an extension or library
    # as module data. We must go through extensions and make sure to
    # filter them out of package data, and then fix up the paths.
    dfiles_block = list(bi.iter("DataFiles"))
    data_files = defaultdict(list)
    if dfiles_block:
        dfiles_block = dfiles_block[0]
        module_and_library_names = {e.get("name") for e in bi.iter("CModule", "CLibrary")}
        for e in list(dfiles_block.iter("DataFile")):
            if len(BundleBuilder._get_element_text(e).split(".")) > 1:
                file, extension = BundleBuilder._get_element_text(e).split(".", 1)
            else:
                file = BundleBuilder._get_element_text(e)
                extension = ""
            if file in module_and_library_names:
                continue
            elif extension in ["so", "dylib", "dll"]:
                # These don't have to be listed as data files, they get
                # included automatically.
                continue
            else:
                fixed_path = _path_to_source_tree_location(file)

                if extension == "":
                    if len(file.split("/")) > 1:
                        maybe_file = file.split("/")[-1]
                        if maybe_file == "*":
                            data_files[fixed_path].append("*")
                else:
                    if len(file.split("/")) > 1:
                        # Are we dealing with a path?
                        maybe_file = file.split("/")[-1]
                        data_files[fixed_path].append(".".join([maybe_file, extension]))
                    else:
                        data_files[fixed_path].append(".".join([file, extension]))
        for e in list(dfiles_block.iter("DataDir")):
            source = BundleBuilder._get_element_text(e)
            fixed_path = _path_to_source_tree_location(source, dir=True)
            data_files[fixed_path].append("*")
    return data_files


def _extract_extra_files(bi) -> dict[str, list[str]]:
    efiles_block = list(bi.iter("ExtraFiles"))
    extra_files = defaultdict(list)
    if efiles_block:
        efiles_block = efiles_block[0]
        for e in list(efiles_block.iter("ExtraFile")):
            source = e.get("source")
            file = BundleBuilder._get_element_text(e)
            fixed_path = _path_to_source_tree_location(file)
            extra_files[fixed_path + "/"].append(source)
        for e in list(efiles_block.iter("ExtraDir")):
            source = e.get("source") + "/*"
            file = BundleBuilder._get_element_text(e)
            fixed_path = _path_to_source_tree_location(file, dir=True)
            extra_files[fixed_path].append(source)
    return extra_files


def _command_or_tool_classifiers(bi, kind):
    block = next(bi.iter("Classifiers"), None)
    if block is None:
        return
    for element in block.iter("ChimeraXClassifier"):
        classifier = BundleBuilder._get_element_text(element)
        if classifier.startswith(kind):
            _, name, category, description = classifier.split("::")
            yield {"name": name.strip(), "category": category.strip(), "description": description.strip()}


def _registrations(bi, tag):
    for block in bi.iter(tag):
        for element in block:
            if element.attrib:
                yield {"manager": block.get("manager"), **element.attrib}


def _extract_c_extensions(bi, dependencies, extension_type):
    platforms = {"windows": "win32", "win32": "win32", "darwin": "mac", "macos": "mac",
                 "mac": "mac", "linux": "linux"}
    for element in bi.iter(extension_type):
        name = element.get("name")
        common = defaultdict(list, name=name)
        if element.get("static"):
            common["static"] = element.get("static")
        overrides = {p: defaultdict(list, name=f"{name}.{p}") for p in ("win32", "mac", "linux")}
        for tag, key in (("SourceFile", "sources"), ("IncludeDir", "include-dirs"),
                         ("LibraryDir", "library-dirs")):
            for child in element.iter(tag):
                common[key].append(child.text)
        for tag, key in (("Library", "libraries"), ("Framework", "frameworks"),
                         ("CompileArgument", "extra-compile-args"), ("LinkArgument", "extra-link-args"),
                         ("Define", "define-macros")):
            for child in element.iter(tag):
                platform = "mac" if tag == "Framework" else platforms.get(child.get("platform"))
                overrides.get(platform, common)[key].append(child.text)
        common["include-modules"] = [*dependencies, "chimerax.core"]
        if element.get("usesNumpy"):
            common["include-modules"].append("numpy")
        common["library-modules"] = [*dependencies, "chimerax.core"]
        yield common
        for override in overrides.values():
            if len(override) > 1:
                yield override


def _extract_selectors(bi) -> list[dict[str, str]]:
    selectors = []
    classifiers_block = list(bi.iter("Classifiers"))
    if classifiers_block:
        classifiers_block = classifiers_block[0]
        for e in list(classifiers_block.iter("ChimeraXClassifier")):
            classifier = BundleBuilder._get_element_text(e)
            if classifier.startswith("Selector") or classifier.startswith(
                "ChimeraX :: Selector"
            ):
                if classifier.startswith("ChimeraX :: Selector"):
                    classifier = classifier.replace("ChimeraX :: Selector", "Selector")
                data = classifier.split("::")
                selector_dict = {}
                selector_dict["name"] = data[1].strip().rstrip()
                selector_dict["description"] = data[2].strip().rstrip()
                if len(data) > 3:
                    selector_dict["display"] = data[3].strip().rstrip()
                selectors.append(selector_dict)
    return selectors

def _extract_initializations(bi) -> dict[str, list[str]]:
    initializations = defaultdict(list)
    initializations_block = list(bi.iter("Initializations"))
    if initializations_block:
        initializations_block = initializations_block[0]
        for e in list(initializations_block.iter("InitAfter")):
            initializations[e.get("type")].append(e.get("bundle"))
    return initializations

def xml_to_toml(
    bundle_info, dynamic_version=False, write: bool = False, quiet: bool = False
) -> Optional[str]:
    from lxml.etree import parse

    bundle = BundleBuilder(logger=log, bundle_xml=bundle_info)
    bi = parse(bundle_info).getroot()
    python_classifiers = bundle.python_classifiers
    license_classifier = _extract_license_from_classifiers(python_classifiers)
    if not license_classifier:
        raise ValueError("No license PythonClassifier found in input bundle XML file")
    development_status_classifier = _extract_development_status_from_classifiers(
        python_classifiers
    )
    # Now filter out all the classifiers that automatically get added to bundles since
    # we're just going to add them again in TOML bundle builder
    automatically_written_metadata = metadata_preamble.split("\n")
    automatically_written_platforms = pure_wheel_platforms.split("\n")
    extra_classifiers = []
    for classifier in python_classifiers:
        if not (
            classifier in automatically_written_metadata
            or classifier in automatically_written_platforms
        ):
            extra_classifiers.append(classifier)
    if development_status_classifier:
        extra_classifiers.append(development_status_classifier)

    dependencies, build_dependencies, build_dependencies_as_module_names = (
        _hack_build_deps_out_of_dependency_list(bi)
    )

    if any(e.get("usesNumpy") for e in bi.iter("CModule", "CLibrary")):
        reqs = importlib.metadata.requires("ChimeraX-BundleBuilder")
        if reqs:
            for dep in reqs:
                if dep.startswith("numpy"):
                    build_dependencies.append(dep.replace(" ", ""))
                    break

    # Set the build backend to require this version of bundle builder or greater.
    # Bundle builder will pull in the appropriate version of setuptools when
    # it is installed.

    if build_dependencies:
        toml = (
            """[build-system]\nrequires = [\n  "ChimeraX-BundleBuilder>=%s",\n  "%s",\n]\n"""
            % (
                __version__,
                '",\n  "'.join(build_dependencies),
            )
        )
    else:
        toml = (
            """[build-system]\nrequires = [\n  "ChimeraX-BundleBuilder>=%s",\n]\n"""
            % __version__
        )
    toml += """build-backend = "chimerax.bundle_builder.cx_pep517"\n\n"""
    toml += """[project]\nname = "%s"\n""" % bundle.name
    if not dynamic_version:
        toml += 'version = "%s"\n' % bundle.version
    toml += 'license = { text = "%s" }\n' % license_classifier
    toml += 'authors = [{ name = "%s", email = "%s" }]\n' % (
        bundle.author,
        bundle.email,
    )
    toml += 'description = "%s"\n' % bundle.synopsis
    if not dependencies:
        pass
    elif len(dependencies) == 1:
        toml += 'dependencies = ["%s"]\n' % dependencies[0]
    else:
        toml += 'dependencies = [\n  "%s",\n]\n' % '",\n  "'.join(dependencies)
    toml += 'dynamic = ["classifiers", "requires-python"'
    if dynamic_version:
        toml += ', "version"'
    toml += "]\n\n"

    toml += "[project.readme]\n"
    toml += 'content-type = "text"\n'
    toml += 'text = """%s"""\n\n' % bundle.description

    toml += "[project.urls]\n"
    toml += 'Home = "%s"\n\n' % bundle.url

    if dynamic_version:
        toml += (
            """[tool.setuptools.dynamic]\nversion = { attr = "src.__version__" }\n\n"""
        )
    toml += (
        """[tool.chimerax]\nmin-session-version = %i\nmax-session-version = %i\n"""
        % (int(bundle.min_session), int(bundle.max_session))
    )
    if bundle.supersedes:
        toml += """supersedes = "%s"\n""" % bundle.supersedes
    if bundle.package:
        pkg = bundle.package
        bundle_base_name, module_name, dist_info_name = (
            BundleBuilderTOML.format_module_name(bundle.name)
        )
        if module_name != pkg:
            toml += """module-name-override = "%s"\n""" % bundle.package.replace(
                "chimerax.", ""
            )
    if bundle.limited_api:
        toml += """limited-api = "%s"\n""" % bundle.limited_api
    # We never write pure python in TOML bundle builder because you can tell whether
    # or not it's pure pyuthon by the presence of CModules, CLibraries, and/or executables
    if bundle.custom_init:
        toml += """custom-init = %s\n""" % bundle.custom_init
    if bundle.categories:
        toml += """categories = [\"%s\"]\n""" % '", "'.join(bundle.categories)
    if extra_classifiers:
        if len(extra_classifiers) == 1:
            toml += """classifiers = ["%s"]\n""" % extra_classifiers[0]
        else:
            toml += "classifiers = [\n"
            for classifier in extra_classifiers:
                toml += '    "%s",\n' % classifier
            toml += "]\n"
    toml += "\n"

    initializations = _extract_initializations(bi)
    if initializations:
        for key, val in initializations.items():
            toml += "[tool.chimerax.initializations.%s]\n" % key
            toml += "bundles = [\n"
            for bundle in val:
                toml += '  "%s",\n' % bundle
            toml += "]\n"
        toml += "\n"

    datafiles = _extract_data_files(bi)
    if datafiles:
        toml += "[tool.chimerax.package-data]\n"
        for path, files in datafiles.items():
            if path == "src":
                toml += '"%s/" = [\n' % path
            else:
                toml += '"%s" = [\n' % path
            for file in files:
                toml += '  "%s",\n' % file
            toml += "]\n"
        toml += "\n"

    extrafiles = _extract_extra_files(bi)
    if extrafiles:
        toml += "[tool.chimerax.extra-files]\n"
        for path, files in extrafiles.items():
            toml += '"%s" = [\n' % path
            for file in files:
                toml += '  "%s",\n' % file
            toml += "]\n"
        toml += "\n"

    tools = _command_or_tool_classifiers(bi, "Tool")
    for tool in tools:
        if len(tool["name"].split(" ")) > 1 or '/' in tool["name"]:
            toml += '[tool.chimerax.tool."%s"]\n' % tool["name"]
        else:
            toml += "[tool.chimerax.tool.%s]\n" % tool["name"]
        for key, value in tool.items():
            if key == "name":
                continue
            else:
                toml += '%s = "%s"\n' % (key, value)
        toml += "\n"

    commands = _command_or_tool_classifiers(bi, "Command")
    for command in commands:
        if len(command["name"].split(" ")) > 1 or command["name"].startswith("~"):
            toml += '[tool.chimerax.command."%s"]\n' % command["name"]
        else:
            toml += "[tool.chimerax.command.%s]\n" % command["name"]
        for key, value in command.items():
            if key == "name":
                continue
            else:
                if '"' in value:
                    toml += '%s = \'%s\'\n' % (key, value)
                else:
                    toml += '%s = "%s"\n' % (key, value)
        toml += "\n"

    managers = _registrations(bi, "Managers")
    for manager in managers:
        toml += '[tool.chimerax.manager."%s"]\n' % manager["name"]
        for key, value in manager.items():
            if key == "manager" or key == "name":
                continue
            if key == 'guiOnly':
                toml += "gui-only = %s\n" % value
            else:
                if value in ["true", "false"]:
                    toml += "%s = %s\n" % (key.replace("_", "-"), value)
                else:
                    toml += '%s = "%s"\n' % (key, value)
        toml += "\n"

    providers = _registrations(bi, "Providers")
    for provider in providers:
        toml += '[[tool.chimerax.provider."%s"]]\n' % provider["manager"]
        for key, value in provider.items():
            if key == "manager":
                continue
            else:
                if value in ["true", "false"]:
                    toml += "%s = %s\n" % (key.replace("_", "-"), value)
                else:
                    toml += '%s = "%s"\n' % (key.replace("_", "-"), value.encode('unicode_escape').decode('ascii'))
        toml += "\n"

    for tag, section in (("CModule", "extension"), ("CLibrary", "library")):
        for target in _extract_c_extensions(bi, build_dependencies_as_module_names, tag):
            name = target.pop("name")
            toml += f"[tool.chimerax.{section}.{name}]\n"
            if tag == "CModule":
                if bundle.name == "ChimeraX-Arrays":
                    target["include-modules"].append("numpy")
                # XML builds can find local headers and libraries outside the TOML defaults.
                if not name.endswith((".win32", ".mac", ".linux")):
                    for key, path in (("include-dirs", "src/include"), ("library-dirs", "src/lib")):
                        if path not in target[key]:
                            target[key].append(path)
            for key, value in target.items():
                if value in ("true", "false"):
                    toml += "%s = %s\n" % (key.replace("_", "-"), value)
                else:
                    toml += "%s = [\n" % key
                    for val in value:
                        toml += '  "%s",\n' % val
                    toml += "]\n"
            toml += "\n"

    selectors = _extract_selectors(bi)
    for selector in selectors:
        if len(selector["name"].split(" ")) > 1 or bundle.name == "ChimeraX-Atomic":
            toml += '[tool.chimerax.selector."%s"]\n' % selector["name"]
        else:
            toml += "[tool.chimerax.selector.%s]\n" % selector["name"]
        for key, value in selector.items():
            if key == "name":
                continue
            else:
                if value in ["true", "false"]:
                    toml += "%s = %s\n" % (key.replace("_", "-"), value)
                else:
                    toml += '%s = "%s"\n' % (key.replace("_", "-"), value)
        toml += "\n"

    if not quiet:
        if dynamic_version:
            print(
                "\nYou enabled dynamic versioning; you must add the following to your top level __init__.py:"
            )
            print('__version__ = "%s"' % bundle.version)
            print("This must be the first uncommented line in the file.\n")

        print(toml)
    return toml
