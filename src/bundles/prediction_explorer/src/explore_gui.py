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

# -----------------------------------------------------------------------------
#
from chimerax.core.tools import ToolInstance
class PredictionExplorer(ToolInstance):

    name = 'OpenFold MSAs and Templates'
    help = 'help:user/tools/prediction_explorer.html'

    def __init__(self, session, tool_name):
        
        ToolInstance.__init__(self, session, tool_name)

        from chimerax.ui import MainToolWindow
        tw = MainToolWindow(self)
        tw.title = self.name
        self.tool_window = tw
        parent = tw.ui_area

        from chimerax.ui.widgets import vertical_layout
        layout = vertical_layout(parent, margins = (5,0,5,0))
        
        # Make menu to choose molecules to predict
        sm = self._create_molecule_menu(parent)
        layout.addWidget(sm)

        from chimerax.ui.widgets import EntriesRow
        br = EntriesRow(parent, 'Show',
                        ('MSA', self._show_msa),
#                        ('MSA taxonomy', self._show_msa_taxonomy),
                        ('Templates', self._show_templates),
                        ('PAE', self._show_pae),
                        '  Color by',
                        ('Conservation', self._color_by_conservation),
                        ('pLDDT', self._color_by_plddt))
        layout.addWidget(br.frame)
        
        layout.addStretch(1)    # Extra space at end

        tw.manage(placement='side')

    # ---------------------------------------------------------------------------
    #
    @classmethod
    def get_singleton(cls, session, create=True):
        from chimerax.core import tools
        return tools.get_singleton(session, cls, cls.name, create=create)

    # ---------------------------------------------------------------------------
    #
    def _create_molecule_menu(self, parent):
        from Qt.QtWidgets import QFrame, QLabel, QPushButton, QMenu
        f = QFrame(parent)
        from chimerax.ui.widgets import horizontal_layout
        layout = horizontal_layout(f, margins = (2,0,0,0), spacing = 5)

        ml = QLabel('OpenFold predicted structure')
        layout.addWidget(ml)

        self._menu_button = mb = QPushButton(f)
        self._menu_data = {}	# Maps menu text to Chain, Structure or other associated menu entry data.
        layout.addWidget(mb)
        mb.pressed.connect(self._update_molecule_menu)
        self._mol_menu = m = QMenu(mb)
        mb.setMenu(m)
        m.triggered.connect(self._menu_selection_cb)
        entries = self._update_molecule_menu()
        if entries:
            mb.setText(entries[0][0])

        layout.addStretch(1)	# Extra space at end
        return f

    # ---------------------------------------------------------------------------
    #
    def _update_molecule_menu(self):
        m = self._mol_menu
        m.clear()
        entries = self._menu_entries()
        for menu_text, data in entries:
            m.addAction(menu_text)
        self._menu_data = dict(entries)
        menu_text = self._menu_button.text()
        if menu_text not in self._menu_data:
            self._menu_button.setText(entries[0][0] if entries else '')
        return entries

    # ---------------------------------------------------------------------------
    #
    def _menu_entries(self):
        from chimerax.atomic import all_atomic_structures
        slist = all_atomic_structures(self.session)
        values = []
        for s in slist:
            from .msas import _is_openfold_model
            if _is_openfold_model(s):
                values.extend(_chain_descriptions(s))
        return values

    # ---------------------------------------------------------------------------
    #
    def _menu_selection_cb(self, action):
        text = action.text()
        self._menu_button.setText(text)

    # ---------------------------------------------------------------------------
    #
    def _menu_chain(self):
        menu_text = self._menu_button.text()
        chain = self._menu_data.get(menu_text)
        if chain.structure is None:
            chain = None
        return chain

    # ---------------------------------------------------------------------------
    #
    def _show_msa(self):
        chain = self._menu_chain()
        if chain:
            from chimerax.core.commands import run
            run(self.session, f'msa {chain.atomspec}')

    # ---------------------------------------------------------------------------
    #
    def _show_msa_taxonomy(self):
        chain = self._menu_chain()
        if chain:
            from chimerax.core.commands import run
            run(self.session, f'msa taxonomy {chain.atomspec} showTree true')

    # ---------------------------------------------------------------------------
    #
    def _show_templates(self):
        chain = self._menu_chain()
        if chain:
            from .msas import _open_openfold_templates
            models, pdb_chain_ids = _open_openfold_templates(chain)
            self.session.logger.info(f'Aligned {len(models)} template models {", ".join(pdb_chain_ids)} to {chain}')

    # ---------------------------------------------------------------------------
    #
    def _show_pae(self):
        chain = self._menu_chain()
        if chain is None:
            return
        
        structure = chain.structure
        cif_path = structure.filename
        from chimerax.alphafold.pae import _matching_pae_file
        pae_path = _matching_pae_file(cif_path)
        if pae_path is None:
            from chimerax.core.errors import UserError
            raise UserError(f'Could not find PAE file for "{cif_path}".')
        from chimerax.core.commands import quote_path_if_necessary, run
        cmd = f'alphafold pae {structure.atomspec} file {quote_path_if_necessary(pae_path)}'
        run(self.session, cmd)

    # ---------------------------------------------------------------------------
    #
    def _color_by_conservation(self):
        chain = self._menu_chain()
        if chain:
            if len([r for r in chain.existing_residues if hasattr(r, 'seq_identity')]) == 0:
                from .msas import _read_msa_alignment
                _read_msa_alignment(chain)
            cmd = f'color byattribute r:seq_identity {chain.atomspec} palette 50,white:100,red'
            from chimerax.core.commands import run
            run(self.session, cmd)

    # ---------------------------------------------------------------------------
    #
    def _color_by_plddt(self):
        chain = self._menu_chain()
        if chain:
            cmd = f'color bfactor {chain.atomspec} palette alphafold'
            from chimerax.core.commands import run
            run(self.session, cmd)

# -----------------------------------------------------------------------------
#
def _short_openfold_name(structure):
    from os.path import basename, splitext
    file_name = basename(structure.filename)
    # 8rf4_seed_42_sample_1_model.cif -> 8rf4
    file_no_suffix = splitext(file_name)[0]
    first_part = file_no_suffix.split('_', maxsplit=1)[0]
    return first_part

# -----------------------------------------------------------------------------
#
def _chain_description(chain):
    desc = chain.description
    if desc in ('', '.', None):
        desc = _short_openfold_name(chain.structure)
        return desc
    from chimerax.pdb import process_chem_name
    chain_desc = process_chem_name(desc)
    return chain_desc

# -----------------------------------------------------------------------------
#
def _chain_descriptions(structure):
    values = []
    from chimerax.atomic import Residue
    polymers = [c for c in structure.chains if c.polymer_type != Residue.PT_NONE]
    for c in sorted(polymers, key = lambda c: c.chain_id):
        spec = f'{structure.atomspec}/{c.chain_id}'
        desc = _chain_description(c)
        menu_text = f'{spec} {desc}' if desc else spec
        values.append((menu_text, c))
    return values

# -----------------------------------------------------------------------------
#
def prediction_explorer_panel(session, create = False):
    return PredictionExplorer.get_singleton(session, create=create)
  
# -----------------------------------------------------------------------------
#
def show_prediction_explorer_panel(session):
    return prediction_explorer_panel(session, create = True)
