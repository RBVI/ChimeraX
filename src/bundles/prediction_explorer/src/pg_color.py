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

# Color profile grids using deep mutational scan scores
def color_profile_grid(pg_tool, score_values, colormap, min_freq = None):
    pgc = pg_tool.grid_canvas
    num_seqs = len(pgc.alignment.seqs)
    rnums = score_values.residue_numbers()
    r2v = {rnum:{to_aa:value for from_aa,to_aa,value in values}
           for rnum, values in score_values.values_by_residue_number.items()}
    nrows = len(pgc.cell_rects)
    from Qt.QtGui import QColor, QBrush
    black = QColor(0,0,0)
    for displayed_row, to_aa in enumerate(pgc.existing_row_labels):
        r, rects = pgc.cell_rects[displayed_row]
        for c,rect in enumerate(rects):
            color_cell = True
            rc,gc,bc = 255,255,255
            if min_freq is not None:
                nseq = pgc.grid_data[r,c]
                if nseq < min_freq*num_seqs:
                    color_cell = False
                    rc,gc,bc = 200,200,200
            #rnum = rnums[c]
            if color_cell:
                rnum = c+1
                if rnum in r2v:
                    scores = r2v[rnum]
                    value = scores.get(to_aa)
                    if value is not None:
                        rc,gc,bc,ac = colormap.interpolated_rgba8([value])[0]
            bg_color = QColor(rc,gc,bc)
            rect.setBrush(QBrush(bg_color))
            if (displayed_row,c) in pgc.cell_text_infos:
                cell_text = pgc.cell_text_infos[(displayed_row,c)][0]
                cell_text.setBrush(black)

def msa_pgcolor(session, score_name, pg_id = None, mutation_set = None, colormap = None, min_frequency = None):
    from chimerax.mutation_scores.ms_data import mutation_scores, mutation_all_scores
    if mutation_set is None:
        msets = mutation_all_scores(session)
        if len(msets) == 0:
            from chimerax.core.errors import UserError
            raise UserError('No mutation score data is opened')
        mset = None
        for ms in msets:
            if score_name in ms.score_names():
                mset = ms
                break
        if mset is None:
            from chimerax.core.errors import UserError
            raise UserError(f'No mutation set has score name {score_name}')
    else:
        mset = mutation_scores(session, mutation_set)

    score_values = mset.score_values(score_name)

    if colormap is None:
        mean, sd = score_values.synonymous_mean_and_sdev()
        values = (mean-2*sd, mean-sd, mean+sd, mean+2*sd)
        green, white, red = (0,1,0,1), (1,1,1,1), (1,0,0,1)
        colors = (green, white, white, red)
        from chimerax.core.colors import Colormap
        colormap = Colormap(values, colors)

    from chimerax.profile_grids.tool import ProfileGridsTool
    pgrids = [tool for tool in session.tools if isinstance(tool, ProfileGridsTool)]
    if pg_id:
        pgrids = [tool for tool in pgrids if tool.alignment.ident == pg_id]
    if len(pgrids) != 1:
        from chimerax.core.errors import UserError
        raise UserError(f'Found {len(pgrids)} profile grids, require exactly 1')
    pgrid = pgrids[0]

    color_profile_grid(pgrid, score_values, colormap, min_freq = min_frequency)

def register_msa_pgcolor_command(logger):
    from chimerax.core.commands import CmdDesc, register, StringArg, ColormapArg, FloatArg
    from chimerax.atomic import ChainArg
    desc = CmdDesc(
        required = [('score_name', StringArg)],
        keyword = [('pg_id', StringArg),
                   ('mutation_set', StringArg),
                   ('colormap', ColormapArg),
                   ('min_frequency', FloatArg)],
        synopsis = 'Color a profile grid using mutation scores'
    )
    register('msa pgcolor', desc, msa_pgcolor, logger=logger)
