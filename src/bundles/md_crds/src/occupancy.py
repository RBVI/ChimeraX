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

from .cmd import OCC_AT_POINTS, OCC_AT_UNIFORM, OCC_AT_WEIGHTED

def compute_volume(structure, atoms, frame_nums, *, cutoff=None, grid_spacing=0.1,
        volume_name="trajectory occupancy", radii_treatment=OCC_AT_POINTS, status=None):
    with structure.suppress_coordset_change_notifications():
        for fn in frame_nums:
            if status:
                status("Processing frame %d" % fn)
            structure.active_coordset_id = fn
            pts = atoms.coords
            if getattr(structure, 'md_steady_atoms', None):
                if cutoff is not None:
                    steady_points = structure.md_steady_atoms.coords
                    from chimerax.geometry import find_close_points
                    close_indices = find_close_points(steady_points, pts, cutoff)[1]
                    pts = pts[close_indices]
                    #TODO: refactor std_commands so that transforms can be obtained
    raise NotImplementedError("Occupancy calculation not completely implemented")
