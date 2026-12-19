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

def compute_volume(structure, atoms, frame_nums, *, cutoff=None, grid_spacing=0.5,
        volume_name="trajectory occupancy", radii_treatment=OCC_AT_POINTS, status=None):

    grid_data = {}
    inside_deltas = {}
    include = {}
    sp2 = grid_spacing * grid_spacing
    holding_steady = getattr(structure, 'md_steady_atoms', None)
    if holding_steady:
        from chimerax.std_commands.coordset import steady_transform
        inverse = steady_transform(structure, structure.active_coordset_id).inverse()
    with structure.suppress_coordset_change_notifications():
        for fn in frame_nums:
            if status:
                status("Processing frame %d" % fn)
            structure.active_coordset_id = fn
            vol_atoms = atoms
            pts = atoms.coords
            if holding_steady:
                if cutoff is not None:
                    steady_points = structure.md_steady_atoms.coords
                    from chimerax.geometry import find_close_points
                    close_indices = find_close_points(steady_points, pts, cutoff)[1]
                    pts = pts[close_indices]
                    vol_atoms = atoms[close_indices]
                xf = steady_transform(structure, fn)
                xf.transform_points(pts, in_place=True)
                inverse.transform_points(pts, in_place=True)
            from numpy import array, concatenate, floor, zeros, transpose
            if radii_treatment != OCC_AT_POINTS:
                pt_arrays = [pts]
                for pt, radius in zip(pts, vol_atoms.radii):
                    if radius not in inside_deltas:
                        mul = 1
                        deltas = []
                        rad2 = radius * radius
                        while mul * grid_spacing <= radius:
                            for dx in range(-mul, mul+1):
                                for dy in range(-mul, mul+1):
                                    for dz in range(-mul, mul+1):
                                        if radii_treatment == OCC_AT_UNIFORM and min(dx, dy, dz) > -mul \
                                        and max(dx, dy, dx) < mul:
                                            continue
                                        key = tuple(sorted([abs(dx), abs(dy), abs(dz)]))
                                        if key not in include.setdefault(radius, {}):
                                            include[radius][key] = (dx*dx + dy*dy + dz*dz) * sp2 <= rad2
                                        if include[radius][key]:
                                            deltas.append([d * grid_spacing for d in (dx, dy, dz)])
                            mul += 1
                        inside_deltas[radius] = array(deltas)
                    if inside_deltas[radius].size > 0:
                        pt_arrays.append(pt + inside_deltas[radius])
                pts = concatenate(pt_arrays)
            # add a half-voxel since volume positions are considered to be at the center of their voxel
            pts = floor(pts/grid_spacing + 0.5).astype(int)
            for pt in pts:
                center = tuple(pt)
                grid_data[center] = grid_data.get(center, 0) + 1

        # generate volume
        if status:
            status("Generating volume")
        axis_data = list(zip(*tuple(grid_data.keys())))
        min_xyz = [min(ad) for ad in axis_data]
        max_xyz = [max(ad) for ad in axis_data]
        # allow for zero-padding on both ends
        dims = [max_xyz[axis] - min_xyz[axis] + 3 for axis in range(3)]
        volume = zeros(dims, int)
        for index, val in grid_data.items():
            adj_index = tuple([index[i] - min_xyz[i] + 1 for i in range(3)])
            volume[adj_index] = val
        from chimerax.map_data import ArrayGridData
        gd = ArrayGridData(volume.transpose(),
            # the "cushion of zeros" means d-1...
            [(d-1) * grid_spacing for d in min_xyz],
            [grid_spacing] * 3)

        # show volume
        if status:
            status("Showing volume")

        from chimerax.map import volume_from_grid_data
        v = volume_from_grid_data(gd, structure.session)
        v.name = volume_name
        v.position = structure.position
        if status:
            status("Volume shown; can be saved from File menu")
