# === UCSF ChimeraX Copyright ===
# Copyright 2016 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  For details see:
# https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html
# This notice must be embedded in or attached to all copies,
# including partial copies, of the software or any revisions
# or derivations thereof.
# === UCSF ChimeraX Copyright ===

# -----------------------------------------------------------------------------
# Read 3d array data from a HDF5 file using h5py.
# The entire directory tree in the HDF5 file is searched for all 3D numeric arrays.
#
class HDFData:

    def __init__(self, path):

        self.path = path

        import os.path
        self.name = os.path.basename(path)
    
        import hdf5plugin  # Register HDF5 compression filter plugins.
        import h5py
        with h5py.File(path, 'r') as f:
            arrays = self.find_arrays(f)
            if len(arrays) == 0:
                raise SyntaxError('HDF5 file %s contains no 3d arrays' % path)

            imlist = [HDFImage(a) for a in arrays]
            imlist.sort(key = lambda i: i.name)
            self.images = imlist

    # --------------------------------------------------------------------------
    # Return list of 3-d arrays under parent.
    #
    def find_arrays(self, parent, arrays = None):

        if arrays is None:
            arrays = []

        garrays = []
        groups = []
        import h5py
        for node in parent.values():
            if isinstance(node, h5py.Dataset):
                dims = len(node.shape)
                if dims == 3:
                    garrays.append(node)
            elif isinstance(node, h5py.Group):
                groups.append(node)

        if garrays:
            arrays.extend(garrays)

        for g in groups:
            self.find_arrays(g, arrays = arrays)

        return arrays

    # --------------------------------------------------------------------------
    # Reads a submatrix returning 3D NumPy matrix with zyx index order.
    # array_path can be a HDF5 path to a 3d array or a list of paths to
    # a stack of 2d arrays.
    #
    def read_matrix(self, ijk_origin, ijk_size, ijk_step,
                    array_path, array, progress):

        import hdf5plugin  # Register HDF5 compression filter plugins.
        import h5py
        with h5py.File(self.path, 'r') as f:
            if progress:
                progress.close_on_cancel(f)
            a = f[array_path]
            from ..cmap import copy_hdf5_array
            copy_hdf5_array(a, ijk_origin, ijk_size, ijk_step, array, progress)
            if progress:
                progress.done()

        return array

    # --------------------------------------------------------------------------
    #
    def find_attribute(self, attribute_name):
        '''Used for finding segmentation attributes.'''
        values = []
        import posixpath
        import hdf5plugin  # Register HDF5 compression filter plugins.
        import h5py
        from ..cmap.cmap_format import _walk_nodes
        with h5py.File(self.path, 'r') as f:
            for node in _walk_nodes(f):
                if isinstance(node, h5py.Dataset) and posixpath.basename(node.name) == attribute_name:
                    values.append((node.name, node[()]))
                elif isinstance(node, h5py.Group) and attribute_name in node.attrs:
                    a = node.attrs[attribute_name]
                    values.append(('%s/%s' % (node.name.rstrip('/'), attribute_name), a))
        if len(values) > 1:
            paths = ','.join(path for path,value in values[:5])
            if len(paths) > 5:
                paths += '...'
            raise LookupError('HDFGrid.find_attribute(): More than one'
                              ' attribute with name "%s" in file %s (%s)'
                              % (attribute_name, self.path, paths))
        value = values[0][1] if len(values) == 1 else None
        return value

# -----------------------------------------------------------------------------
#
class HDFImage:

    def __init__(self, array):

        # TODO: Handle error when group has only subsample arrays
        self.array_path = array.name
        import posixpath
        self.name = posixpath.basename(self.array_path)
        self.size = tuple(reversed(array.shape))
        self.value_type = array.dtype
