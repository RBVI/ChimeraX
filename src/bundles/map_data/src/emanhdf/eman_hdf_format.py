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
# Read 3-d array data from an EMAN HDF5 file using h5py.
#
# Example EMAN micrograph micrograph_616003.hdf file layout.
# Command: h5dump -A micrograph_616003.hdf 
#
# /MDF (group)
#  /images (group)
#    image_id_max 0 (attribute)
#    /0
#      EMAN.HostEndian "little" (attribute)
#      EMAN.ImageEndian "big"
#      EMAN.apix_x 1  ("EMAN." is part of attribute name).
#      EMAN.apix_y 1
#      EMAN.apix_z 1
#      EMAN.is_complex 0
#      EMAN.is_complex_ri 1
#      EMAN.is_complex_x 0
#      EMAN.maximum 0.315815
#      EMAN.mean 0.189981
#      EMAN.mean_nonzero 0.189981
#      EMAN.minimum -0.704721
#      EMAN.nx 2916
#      EMAN.ny 4374
#      EMAN.nz 1
#      EMAN.sigma 0.0325618
#      EMAN.sigma_nonzero 0.0325618
#      EMAN.square_sum 473871
#      EMAN.xform.align3d
#        matrix elements named "00", "01", "02", "03", "10", "11", "12", "13"
#                               "20", "21", "22", "23"
#      image (2d array of floats (2916,4374)) (dataset)
#
class EMAN_HDF_Data:

    def __init__(self, path):

        self.path = path

        import os.path
        self.name = os.path.basename(path)

        import hdf5plugin  # Register HDF5 compression filter plugins.
        import h5py
        with h5py.File(path, 'r') as f:
            arrays = self.find_arrays(f)
            # if len(arrays) == 0:
            #     raise SyntaxError('EMAN HDF5 file %s contains no arrays\n' % path
            #                       + 'Perhaps this is not an EMAN HDF5 file.\n'
            #                       + 'Try command "open file-path format cmap" to open generic HDF5 data')

            self.images = [EMAN_HDF_Image(a) for a in arrays]

    # --------------------------------------------------------------------------
    # Return list of arrays.
    #
    def find_arrays(self, parent):

        try:
            i = parent['MDF/images']
        except KeyError:
            return []

        arrays = []
        import h5py
        if not isinstance(i, h5py.Group):
            return []
        for g in i.values():
            if isinstance(g, h5py.Group) and 'image' in g:
                a = g['image']
                if isinstance(a, h5py.Dataset) and len(a.shape) in (2,3):
                    arrays.append(a)

        return arrays

    # --------------------------------------------------------------------------
    # Reads a submatrix returning 3D NumPy matrix with zyx index order.
    # array_path can be a HDF5 path to a 3d array or a list of paths to
    # a stack of 2d arrays.
    #
    def read_matrix(self, ijk_origin, ijk_size, ijk_step,
                    array_path, array, progress):

        i0,j0,k0 = ijk_origin
        isz,jsz,ksz = ijk_size
        istep,jstep,kstep = ijk_step
        import hdf5plugin  # Register HDF5 compression filter plugins.
        import h5py
        with h5py.File(self.path, 'r') as f:
            if progress:
                progress.close_on_cancel(f)
            a = f[array_path]
            for k in range(k0,k0+ksz,kstep):
                if len(a.shape) == 3:
                    plane = a[k,j0:j0+jsz:jstep,i0:i0+isz:istep]
                else:
                    plane = a[j0:j0+jsz:jstep,i0:i0+isz:istep]  # 2d array
                array[(k-k0)//kstep,:,:] = plane
                if progress:
                    progress.plane((k-k0)//kstep)
        return array

# -----------------------------------------------------------------------------
#
class EMAN_HDF_Image:

    def __init__(self, array):

        self.array_path = array.name
        self.size = tuple(reversed(array.shape))
        if len(self.size) == 2:
            self.size += (1,)   # Add third dimension to 2d plane.

        g = array.parent.attrs
        self.value_type = array.dtype

        import numpy
        eman_step = ('EMAN.apix_x', 'EMAN.apix_y', 'EMAN.apix_z')
        if eman_step[0] in g and eman_step[1] in g and eman_step[2] in g:
            self.step = tuple(float(numpy.asarray(g[n]).flat[0]) for n in eman_step)
        else:
            self.step = (1.0, 1.0, 1.0)

        self.origin = (0,0,0)
        eman_align3d = 'EMAN.xform.align3d'
        if eman_align3d in g:
            a = g[eman_align3d]
            t = None
            if isinstance(a, numpy.ndarray) and a.ndim > 0 and len(a) == 1:
                t = a[0]
            elif getattr(a, 'dtype', None) is not None and a.dtype.names:
                t = a
            if t is not None:
                tf = [[float(t['%d%d' % (r,c)]) for c in (0,1,2,3)]
                      for r in (0,1,2)]
                self.origin = [tf[i][3]*self.step[i] for i in (0,1,2)]
