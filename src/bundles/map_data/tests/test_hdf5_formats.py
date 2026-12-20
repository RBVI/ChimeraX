import os
import warnings

import h5py
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CELL15_CMAP = os.path.join(REPO_ROOT, "testdata", "cell15_timeseries.cmap")


def _make_array_grid(data, **kwargs):
    from chimerax.map_data import ArrayGridData
    return ArrayGridData(data, **kwargs)


def test_read_existing_pytables_cmap():
    from chimerax.map_data.cmap import open as open_cmap

    grids = open_cmap(CELL15_CMAP)
    assert len(grids) == 25
    g0 = grids[0]
    assert g0.size == (51, 101, 21)
    assert g0.value_type == np.dtype("int16")
    assert np.allclose(g0.origin, (15.0, 30.0, 15.0))
    assert np.allclose(g0.step, (0.1, 0.1, 0.25))
    assert g0.name == "0000"
    assert g0.series_index == 0
    assert grids[-1].series_index == 24
    m = g0.full_matrix()
    assert m.shape == (21, 101, 51)
    assert m.dtype == np.dtype("int16")
    assert m.max() > m.min()


@pytest.mark.parametrize("compress,method,shuffle", [
    (False, "blosc:lz4", True),
    (True, "zlib", True),
    (True, "zlib", False),
    (True, "bzip2", True),
    (True, "blosc", True),
    (True, "blosc:blosclz", True),
    (True, "blosc:lz4", True),
    (True, "blosc:lz4", False),
    (True, "blosc:lz4hc", True),
    (True, "blosc:snappy", True),
    (True, "blosc:zlib", True),
    (True, "blosc:zstd", True),
])
def test_cmap_write_and_read_roundtrip(test_production_session, tmp_path, compress, method, shuffle):
    from chimerax.map_data.cmap import open as open_cmap, save as save_cmap

    arr = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    grid = _make_array_grid(
        arr,
        origin=(1.5, -2.5, 3.0),
        step=(0.5, 0.75, 1.25),
        name="sample_vol",
    )
    out = str(tmp_path / f"vol_{method.replace(':', '_')}.cmap")
    save_cmap(
        grid,
        out,
        options={
            "compress": compress,
            "compress_method": method,
            "compress_level": 4,
            "compress_shuffle": shuffle,
        },
    )

    grids = open_cmap(out)
    assert len(grids) == 1
    g = grids[0]
    assert g.size == (12, 10, 8)
    assert g.value_type == np.float32
    assert np.allclose(g.origin, (1.5, -2.5, 3.0))
    assert np.allclose(g.step, (0.5, 0.75, 1.25))
    assert np.array_equal(g.full_matrix(), arr)


def test_cmap_lzo_fallback_and_invalid_method(test_production_session, tmp_path):
    from chimerax.map_data.cmap import open as open_cmap, save as save_cmap

    arr = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    grid = _make_array_grid(arr, name="lzo_test")
    out = str(tmp_path / "lzo.cmap")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_cmap(grid, out, options={"compress": True, "compress_method": "lzo"})
    assert any("lzo" in str(w.message) for w in caught)
    assert np.array_equal(open_cmap(out)[0].full_matrix(), arr)

    bad = str(tmp_path / "bad.cmap")
    with pytest.raises(ValueError, match="Unsupported HDF5 compression method"):
        save_cmap(grid, bad, options={"compress": True, "compress_method": "bogus"})


def test_cmap_metadata_subsamples_chunks_and_append(test_production_session, tmp_path):
    from chimerax.geometry import Places, rotation
    from chimerax.map_data.cmap import open as open_cmap, save as save_cmap

    arr1 = np.arange(16 * 12 * 10, dtype=np.uint16).reshape(16, 12, 10)
    rot = rotation((0, 0, 1), 30.0)
    rot_tuple = tuple(tuple(row) for row in rot.matrix[:, :3])
    syms = Places(place_array=np.array([
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0]],
    ], dtype=np.float64))

    g1 = _make_array_grid(
        arr1,
        origin=(1.0, 2.0, 3.0),
        step=(0.5, 0.5, 0.5),
        cell_angles=(80.0, 90.0, 100.0),
        rotation=rot_tuple,
        symmetries=syms,
        name="frame_a",
    )
    g1.rgba = (0.25, 0.5, 0.75, 1.0)
    g1.time = 7
    g1.channel = 2

    out = str(tmp_path / "multi.cmap")
    save_cmap(
        g1,
        out,
        options={
            "chunk_shapes": ["zyx", "xyz"],
            "chunk_size": 256,
            "subsamples": [(2, 2, 2)],
            "min_subsample_elements": 10**9,
            "compress": True,
            "compress_method": "blosc:lz4",
        },
    )

    arr2 = (arr1 + 5).astype(np.uint16)
    g2 = _make_array_grid(arr2, name="frame_b")
    save_cmap(g2, out, options={"append": True})

    grids = open_cmap(out)
    assert len(grids) == 2
    by_name = {g.name: g for g in grids}
    ra = by_name["frame_a"]
    rb = by_name["frame_b"]

    assert np.allclose(ra.cell_angles, (80.0, 90.0, 100.0))
    assert np.allclose(ra.rotation, rot_tuple, atol=1e-5)
    assert ra.symmetries is not None and len(ra.symmetries) == 2
    assert np.allclose(ra.rgba, (0.25, 0.5, 0.75, 1.0))
    assert ra.time == 7
    assert ra.channel == 2
    assert np.array_equal(ra.full_matrix(), arr1)
    assert np.array_equal(rb.full_matrix(), arr2)
    # Verify subsampled grid is present and matches [::2, ::2, ::2]
    from chimerax.map_data.subsample import SubsampledGrid
    assert isinstance(ra, SubsampledGrid)
    assert (2, 2, 2) in ra.available_subsamplings
    sub = ra.matrix(ijk_origin=(0, 0, 0), ijk_size=ra.size, ijk_step=(2, 2, 2))
    assert np.array_equal(sub, arr1[::2, ::2, ::2])


def test_copy_hdf5_array_blocked_all_axes(tmp_path):
    from chimerax.map_data.cmap.cmap_format import copy_hdf5_array

    arr = np.arange(12 * 10 * 8, dtype=np.float32).reshape(12, 10, 8)
    path = str(tmp_path / "chunks.h5")
    with h5py.File(path, "w") as f:
        ds0 = f.create_dataset("ax0", data=arr, chunks=(2, 10, 8))
        ds1 = f.create_dataset("ax1", data=arr, chunks=(12, 2, 8))
        ds2 = f.create_dataset("ax2", data=arr, chunks=(12, 10, 2))

        for ds in (ds0, ds1, ds2):
            out = np.empty_like(arr)
            copy_hdf5_array(ds, (0, 0, 0), (8, 10, 12), (1, 1, 1), out, block_size=64)
            assert np.array_equal(out, arr)

            # Subregion with non-unit step where size is not a multiple of step
            sub_expected = arr[1:12:2, 1:10:2, 1:8:2]
            out_sub = np.empty_like(sub_expected)
            copy_hdf5_array(ds, (1, 1, 1), (7, 9, 11), (2, 2, 2), out_sub, block_size=32)
            assert np.array_equal(out_sub, sub_expected)


def test_cmap_and_hdf_find_attribute(tmp_path):
    from chimerax.map_data.cmap import open as open_cmap
    from chimerax.map_data.hdf import open as open_hdf

    path = str(tmp_path / "attrs.h5")
    with h5py.File(path, "w") as f:
        f.attrs["root_tag"] = "top"
        g1 = f.create_group("g1")
        g1.attrs["unique_attr"] = np.array([1, 2, 3], dtype=np.int32)
        g1.attrs["dup_attr"] = 1
        g1.create_dataset("vol", data=np.zeros((4, 5, 6), dtype=np.float32))
        g1.create_dataset("seg_ids", data=np.array([10, 20], dtype=np.int32))
        g2 = f.create_group("g2")
        g2.attrs["dup_attr"] = 2

    for opener in (open_cmap, open_hdf):
        g = opener(path)[0]
        assert g.find_attribute("root_tag") == "top"
        assert np.array_equal(g.find_attribute("unique_attr"), np.array([1, 2, 3], dtype=np.int32))
        assert np.array_equal(g.find_attribute("seg_ids"), np.array([10, 20], dtype=np.int32))
        assert g.find_attribute("missing_attr") is None
        with pytest.raises(LookupError):
            g.find_attribute("dup_attr")


def test_read_eman_hdf5_3d_2d_and_fallback(tmp_path):
    from chimerax.map_data.emanhdf import open as open_eman

    # 3D EMAN file with apix and align3d compound transform
    arr3d = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    p3 = str(tmp_path / "eman3d.hdf")
    xform_dtype = np.dtype([(f"{r}{c}", np.float32) for r in range(3) for c in range(4)])
    xform = np.zeros(1, dtype=xform_dtype)
    xform[0]["00"] = xform[0]["11"] = xform[0]["22"] = 1.0
    xform[0]["03"] = 2.0
    xform[0]["13"] = -3.0
    xform[0]["23"] = 4.0
    with h5py.File(p3, "w") as f:
        g = f.create_group("MDF/images/0")
        g.attrs["EMAN.apix_x"] = np.array([1.5], dtype=np.float32)
        g.attrs["EMAN.apix_y"] = np.array([2.0], dtype=np.float32)
        g.attrs["EMAN.apix_z"] = np.array([2.5], dtype=np.float32)
        g.attrs["EMAN.xform.align3d"] = xform
        g.create_dataset("image", data=arr3d)

    grids = open_eman(p3)
    assert len(grids) == 1
    g = grids[0]
    assert g.size == (6, 5, 4)
    assert np.allclose(g.step, (1.5, 2.0, 2.5))
    assert np.allclose(g.origin, (3.0, -6.0, 10.0))
    assert np.array_equal(g.full_matrix(), arr3d)

    # 2D EMAN file (scalar apix attributes)
    arr2d = np.arange(5 * 7, dtype=np.float32).reshape(5, 7)
    p2 = str(tmp_path / "eman2d.hdf")
    with h5py.File(p2, "w") as f:
        g = f.create_group("MDF/images/0")
        g.attrs["EMAN.apix_x"] = np.float32(1.2)
        g.attrs["EMAN.apix_y"] = np.float32(1.2)
        g.attrs["EMAN.apix_z"] = np.float32(1.2)
        g.create_dataset("image", data=arr2d)

    grids2 = open_eman(p2)
    assert len(grids2) == 1
    assert grids2[0].size == (7, 5, 1)
    assert np.array_equal(grids2[0].full_matrix(), arr2d.reshape(1, 5, 7))

    # Non-EMAN HDF5 file falls back to generic HDF reader
    pgen = str(tmp_path / "generic.h5")
    with h5py.File(pgen, "w") as f:
        f.create_dataset("nested/vol", data=arr3d)
    gen_grids = open_eman(pgen)
    assert len(gen_grids) == 1
    assert np.array_equal(gen_grids[0].full_matrix(), arr3d)


def test_read_generic_hdf_map(tmp_path):
    from chimerax.map_data.hdf import open as open_hdf

    a1 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    a2 = (a1 + 100).astype(np.float32)
    path = str(tmp_path / "multi.h5")
    with h5py.File(path, "w") as f:
        f.create_dataset("group_a/first", data=a1)
        f.create_dataset("group_b/second", data=a2)
        f.create_dataset("ignored_2d", data=np.zeros((3, 4), dtype=np.float32))

    grids = open_hdf(path)
    assert len(grids) == 2
    assert [g.name for g in grids] == ["first", "second"]
    assert np.array_equal(grids[0].full_matrix(), a1)
    assert np.array_equal(grids[1].full_matrix(), a2)

    filtered = open_hdf(path, array_name="second")
    assert len(filtered) == 1
    assert np.array_equal(filtered[0].full_matrix(), a2)

    with pytest.raises(SyntaxError):
        open_hdf(path, array_name="nonexistent")


def _ims_chars(text):
    return np.frombuffer(text.encode("ascii"), dtype="S1")


def test_read_imaris_ims(tmp_path):
    from chimerax.map_data.ims import open as open_ims

    # Imaris pads datasets beyond logical X, Y, Z dimensions
    padded_r0 = np.arange(8 * 10 * 12, dtype=np.uint16).reshape(8, 10, 12)
    padded_r1 = padded_r0[::2, ::2, ::2].copy()
    path = str(tmp_path / "sample.ims")
    with h5py.File(path, "w") as f:
        im = f.create_group("DataSetInfo/Image")
        im.attrs["ExtMin0"] = _ims_chars("-10.0")
        im.attrs["ExtMax0"] = _ims_chars("10.0")
        im.attrs["ExtMin1"] = _ims_chars("0.0")
        im.attrs["ExtMax1"] = _ims_chars("16.0")
        im.attrs["ExtMin2"] = _ims_chars("2.0")
        im.attrs["ExtMax2"] = _ims_chars("14.0")
        im.attrs["X"] = _ims_chars("10")
        im.attrs["Y"] = _ims_chars("8")
        im.attrs["Z"] = _ims_chars("6")

        ch0 = f.create_group("DataSetInfo/Channel 0")
        ch0.attrs["Color"] = _ims_chars("0.2 0.4 0.8")

        f.create_dataset("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data", data=padded_r0)
        f.create_dataset("DataSet/ResolutionLevel 1/TimePoint 0/Channel 0/Data", data=padded_r1)

    grids = open_ims(path)
    assert len(grids) == 1
    g = grids[0]
    assert g.size == (10, 8, 6)
    assert np.allclose(g.origin, (-10.0, 0.0, 2.0))
    assert np.allclose(g.step, (2.0, 2.0, 2.0))
    assert np.allclose(g.rgba, (0.2, 0.4, 0.8, 1.0))
    assert np.array_equal(g.full_matrix(), padded_r0[:6, :8, :10])

    # Clear cache closes kept-open HDF5 handle; subsequent reads must still work
    g.clear_cache()
    assert np.array_equal(g.full_matrix(), padded_r0[:6, :8, :10])
    g.clear_cache()


def test_open_and_save_cmap_commands(test_production_session, tmp_path):
    from chimerax.core.commands import run

    session = test_production_session
    opened = run(session, f"open {CELL15_CMAP}")
    assert len(opened) == 1
    out = tmp_path / "saved_blosc.cmap"
    run(session, f"save {out} models #{opened[0].id_string} compress true compressMethod blosc:lz4")
    reopened = run(session, f"open {out}")
    assert len(reopened) == 1
    assert len(opened[0].maps) == 25
    assert len(reopened[0].maps) == 25
    for m_orig, m_new in zip(opened[0].maps, reopened[0].maps):
        assert np.array_equal(m_orig.full_matrix(), m_new.full_matrix())
