import numpy as np
import pytest


def _check_closed_manifold(triangles):
    """Verify every directed edge has an exact reverse and appears once."""
    edges = {}
    for a, b, c in triangles:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edges[(u, v)] = edges.get((u, v), 0) + 1
    assert all(count == 1 for count in edges.values()), "Non-manifold directed edge"
    for u, v in edges:
        assert edges.get((v, u), 0) == 1, f"Open boundary edge ({u}, {v})"


def _compare_with_marching_cubes(data, threshold, cap_faces, calculate_normals=True):
    from chimerax.map import _flying_edges, _map

    mc_res = _map.contour_surface(
        data, threshold, cap_faces=cap_faces, calculate_normals=calculate_normals
    )
    fe_res = _flying_edges.contour_surface(
        data, threshold, cap_faces=cap_faces, calculate_normals=calculate_normals
    )

    if calculate_normals:
        mc_v, mc_t, mc_n = mc_res
        fe_v, fe_t, fe_n = fe_res
    else:
        mc_v, mc_t = mc_res
        fe_v, fe_t = fe_res
        mc_n = fe_n = None

    assert fe_v.shape == mc_v.shape
    assert fe_t.shape == mc_t.shape
    if len(fe_v) == 0:
        assert len(fe_t) == 0
        return

    assert np.all(np.isfinite(fe_v))
    assert fe_t.min() >= 0 and fe_t.max() < len(fe_v)

    if calculate_normals:
        assert fe_n.shape == mc_n.shape
        assert np.all(np.isfinite(fe_n))
        lengths = np.linalg.norm(fe_n, axis=1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-4)

    if cap_faces and len(fe_t) > 0:
        _check_closed_manifold(fe_t)

    # Verify 1-to-1 vertex coordinate parity (within 1e-4) without sort tie-break artifacts
    buckets = {}
    for idx, (x, y, z) in enumerate(mc_v):
        key = (int(np.floor(x * 100.0)), int(np.floor(y * 100.0)), int(np.floor(z * 100.0)))
        buckets.setdefault(key, []).append(idx)

    mc_used = np.zeros(len(mc_v), dtype=bool)
    for x, y, z in fe_v:
        bx = int(np.floor(x * 100.0))
        by = int(np.floor(y * 100.0))
        bz = int(np.floor(z * 100.0))
        best = -1
        best_d2 = 1e-8  # (1e-4)^2
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for mv in buckets.get((bx + dx, by + dy, bz + dz), ()):
                        if mc_used[mv]:
                            continue
                        ex = x - mc_v[mv, 0]
                        ey = y - mc_v[mv, 1]
                        ez = z - mc_v[mv, 2]
                        d2 = ex * ex + ey * ey + ez * ez
                        if d2 < best_d2:
                            best_d2 = d2
                            best = mv
        assert best != -1, f"Unmatched FE vertex ({x}, {y}, {z})"
        mc_used[best] = True

    # Verify total surface area and signed volume match Marching Cubes
    def _area_and_signed_volume(verts, tris):
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * np.sum(np.linalg.norm(cross, axis=1))
        vol = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
        return area, vol

    mc_area, mc_vol = _area_and_signed_volume(mc_v, mc_t)
    fe_area, fe_vol = _area_and_signed_volume(fe_v, fe_t)
    np.testing.assert_allclose(fe_area, mc_area, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fe_vol, mc_vol, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cap_faces", [False, True])
def test_all_256_voxel_cases(cap_faces):
    for mask in range(256):
        arr = np.empty((2, 2, 2), dtype=np.float32)
        for bit in range(8):
            k = (bit >> 2) & 1
            j = (bit >> 1) & 1
            i = bit & 1
            arr[k, j, i] = 1.0 if (mask & (1 << bit)) else -1.0
        _compare_with_marching_cubes(arr, 0.0, cap_faces=cap_faces)


@pytest.mark.parametrize("nx", [2, 3, 63, 64, 65, 66, 128, 129])
@pytest.mark.parametrize("cap_faces", [False, True])
def test_word_boundary_sizes(nx, cap_faces):
    rng = np.random.default_rng(100 + nx)
    data = rng.uniform(-1.0, 1.0, size=(8, 9, nx)).astype(np.float32)
    _compare_with_marching_cubes(data, 0.0, cap_faces=cap_faces)


@pytest.mark.parametrize(
    "dtype,low,high,thresholds",
    [
        (np.int8, -50, 50, [-130.0, -0.5, 0.0, 0.5, 130.0]),
        (np.uint8, 0, 255, [-5.0, 0.0, 0.5, 127.5, 255.0, 300.0]),
        (np.int16, -500, 500, [-40000.0, -0.5, 0.5, 200.25, 40000.0]),
        (np.uint16, 0, 1000, [-1.0, 0.5, 500.5, 70000.0]),
        (np.int32, -500, 500, [-0.5, 0.0, 0.5]),
        (np.uint32, 0, 1000, [0.5, 500.5]),
        (np.float32, -10.0, 10.0, [-20.0, -2.5, 0.0, 3.7, 20.0]),
        (np.float64, -10.0, 10.0, [-20.0, -2.5, 0.0, 3.7, 20.0]),
    ],
)
def test_all_dtypes_and_fractional_thresholds(dtype, low, high, thresholds):
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.integer):
        data = rng.integers(low, high, size=(10, 10, 65), dtype=dtype, endpoint=True)
    else:
        data = rng.uniform(low, high, size=(10, 10, 65)).astype(dtype)
    for thresh in thresholds:
        _compare_with_marching_cubes(data, thresh, cap_faces=False)
        _compare_with_marching_cubes(data, thresh, cap_faces=True)


@pytest.mark.parametrize("cap_faces", [False, True])
def test_non_contiguous_and_negative_strides(cap_faces):
    rng = np.random.default_rng(7)
    base = rng.uniform(-1.0, 1.0, size=(24, 24, 24)).astype(np.float32)

    views = [
        base.transpose(2, 1, 0),
        base[::2, ::2, ::2],
        base[:, :, ::-1],
        base[::-1, ::-1, ::-1],
    ]
    for view in views:
        _compare_with_marching_cubes(view, 0.0, cap_faces=cap_faces)


def test_sparse_blobs_and_no_normals():
    z, y, x = np.ogrid[0:40, 0:42, 0:70]
    field = np.full((40, 42, 70), -1.0, dtype=np.float32)
    for cx, cy, cz, r in [
        (35.0, 21.0, 20.0, 8.0),
        (0.5, 21.0, 20.0, 6.0),
        (69.5, 41.5, 39.5, 7.0),
    ]:
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        field = np.maximum(field, (r - dist).astype(np.float32))

    _compare_with_marching_cubes(field, 0.0, cap_faces=False, calculate_normals=False)
    _compare_with_marching_cubes(field, 0.0, cap_faces=True, calculate_normals=False)
    _compare_with_marching_cubes(field, 0.0, cap_faces=False, calculate_normals=True)
    _compare_with_marching_cubes(field, 0.0, cap_faces=True, calculate_normals=True)


def test_degenerate_shapes():
    from chimerax.map import _flying_edges

    for shape in [(1, 5, 5), (5, 1, 5), (5, 5, 1)]:
        data = np.ones(shape, dtype=np.float32)
        v, t, n = _flying_edges.contour_surface(
            data, 0.0, cap_faces=True, calculate_normals=True
        )
        assert len(v) == 0 and len(t) == 0 and len(n) == 0
