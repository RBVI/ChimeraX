def test_save_mrc_uses_map_saver(test_production_session, tmp_path):
    import numpy as np
    from chimerax.core.commands import run
    from chimerax.map import volume_from_grid_data
    from chimerax.map_data import ArrayGridData
    from chimerax.map_data.fileformats import open_file

    session = test_production_session
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    volume = volume_from_grid_data(ArrayGridData(values), session, show_dialog=False)
    filename = tmp_path / "map.mrc"
    run(session, f'save "{filename}" models {volume.atomspec}')

    grid, = open_file(str(filename), "mrc")
    np.testing.assert_array_equal(grid.full_matrix(), values)
