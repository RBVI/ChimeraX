import pytest


@pytest.mark.parametrize("model_id", [(41,), [42]])
def test_molmap_assigns_requested_model_id(test_production_session, model_id):
    from chimerax.atomic import AtomicStructure
    from chimerax.map.molmap import molmap

    session = test_production_session
    structure = AtomicStructure(session)
    residue = structure.new_residue("GLY", "A", 1)
    atom = structure.new_atom("CA", "C")
    residue.add_atom(atom)
    atom.coord = (0, 0, 0)
    session.models.add([structure])

    volume = molmap(session, structure.atoms, 5, model_id=model_id, show_dialog=False)

    assert volume.id == tuple(model_id)
    assert session.models.list(model_id=tuple(model_id)) == [volume]
