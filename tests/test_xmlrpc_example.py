import sys
from unittest.mock import MagicMock, Mock

def test_xmlrpc_example_passes_command_as_one_argument(monkeypatch, capsys):
    from chimerax.remote_control import run

    proxy = MagicMock()
    server = proxy.__enter__.return_value
    server.run_command.return_value = True
    factory = Mock(return_value=proxy)
    monkeypatch.setattr(run, "ServerProxy", factory)
    monkeypatch.setattr(sys, "argv", ["run.py", "open 1a0m"])

    run.main()

    factory.assert_called_once_with("http://127.0.0.1:42184/RPC2")
    server.run_command.assert_called_once_with("open 1a0m")
    assert capsys.readouterr().out == 'Ran "open 1a0m", status True\n'
