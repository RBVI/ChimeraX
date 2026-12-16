# vim: set expandtab shiftwidth=4 softtabstop=4:

from chimerax.core.toolshed import BundleAPI


class _MetalGeomAPI(BundleAPI):

    @staticmethod
    def get_class(class_name):
        if class_name == "MetalGeomTool":
            from .tool import MetalGeomTool
            return MetalGeomTool

    @staticmethod
    def initialize(session, bundle_info):
        if session.ui.is_gui:
            session.ui.triggers.add_handler('ready', lambda *args, ses=session:
                _MetalGeomAPI._add_gui_items(ses))

    @staticmethod
    def start_tool(session, tool_name, **kw):
        from .tool import MetalGeomTool
        return MetalGeomTool(session, tool_name, **kw)

    @staticmethod
    def _add_gui_items(session):
        from .contextmenu import add_selection_context_menu_items
        add_selection_context_menu_items(session)

bundle_api = _MetalGeomAPI()
