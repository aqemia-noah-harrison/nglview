import pathlib

import anywidget
from traitlets import (Bool, CaselessStrEnum, Dict, Int, Integer,
                       List, Unicode)

from .widget_mixin import NGLWidgetMixin

_ESM_PATH = pathlib.Path(__file__).parent / "static" / "widget.js"


class NGLAnyWidget(NGLWidgetMixin, anywidget.AnyWidget):
    """anywidget-based NGL viewer for use in marimo and other anywidget hosts.

    Usage in marimo::

        import marimo as mo
        from nglview.widget_anywidget import NGLAnyWidget

        view = NGLAnyWidget()
        view.add_pdbid("1tsu")
        mo.ui.anywidget(view)
    """

    _esm = _ESM_PATH

    # --- Synced traitlets (same as NGLWidget, minus child widget instances) ---

    _ngl_version = Unicode().tag(sync=True)

    # View attributes
    _image_data = Unicode().tag(sync=False)
    _view_width = Unicode().tag(sync=True)
    _view_height = Unicode().tag(sync=True)
    _scene_position = Dict().tag(sync=True)
    _scene_rotation = Dict().tag(sync=True)
    _camera_str = CaselessStrEnum(
        ['perspective', 'orthographic'],
        default_value='orthographic').tag(sync=True)
    _camera_orientation = List().tag(sync=True)
    _ngl_view_id = List().tag(sync=True)
    _ngl_repr_dict = Dict().tag(sync=True)
    _ngl_component_ids = List().tag(sync=False)
    _ngl_component_names = List().tag(sync=False)
    _ngl_msg = None
    _send_binary = Bool(True).tag(sync=False)

    # Frame and background
    frame = Integer().tag(sync=True)
    max_frame = Int(0).tag(sync=True)
    background = Unicode('white').tag(sync=True)

    # Component and parameter attributes
    n_components = Int(0).tag(sync=True)
    _parameters = Dict().tag(sync=False)
    _ngl_full_stage_parameters = Dict().tag(sync=True)
    _ngl_original_stage_parameters = Dict().tag(sync=True)
    _coordinates_dict = Dict().tag(sync=False)
    _representations = List().tag(sync=False)
    _ngl_color_dict = Dict().tag(sync=True)
    _player_dict = Dict().tag(sync=True)

    # State and synchronization
    loaded = Bool(False).tag(sync=False)
    picked = Dict().tag(sync=True)
    _synced_model_ids = List().tag(sync=True)
    _synced_repr_model_ids = List().tag(sync=True)
    _ngl_serialize = Bool(False).tag(sync=True)
    _ngl_msg_archive = List().tag(sync=True)
    _ngl_coordinate_resource = Dict().tag(sync=True)

    def __init__(self, structure=None, representations=None,
                 parameters=None, **kwargs):
        super().__init__(**kwargs)
        self._initialize_attributes(kwargs)
        self._initialize_threads()
        self._initialize_components(structure, representations, parameters, kwargs)
