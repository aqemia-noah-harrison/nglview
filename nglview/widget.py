import base64
import json
import threading
import time
import uuid
from logging import getLogger
from contextlib import contextmanager

import numpy as np
import ipywidgets as widgets
from ipywidgets import (Image, Box, DOMWidget, HBox, IntSlider, Play, jslink)
from ipywidgets import embed
from ipywidgets import widget as _widget
from traitlets import (Bool, CaselessStrEnum, Dict, Instance, Int, Integer,
                       List, Unicode, observe, validate)

from . import color
from .adaptor import Structure, Trajectory
from .component import ComponentViewer
from .config import BACKENDS
from .remote_thread import RemoteCallThread
from .representation import RepresentationControl
from .shape import Shape
from .stage import Stage
from .utils import py_utils, widget_utils
from .utils.py_utils import (FileManager, _camelize_dict, _update_url,
                             encode_base64, get_repr_names_from_dict,
                             seq_to_string)
from .viewer_control import ViewerControl
from ._frontend import __frontend_version__
from .widget_base import WidgetBase
from .widget_mixin import NGLWidgetMixin

logger = getLogger(__name__)

widget_serialization = _widget.widget_serialization

__all__ = ['NGLWidget', 'ComponentViewer']
_EXCLUDED_CALLBACK_AFTER_FIRING = {
    'setUnSyncCamera',
    'setSelector',
    'setDelay',
    'autoView',
    '_downloadImage',
    '_exportImage',
    'set_representation_from_backend',
}

_INIT_VIEWS = {'color_maker_registry': color.ColormakerRegistry}
_TRACKED_WIDGETS = {}


def _deprecated(msg):

    def wrap_1(func):

        def wrap_2(*args, **kwargs):
            logger.warn(msg)
            return func(*args, **kwargs)

        return wrap_2

    return wrap_1


def write_html(fp, views, frame_range=None):
    """
    Write html file to display a list of views.

    Parameters
    ----------
    fp : str or file handle
    views : a DOMWidget view or a list of views.
    frame_range : None or a tuple of int
        if None, do not serialize coordinates

    Examples
    --------
    >>> import nglview
    >>> view = nglview.show_pdbid('1tsu')
    >>> view # doctest: +SKIP
    >>> nglview.write_html('index.html', [view]) # doctest: +SKIP
    >>> nglview.write_html('index.html', [view], frame_range=(0, 5)) # doctest: +SKIP
    """
    views = [views] if isinstance(views, DOMWidget) else views

    for _, v in _INIT_VIEWS.items():
        views.insert(0, v)

    @contextmanager
    def manage_serialization(views):
        def _set_serialization(views):
            for view in views:
                if hasattr(view, '_set_serialization'):
                    view._set_serialization(frame_range=frame_range)
                elif isinstance(view, Box):
                    _set_serialization(view.children)

        def _unset_serialization(views):
            for view in views:
                if hasattr(view, '_unset_serialization'):
                    view._unset_serialization()
                elif isinstance(view, Box):
                    _unset_serialization(view.children)

        _set_serialization(views)
        try:
            yield
        finally:
            _unset_serialization(views)

    with manage_serialization(views):
        snippet = (
            '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/jqueryui/1.12.0/jquery-ui.css">\n'
            '<link rel="stylesheet" href="https://use.fontawesome.com/releases/v5.15.4/css/all.css">\n'
            + embed.embed_snippet(views)
        )
        html_code = embed.html_template.format(title='nglview-embed', snippet=snippet)

        # from ipywidgets
        # Check if fp is writable:
        if hasattr(fp, 'write'):
            fp.write(html_code)
        else:
            # Assume fp is a filename:
            with open(fp, "w") as f:
                f.write(html_code)


class NGLWidget(NGLWidgetMixin, WidgetBase):
    _view_name = Unicode("NGLView").tag(sync=True)
    _model_name = Unicode("NGLModel").tag(sync=True)
    _ngl_version = Unicode().tag(sync=True)

        # View and model attributes
    _image_data = Unicode().tag(sync=False)
    _view_width = Unicode().tag(sync=True)  # px
    _view_height = Unicode().tag(sync=True)  # px
    _scene_position = Dict().tag(sync=True)
    _scene_rotation = Dict().tag(sync=True)
    _camera_str = CaselessStrEnum(['perspective', 'orthographic'], default_value='orthographic').tag(sync=True)
    _camera_orientation = List().tag(sync=True)
    _ngl_view_id = List().tag(sync=True)
    _ngl_repr_dict = Dict().tag(sync=True)
    _ngl_component_ids = List().tag(sync=False)
    _ngl_component_names = List().tag(sync=False)
    _ngl_msg = None
    _send_binary = Bool(True).tag(sync=False)
    _init_gui = Bool(False).tag(sync=False)
    gui_style = CaselessStrEnum(['ngl'], allow_none=True).tag(sync=True)
    _gui_theme = CaselessStrEnum(['dark', 'light'], allow_none=True).tag(sync=True)
    _widget_theme = None

    # Frame and background attributes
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

    # State and synchronization attributes
    loaded = Bool(False).tag(sync=False)
    picked = Dict().tag(sync=True)
    _synced_model_ids = List().tag(sync=True)
    _synced_repr_model_ids = List().tag(sync=True)
    _ngl_serialize = Bool(False).tag(sync=True)
    _ngl_msg_archive = List().tag(sync=True)
    _ngl_coordinate_resource = Dict().tag(sync=True)

    _iplayer = Instance(widgets.Box, allow_none=True).tag(sync=True, **widget_serialization)
    _igui = Instance(widgets.Tab, allow_none=True).tag(sync=True, **widget_serialization)
    _ibtn_fullscreen = Instance(widgets.Button, allow_none=True).tag(sync=True, **widget_serialization)

    def __init__(self,
                 structure=None,
                 representations=None,
                 parameters=None,
                 **kwargs):
        super().__init__(structure=structure, representations=representations, parameters=parameters, **kwargs)
        self._initialize_attributes(kwargs)
        self._initialize_threads()
        self._initialize_components(structure, representations, parameters, kwargs)
        self._initialize_layout(kwargs)
        self._create_player()
        self._create_ibtn_fullscreen()

    def _initialize_attributes(self, kwargs):
        # Call mixin's version for shared initialization
        super()._initialize_attributes(kwargs)
        # Add ipywidgets-specific attributes
        self._widget_image = Image()
        self._widget_image.width = 900.

    def _initialize_layout(self, kwargs):
        self._view_width = kwargs.get('width', '')
        self._view_height = kwargs.get('height', '')
        # Updating only self.layout.{width, height} don't handle
        # resizing NGL widget properly.
        self._sync_with_layout()

    def _create_ibtn_fullscreen(self):
        button = widgets.Button(icon='compress')
        button.layout.width = '34px'
        # onclick is implemented in frontend
        self._ibtn_fullscreen = button

    def _sync_with_layout(self):

        def on_change_layout(change):
            new = change['new']
            if change['name'] == 'width':
                self._set_size(new, '')
            elif change['name'] == 'height':
                self._set_size('', new)

        self.layout.observe(on_change_layout, ['width', 'height'])

    def _set_serialization(self, frame_range=None):
        self._ngl_serialize = True
        resource = self._ngl_coordinate_resource
        if frame_range is None and self._trajlist:
            print("frame_range is not provided. Do not serialize coordinates. Default to use current frame.")
        if frame_range is not None:
            for t_index, traj in enumerate(self._trajlist):
                resource[t_index] = []
                for f_index in range(*frame_range):
                    if f_index < traj.n_frames:
                        resource[t_index].append(
                            encode_base64(traj.get_coordinates(f_index)))
                    else:
                        resource[t_index].append(
                            encode_base64(np.empty((0), dtype='f4')))
            resource['n_frames'] = len(resource[0])

        self._ngl_coordinate_resource = resource
        self._ngl_color_dict = color._USER_COLOR_DICT.copy()

    def _create_player(self):
        player = Play(max=self.max_frame, interval=100)
        slider = IntSlider(max=self.max_frame)
        self._iplayer = HBox([player, slider])

        jslink((player, 'value'), (slider, 'value'))
        jslink((player, 'value'), (self, 'frame'))
        jslink((player, 'max'), (self, 'max_frame'))
        jslink((slider, 'max'), (self, 'max_frame'))

    def _unset_serialization(self):
        self._ngl_serialize = False
        self._ngl_coordinate_resource = {}

    @validate('gui_style')
    def _validate_gui_style(self, proposal):
        val = proposal['value']
        if val == 'ngl':
            if self._widget_theme is None:
                from .theme import ThemeManager
                self._widget_theme = ThemeManager()
                _INIT_VIEWS['theme_mananager'] = self._widget_theme
                if self._widget_theme._theme is None:
                    self._widget_theme.light()
        return val

    @observe("_gui_theme")
    def _on_theme_changed(self, change):
        # EXPERIMENTAL
        from nglview.theme import theme
        if change.new == 'dark':
            self._widget_theme.dark()
        elif change.new == 'light':
            self._widget_theme.light()

    def display(self, gui=False, style='ngl'):
        """
        Parameters
        ----------
        gui : bool
            If True: turn on GUI
        style : str, {'ngl'}
            GUI style (with gui=True).
            Style "ipywidgets" is deprecated.
        """
        if gui:
            if style == 'ipywidgets':
                logger.warning(
                    "display(style='ipywidgets') is deprecated. Please use style='ngl'."
                )
                return self
            elif style == 'ngl':
                self.gui_style = 'ngl'
                return self
        else:
            return self

    @observe('_image_data')
    def _on_render_image(self, change):
        '''update image data to widget_image
        '''
        self._widget_image._b64value = change['new']

    def render_image(self,
                     frame=None,
                     factor=4,
                     antialias=True,
                     trim=False,
                     transparent=False):
        """render and get image as ipywidgets.widget_image.Image

        Parameters
        ----------
        frame : int or None, default None
        factor : int, default 4
        antialias : bool, default True
        trim : bool, default False
        transparent : bool, default False
        """
        if frame is not None:
            self.frame = frame
        params = dict(factor=factor,
                      antialias=antialias,
                      trim=trim,
                      transparent=transparent)
        iw = Image()
        iw.width = '99%'
        self._remote_call('_exportImage',
                          target='Widget',
                          args=[iw.model_id],
                          kwargs=params)
        _TRACKED_WIDGETS[iw.model_id] = iw
        return iw

    def _handle_image_data(self):
        self._image_data = self._ngl_msg.get('data')
        _TRACKED_WIDGETS[self._ngl_msg.get('ID')].value = base64.b64decode(
            self._image_data)

    def _handle_nglview_custom_msg(self, _, msg, buffers):
        self._ngl_msg = msg

        msg_type = self._ngl_msg.get('type')
        handlers = {
            'request_frame': self._handle_request_frame,
            'updateIDs': self._handle_update_ids,
            'removeComponent': self._handle_remove_component,
            'repr_parameters': self._handle_repr_parameters,
            'request_loaded': self._handle_request_loaded,
            'request_repr_dict': self._handle_request_repr_dict,
            'stage_parameters': self._handle_stage_parameters,
            'async_message': self._handle_async_message,
            'image_data': self._handle_image_data,
        }

        handler = handlers.get(msg_type)
        if handler:
            handler()

    def _display_image(self):
        '''for testing
        '''
        from IPython import display
        im_bytes = base64.b64decode(self._image_data)
        return display.Image(im_bytes)

    def _dry_run(self, func, *args, **kwargs):
        return _dry_run(self, func, *args, **kwargs)


class Fullscreen(DOMWidget):
    """EXPERIMENTAL
    """
    _view_name = Unicode("FullscreenView").tag(sync=True)
    _view_module = Unicode("nglview-js-widgets").tag(sync=True)
    _view_module_version = Unicode(__frontend_version__).tag(sync=True)
    _model_name = Unicode("FullscreenModel").tag(sync=True)
    _model_module = Unicode("nglview-js-widgets").tag(sync=True)
    _model_module_version = Unicode(__frontend_version__).tag(sync=True)

    _is_fullscreen = Bool().tag(sync=True)

    def __init__(self, target, views):
        super().__init__()
        self._target = target
        self._views = views

    def fullscreen(self):
        self._js("this.fullscreen('%s')" % self._target.model_id)

    def _js(self, code):
        msg = {"executeCode": code}
        self.send(msg)

    @observe('_is_fullscreen')
    def _fullscreen_changed(self, change):
        if not change.new:
            self._target.layout.height = '300px'
        self.handle_resize()

    def handle_resize(self):
        for v in self._views:
            v.handle_resize()
