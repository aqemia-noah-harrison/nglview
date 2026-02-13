import base64
import json
import threading
import time
import uuid
from logging import getLogger

import numpy as np

from .adaptor import Structure, Trajectory
from .component import ComponentViewer
from .config import BACKENDS
from .remote_thread import RemoteCallThread
from .representation import RepresentationControl
from .shape import Shape
from .stage import Stage
from .utils import widget_utils
from .utils.py_utils import (FileManager, _camelize_dict, _update_url,
                             encode_base64, get_repr_names_from_dict,
                             seq_to_string)
from .viewer_control import ViewerControl
from . import color

logger = getLogger(__name__)

_EXCLUDED_CALLBACK_AFTER_FIRING = {
    'setUnSyncCamera',
    'setSelector',
    'setDelay',
    'autoView',
    '_downloadImage',
    '_exportImage',
    'set_representation_from_backend',
}


def _deprecated(msg):

    def wrap_1(func):

        def wrap_2(*args, **kwargs):
            logger.warn(msg)
            return func(*args, **kwargs)

        return wrap_2

    return wrap_1


class NGLWidgetMixin:
    """Mixin containing shared logic for NGLWidget and NGLAnyWidget.

    Requires the subclass to provide:
    - self.send(msg, buffers=None) — from ipywidgets.DOMWidget or anywidget.AnyWidget
    - self.on_msg(callback) — from ipywidgets.DOMWidget or anywidget.AnyWidget
    - All synced traitlets (frame, max_frame, background, n_components, etc.)
    """

    # -- Threading helpers (from WidgetBase) --

    def _thread_run(self, func, *args):
        thread = threading.Thread(target=func, args=args)
        thread.daemon = True
        thread.start()
        return thread

    def _fire_callbacks(self, callbacks):

        def _call(event):
            for callback in callbacks:
                callback(self)

        self._thread_run(_call, self._event)

    def _update_max_frame(self):
        self.max_frame = max(
            int(traj.n_frames) for traj in self._trajlist
            if hasattr(traj, 'n_frames')) - 1  # index starts from 0

    def _wait_until_finished(self, timeout=0.0001):
        self._event.clear()
        while True:
            time.sleep(timeout)
            if self._event.is_set():
                break

    # -- Coordinate management (from WidgetBase) --

    def set_coordinates(self, arr_dict, movie_making=False, render_params=None):
        """Used for update coordinates of a given trajectory
        >>> # arr: numpy array, ndim=2
        >>> # update coordinates of 1st trajectory
        >>> view.set_coordinates({0: arr})# doctest: +SKIP
        """
        render_params = render_params or {}
        self._coordinates_dict = arr_dict

        buffers = []
        coordinates_meta = dict()
        for index, arr in self._coordinates_dict.items():
            buffers.append(arr.astype('f4').tobytes())
            coordinates_meta[index] = index
        msg = {
            'type': 'binary_single',
            'data': coordinates_meta,
        }
        if movie_making:
            msg['movie_making'] = movie_making
            msg['render_params'] = render_params

        self.send(msg, buffers=buffers)

    def _set_coordinates(self, index, movie_making=False, render_params=None):
        '''update coordinates for all trajectories at index-th frame'''
        render_params = render_params or {}
        if self._trajlist:
            coordinates_dict = {}
            for trajectory in self._trajlist:
                traj_index = self._ngl_component_ids.index(trajectory.id)

                try:
                    if trajectory.shown:
                        coordinates_dict[traj_index] = trajectory.get_coordinates(index)
                    else:
                        coordinates_dict[traj_index] = np.empty((0), dtype='f4')
                except (IndexError, ValueError):
                    coordinates_dict[traj_index] = np.empty((0), dtype='f4')

            self.set_coordinates(coordinates_dict,
                                render_params=render_params,
                                movie_making=movie_making)
        else:
            print("no trajectory available")

    def _on_frame_changed(self, change):
        self._set_coordinates(change['new'])

    def on_loaded(self, change):
        # trick for firefox on Linux
        time.sleep(0.1)
        if change['new']:
            self._fire_callbacks(self._callbacks_before_loaded)

    # -- Initialization helpers --

    def _initialize_attributes(self, kwargs):
        self._gui = None
        self._init_gui = kwargs.pop('gui', False)
        self._theme = kwargs.pop('theme', 'default')
        self._image_array = []
        self._event = threading.Event()
        self._callbacks_before_loaded = []
        widget_utils._add_repr_method_shortcut(self, self)
        self.shape = Shape(view=self)
        self.stage = Stage(view=self)
        self.control = ViewerControl(view=self)
        self._trajlist = []
        self._ngl_component_ids = []
        self._register_observers()

    def _register_observers(self):
        """Register traitlet observers. Called from subclass __init__.

        Can't use @observe on mixin classes because MetaHasTraits only
        processes decorators on HasTraits subclasses.
        """
        self.observe(self._on_frame_changed, names=['frame'])
        self.observe(self.on_loaded, names=['loaded'])
        self.observe(self._update_background_color, names=['background'])

    def _initialize_threads(self):
        # Register custom message callback immediately to avoid races where
        # the frontend sends `request_loaded` before a background thread runs.
        self.on_msg(self._handle_nglview_custom_msg)
        self._handle_msg_thread = None
        self._remote_call_thread = RemoteCallThread(
            self,
            registered_funcs=['loadFile', 'replaceStructure', '_exportImage'])
        self._remote_call_thread.start()

    def _initialize_components(self, structure, representations, parameters, kwargs):
        if representations:
            kwargs['default_representation'] = False
        else:
            if 'default' in kwargs:
                kwargs['default_representation'] = kwargs['default']

        autoview = 'center' not in kwargs or ('center' in kwargs and kwargs.pop('center'))

        if parameters:
            self.parameters = parameters
        if isinstance(structure, Trajectory):
            from .utils import py_utils
            name = py_utils.get_name(structure, **kwargs)
            self.add_trajectory(structure, name=name, **kwargs)
        elif isinstance(structure, (list, tuple)):
            from .utils import py_utils
            for trajectory in structure:
                name = py_utils.get_name(trajectory, **kwargs)
                self.add_trajectory(trajectory, name=name, **kwargs)
        else:
            if structure is not None:
                self.add_structure(structure, **kwargs)

        if representations:
            self.representations = representations
            if autoview:
                self.center()

    # -- Remote call infrastructure --

    def _js(self, code, **kwargs):
        self._execute_js_code(code, **kwargs)

    def _execute_js_code(self, code, **kwargs):
        self._remote_call('executeCode', target='Widget', args=[code], **kwargs)

    def _remote_call(self,
                     method_name,
                     target='Widget',
                     args=None,
                     kwargs=None,
                     **other_kwargs):

        msg = self._get_remote_call_msg(method_name,
                                        target=target,
                                        args=args,
                                        kwargs=kwargs,
                                        **other_kwargs)

        def callback(widget, msg=msg):
            widget.send(msg)

        callback._method_name = method_name
        callback._ngl_msg = msg

        if self.loaded:
            self._remote_call_thread.q.append(callback)
        else:
            self._callbacks_before_loaded.append(callback)

        if callback._method_name not in _EXCLUDED_CALLBACK_AFTER_FIRING and \
           (not other_kwargs.get("fire_once", False)):
            archive = self._ngl_msg_archive[:]
            archive.append(msg)
            self._ngl_msg_archive = self._trim_message(archive)

    def _get_remote_call_msg(self,
                             method_name,
                             target='Widget',
                             args=None,
                             kwargs=None,
                             **other_kwargs):
        args = [] if args is None else args
        kwargs = {} if kwargs is None else kwargs

        msg = {}

        if 'component_index' in kwargs:
            msg['component_index'] = kwargs.pop('component_index')
        if 'repr_index' in kwargs:
            msg['repr_index'] = kwargs.pop('repr_index')
        if 'default' in kwargs:
            kwargs['defaultRepresentation'] = kwargs.pop('default')

        # Color handling
        reconstruc_color_scheme = False
        if 'color' in kwargs and isinstance(kwargs['color'],
                                            color._ColorScheme):
            kwargs['color_label'] = kwargs['color'].data['label']
            kwargs['color'] = kwargs['color'].data['data']
            reconstruc_color_scheme = True
        if kwargs.get('colorScheme') == 'volume' and kwargs.get('colorVolume'):
            assert isinstance(kwargs['colorVolume'], ComponentViewer)
            kwargs['colorVolume'] = kwargs['colorVolume']._index

        msg['target'] = target
        msg['type'] = 'call_method'
        msg['methodName'] = method_name
        msg['reconstruc_color_scheme'] = reconstruc_color_scheme
        msg['args'] = args
        msg['kwargs'] = kwargs
        if other_kwargs:
            msg.update(other_kwargs)
        return msg

    def _trim_message(self, messages):
        messages = messages[:]

        remove_comps = [(index, msg['args'][0])
                        for index, msg in enumerate(messages)
                        if msg['methodName'] == 'removeComponent']

        if not remove_comps:
            return messages

        load_comps = [
            index for index, msg in enumerate(messages)
            if msg['methodName'] in ('loadFile', 'addShape')
        ]

        messages_rm = [r[0] for r in remove_comps]
        messages_rm += [load_comps[r[1]] for r in remove_comps]
        messages_rm = set(messages_rm)

        return [msg for i, msg in enumerate(messages) if i not in messages_rm]

    # -- Message handling --

    def _handle_request_frame(self):
        frame = self.frame + 1
        if frame > self.max_frame:
            frame = 0
        elif frame < 0:
            frame = self.max_frame
        self.frame = frame

    def _handle_update_ids(self):
        self._ngl_view_id = self._ngl_msg['data']

    def _handle_remove_component(self):
        cindex = int(self._ngl_msg['data'])
        self._ngl_component_ids.pop(cindex)

    def _handle_repr_parameters(self):
        data_dict = self._ngl_msg['data']
        name = data_dict.pop('name') + '\n'
        selection = data_dict.get('sele', '') + '\n'
        data_dict_json = json.dumps(data_dict).replace('true', 'True').replace(
            'false', 'False')
        data_dict_json = data_dict_json.replace('null', '"null"')

    def _handle_request_loaded(self):
        if not self.loaded:
            self.loaded = False
        self.loaded = self._ngl_msg.get('data')

    def _handle_request_repr_dict(self):
        self._ngl_repr_dict = self._ngl_msg.get('data')

    def _handle_stage_parameters(self):
        self._ngl_full_stage_parameters = self._ngl_msg.get('data')

    def _handle_async_message(self):
        if self._ngl_msg.get('data') == 'ok':
            self._event.set()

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
        }

        handler = handlers.get(msg_type)
        if handler:
            handler()

    # -- Properties --

    @property
    def parameters(self):
        return self._parameters

    @parameters.setter
    def parameters(self, params):
        params = _camelize_dict(params)
        self._parameters = params
        self._remote_call('setParameters', target='Widget', args=[
            params,
        ])

    @property
    def camera(self):
        return self._camera_str

    @camera.setter
    def camera(self, value):
        self._camera_str = value
        self._remote_call("setParameters",
                          target='Stage',
                          kwargs=dict(cameraType=self._camera_str))

    @property
    def representations(self):
        return self._representations

    @representations.setter
    def representations(self, reps):
        if isinstance(reps, dict):
            self._remote_call("_set_representation_from_repr_dict", args=[reps])
        else:
            self._representations = reps[:]
            for index in range(len(self._ngl_component_ids)):
                self.set_representations(reps)

    # -- Camera and stage --

    def _set_camera_orientation(self, arr):
        self._remote_call('set_camera_orientation',
                          target='Widget',
                          args=[
                              arr,
                          ])

    def _request_stage_parameters(self):
        self._remote_call('requestUpdateStageParameters', target='Widget')

    def _update_background_color(self, change):
        color_ = change['new']
        self.stage.set_parameters(background_color=color_)

    def handle_resize(self):
        self._remote_call("handleResize")

    def _set_size(self, w, h):
        self._remote_call('setSize', target='Widget', args=[w, h])

    def _set_spin(self, axis, angle):
        self._remote_call('setSpin', target='Stage', args=[axis, angle])

    def _set_selection(self, selection, component=0, repr_index=0):
        self._remote_call("setSelection",
                          target='Representation',
                          args=[selection],
                          kwargs=dict(component_index=component,
                                      repr_index=repr_index))

    # -- Sync methods --

    def _set_sync_repr(self, other_views):
        model_ids = {v._model_id for v in other_views}
        self._synced_repr_model_ids = sorted(
            set(self._synced_repr_model_ids) | model_ids)
        self._remote_call("setSyncRepr",
                          target="Widget",
                          args=[self._synced_repr_model_ids])

    def _set_unsync_repr(self, other_views):
        model_ids = {v._model_id for v in other_views}
        self._synced_repr_model_ids = list(
            set(self._synced_repr_model_ids) - model_ids)
        self._remote_call("setSyncRepr",
                          target="Widget",
                          args=[self._synced_repr_model_ids])

    def _set_sync_camera(self, other_views):
        model_ids = {v._model_id for v in other_views}
        self._synced_model_ids = sorted(set(self._synced_model_ids) | model_ids)
        self._remote_call("setSyncCamera",
                          target="Widget",
                          args=[self._synced_model_ids])

    def _set_unsync_camera(self, other_views):
        model_ids = {v._model_id for v in other_views}
        self._synced_model_ids = list(set(self._synced_model_ids) - model_ids)
        self._remote_call("setSyncCamera",
                          target="Widget",
                          args=[self._synced_model_ids])

    # -- Representation management --

    def color_by(self, color_scheme, component=0):
        '''update color for all representations of given component

        Parameters
        ----------
        color_scheme : str
        component : int, default 0
            component index
        '''
        repr_names = get_repr_names_from_dict(self._ngl_repr_dict, component)

        for index, _ in enumerate(repr_names):
            self.update_representation(component=component,
                                       repr_index=index,
                                       color_scheme=color_scheme)

    def update_representation(self, component=0, repr_index=0, **parameters):
        """Update representation parameters.

        Parameters
        ----------
        component : int, default 0
        repr_index : int, default 0
        parameters : dict
        """
        parameters = _camelize_dict(parameters)
        kwargs = dict(component_index=component, repr_index=repr_index)
        kwargs.update(parameters)

        self._remote_call('setParameters',
                          target='Representation',
                          kwargs=kwargs)
        self._update_repr_dict()

    def _update_repr_dict(self):
        self._remote_call('request_repr_dict', target='Widget')

    def set_representations(self, representations, component=0):
        """Set representations for a component.

        Parameters
        ----------
        representations : list of dict
        """
        self.clear_representations(component=component)

        for params in representations:
            assert isinstance(params, dict), 'params must be a dict'
            kwargs = params['params']
            kwargs.update({'component_index': component})
            self._remote_call('addRepresentation',
                              target='compList',
                              args=[
                                  params['type'],
                              ],
                              kwargs=kwargs)

    def _remove_representation(self, component=0, repr_index=0):
        self._remote_call('removeRepresentation',
                          target='Widget',
                          args=[component, repr_index])

    def _remove_representations_by_name(self, repr_name, component=0):
        self._remote_call('removeRepresentationsByName',
                          target='Widget',
                          args=[repr_name, component])

    def _update_representations_by_name(self, repr_name, component=0, **kwargs):
        kwargs = _camelize_dict(kwargs)
        self._remote_call('updateRepresentationsByName',
                          target='Widget',
                          args=[repr_name, component],
                          kwargs=kwargs)

    def _display_repr(self, component=0, repr_index=0, name=None):
        c = 'c' + str(component)
        r = str(repr_index)

        try:
            name = self._ngl_repr_dict[c][r]['type']
        except KeyError:
            name = ''

        return RepresentationControl(self, component, repr_index, name=name)

    def clear(self, *args, **kwargs):
        '''shortcut of `clear_representations`
        '''
        self.clear_representations(*args, **kwargs)

    def clear_representations(self, component=0):
        '''clear all representations for given component

        Parameters
        ----------
        component : int, default 0 (first model)
        '''
        self._remote_call("removeAllRepresentations",
                          target='compList',
                          kwargs={'component_index': component})

    @_update_url
    def _add_shape(self, shapes, name='shape'):
        """add shape objects

        Parameters
        ----------
        shapes : list of tuple
        name : str, default 'shape'

        Notes
        -----
        Supported shape: 'mesh', 'sphere', 'ellipsoid', 'cylinder', 'cone', 'arrow'.

        See also
        --------
        {ngl_url}
        """

        self._remote_call('addShape',
                          target='Widget',
                          args=[name, shapes],
                          fire_embed=True)

        cid = str(uuid.uuid4())
        self._ngl_component_ids.append(cid)

        from .utils import py_utils
        comp_name = py_utils.get_name(self.shape)
        self._ngl_component_names.append(comp_name)

        self._update_component_auto_completion()
        return ComponentViewer(self, cid)

    @_update_url
    def add_representation(self, repr_type, selection='all', **kwargs):
        '''Add structure representation (cartoon, licorice, ...) for given atom selection.

        Parameters
        ----------
        repr_type : str
            type of representation. Please see {ngl_url} for further info.
        selection : str or 1D array (atom indices) or any iterator that returns integer, default 'all'
            atom selection
        **kwargs: additional arguments for representation

        Example
        -------
        >>> import nglview as nv
        >>> w = nv.demo()
        >>> w.add_representation('cartoon', selection='protein', color='blue')
        >>> w.add_representation('licorice', selection=[3, 8, 9, 11], color='red')
        >>> w # doctest: +SKIP
        '''
        if repr_type == 'surface':
            if 'useWorker' not in kwargs:
                kwargs['useWorker'] = False

        repr_type = repr_type.strip()
        selection = seq_to_string(selection).strip()

        kwargs2 = _camelize_dict(kwargs)

        if 'component' in kwargs2:
            component = kwargs2.pop('component')
        else:
            component = 0

        for k, v in kwargs2.items():
            try:
                kwargs2[k] = v.strip()
            except AttributeError:
                kwargs2[k] = v

        d = {'params': {'sele': selection}}
        d['type'] = repr_type
        d['params'].update(kwargs2)

        params = d['params']
        params.update({'component_index': component})
        self._remote_call('addRepresentation',
                          target='compList',
                          args=[
                              d['type'],
                          ],
                          kwargs=params)

    # -- Component management --

    def add_structure(self, structure, **kwargs):
        '''add structure to view

        Parameters
        ----------
        structure : nglview.Structure object
        '''
        if not isinstance(structure, Structure):
            raise ValueError(f'{structure} is not an instance of Structure')
        self._load_data(structure, **kwargs)
        self._ngl_component_ids.append(structure.id)
        if self.n_components > 1:
            self.center_view(component=len(self._ngl_component_ids) - 1)
        self._update_component_auto_completion()
        return self[-1]

    def add_trajectory(self, trajectory, **kwargs):
        '''add new trajectory to `view`

        Parameters
        ----------
        trajectory: nglview.Trajectory or its derived class or
            a supported object
        '''
        backends = BACKENDS

        package_name = trajectory.__module__.split('.')[0]

        if package_name in backends:
            trajectory = backends[package_name](trajectory)
        else:
            trajectory = trajectory

        self._load_data(trajectory, **kwargs)
        setattr(trajectory, 'shown', True)
        self._trajlist.append(trajectory)
        self._update_max_frame()
        self._ngl_component_ids.append(trajectory.id)
        self._update_component_auto_completion()
        return self[-1]

    def add_pdbid(self, pdbid, **kwargs):
        '''add new Structure view by fetching pdb id from rcsb

        Examples
        --------
        >>> import nglview
        >>> view = nglview.NGLWidget()
        >>> c = view.add_pdbid('1tsu')
        '''
        return self.add_component(f'rcsb://{pdbid}.pdb', **kwargs)

    def add_component(self, filename, **kwargs):
        '''add component from file/trajectory/structure

        Parameters
        ----------
        filename : str or Trajectory or Structure or their derived class or url
        **kwargs : additional arguments, optional
        '''
        try:
            package_name = filename.__module__.split('.')[0]
        except (TypeError, AttributeError):
            pass
        else:
            if package_name in BACKENDS:
                filename = BACKENDS[package_name](filename)

        self._load_data(filename, **kwargs)
        self._ngl_component_ids.append(str(uuid.uuid4()))
        self._update_component_auto_completion()
        return self[-1]

    def _load_data(self, obj, **kwargs):
        kwargs = _camelize_dict(kwargs)

        try:
            is_url = FileManager(obj).is_url
        except NameError:
            is_url = False

        if 'defaultRepresentation' not in kwargs:
            kwargs['defaultRepresentation'] = True

        if is_url:
            self._load_data_from_url(obj, kwargs)
        else:
            self._load_data_from_object(obj, kwargs)

    def _load_data_from_url(self, url, kwargs):
        args = [{'type': 'url', 'data': url, 'binary': False}]
        self._remote_call("loadFile", target='Stage', args=args, kwargs=kwargs)

    def _load_data_from_object(self, obj, kwargs):
        from .utils import py_utils
        if hasattr(obj, 'get_structure_string'):
            blob, ext, binary = self._get_structure_string_data(obj)
        else:
            blob, ext, binary, use_filename = self._get_file_manager_data(obj, kwargs)

        if binary and not use_filename:
            blob = base64.b64encode(blob).decode('utf8')

        args = [{'type': 'blob', 'data': blob, 'binary': binary}]
        kwargs['ext'] = ext
        name = py_utils.get_name(obj, **kwargs)
        self._ngl_component_names.append(name)
        self._remote_call("loadFile", target='Stage', args=args, kwargs=kwargs)

    def _get_structure_string_data(self, obj):
        blob = obj.get_structure_string()
        ext = obj.ext
        binary = False
        return blob, ext, binary

    def _get_file_manager_data(self, obj, kwargs):
        fh = FileManager(obj, ext=kwargs.get('ext'), compressed=kwargs.get('compressed'))
        blob = fh.read(force_buffer=True)
        if fh.ext is None:
            raise ValueError('must provide extension')
        ext = fh.ext
        binary = fh.is_binary
        use_filename = fh.use_filename
        return blob, ext, binary, use_filename

    def remove_component(self, c):
        """remove component by its uuid.

        Parameters
        ----------
        c : Union[int, ComponentViewer]
        """
        if isinstance(c, ComponentViewer):
            component_id = c.id
            c._view = None
        else:
            component_id = c
        self._clear_component_auto_completion()
        if self._trajlist:
            for traj in self._trajlist:
                if traj.id == component_id:
                    self._trajlist.remove(traj)
        component_index = self._ngl_component_ids.index(component_id)
        self._ngl_component_ids.remove(component_id)
        self._ngl_component_names.pop(component_index)

        self._remote_call('removeComponent',
                          target='Stage',
                          args=[
                              component_index,
                          ])

        self._update_component_auto_completion()

    # -- Visibility --

    def _get_traj_by_id(self, itsid):
        for traj in self._trajlist:
            if traj.id == itsid:
                return traj
        return None

    def hide(self, indices):
        """set invisibility for given component/structure/trajectory (by their indices)
        """
        traj_ids = {traj.id for traj in self._trajlist}

        for index in indices:
            comp_id = self._ngl_component_ids[index]
            if comp_id in traj_ids:
                traj = self._get_traj_by_id(comp_id)
                traj.shown = False
            self._remote_call("setVisibility",
                              target='compList',
                              args=[
                                  False,
                              ],
                              kwargs={'component_index': index})

    def show(self, **kwargs):
        """shortcut of `show_only`
        """
        self.show_only(**kwargs)

    def show_only(self, indices='all', **kwargs):
        """set visibility for given components (by their indices)

        Parameters
        ----------
        indices : {'all', array-like}, component index, default 'all'
        """
        traj_ids = {traj.id for traj in self._trajlist}

        if indices == 'all':
            indices_ = set(range(self.n_components))
        else:
            indices_ = set(indices)

        for index, comp_id in enumerate(self._ngl_component_ids):
            if comp_id in traj_ids:
                traj = self._get_traj_by_id(comp_id)
            else:
                traj = None
            if index in indices_:
                args = [
                    True,
                ]
                if traj is not None:
                    traj.shown = True
            else:
                args = [
                    False,
                ]
                if traj is not None:
                    traj.shown = False

            self._remote_call("setVisibility",
                              target='compList',
                              args=args,
                              kwargs={'component_index': index},
                              **kwargs)

    # -- View helpers --

    @_deprecated("DEPRECATED: Please use 'center' method")
    def center_view(self, *args, **kwargs):
        self.center(*args, **kwargs)

    def center(self, selection='*', duration=0, component=0, **kwargs):
        """center view for given atom selection
        """
        self._remote_call('autoView',
                          target='compList',
                          args=[selection, duration],
                          kwargs={'component_index': component},
                          **kwargs)

    def download_image(self,
                       filename='screenshot.png',
                       factor=4,
                       antialias=True,
                       trim=False,
                       transparent=False):
        """render and download scene at current frame"""
        params = dict(factor=factor,
                      antialias=antialias,
                      trim=trim,
                      transparent=transparent)
        self._remote_call('_downloadImage',
                          target='Widget',
                          args=[
                              filename,
                          ],
                          kwargs=params)

    # -- Request helpers --

    def _request_repr_parameters(self, component=0, repr_index=0):
        if self.n_components > 0:
            self._remote_call('requestReprParameters',
                              target='Widget',
                              args=[component, repr_index])

    def _js_console(self):
        self.send(dict(type='get', data='any'))

    def _get_full_params(self):
        self.send(dict(type='get', data='parameters'))

    # -- Auto-completion helpers --

    def _clear_component_auto_completion(self):
        for index, _ in enumerate(self._ngl_component_ids):
            name = 'component_' + str(index)
            delattr(self, name)

    def _update_component_auto_completion(self):
        trajids = [traj.id for traj in self._trajlist]

        for index, cid in enumerate(self._ngl_component_ids):
            comp = ComponentViewer(self, cid)
            name = 'component_' + str(index)
            setattr(self, name, comp)

            if cid in trajids:
                traj_name = 'trajectory_' + str(trajids.index(cid))
                setattr(self, traj_name, comp)

    def _dry_run(self, func, *args, **kwargs):
        from .widget import _dry_run
        return _dry_run(self, func, *args, **kwargs)

    # -- Container protocol --

    def __getitem__(self, index):
        """return ComponentViewer
        """
        from .utils import py_utils
        postive_index = py_utils.get_positive_index(
            index, len(self._ngl_component_ids))
        return ComponentViewer(self, self._ngl_component_ids[postive_index])

    def __iter__(self):
        """return ComponentViewer
        """
        for i, _ in enumerate(self._ngl_component_ids):
            yield self[i]
