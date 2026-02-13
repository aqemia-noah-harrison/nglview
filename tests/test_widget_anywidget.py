"""Tests for NGLAnyWidget — anywidget-based NGL viewer.

These mirror critical tests from test_widget.py to ensure the mixin-based
NGLAnyWidget behaves identically to NGLWidget for core functionality.
"""

import numpy as np
import pytest
from numpy.testing import assert_almost_equal as aa_eq

from nglview.widget_anywidget import NGLAnyWidget
from nglview.show_anywidget import (
    show_structure_file, show_text, show_url, demo
)
from nglview.utils.test_utils import get_mocked_traj
from nglview import datafiles


def default_view():
    view = NGLAnyWidget()
    view.add_trajectory(get_mocked_traj())
    return view


def test_instantiation():
    """Basic instantiation with no arguments."""
    w = NGLAnyWidget()
    assert w.frame == 0
    assert w.loaded is False
    assert w.max_frame == 0
    assert w.background == 'white'
    assert w._camera_str == 'orthographic'


def test_instantiation_with_trajectory():
    """Instantiation with a trajectory."""
    traj = get_mocked_traj()
    w = NGLAnyWidget(traj)
    assert w.max_frame == traj.n_frames - 1
    assert len(w._trajlist) == 1
    assert len(w._ngl_component_ids) == 1


def test_instantiation_with_parameters():
    """Instantiation with parameters."""
    traj = get_mocked_traj()
    w = NGLAnyWidget(traj, parameters=dict(background_color='black'))
    assert w.max_frame == traj.n_frames - 1


def test_instantiation_with_representations():
    """Instantiation with custom representations."""
    traj = get_mocked_traj()
    reps = [dict(type='cartoon', params={})]
    w = NGLAnyWidget(traj, representations=reps)
    assert w.max_frame == traj.n_frames - 1


def test_coordinates_dict():
    """Frame change triggers coordinate update via observer."""
    traj = get_mocked_traj()
    view = NGLAnyWidget(traj)
    view.frame = 1
    coords = view._coordinates_dict[0]
    aa_eq(coords, traj.get_coordinates(1))

    view.frame = 3
    coords = view._coordinates_dict[0]
    aa_eq(coords, traj.get_coordinates(3))


def test_set_coordinates():
    """Direct set_coordinates with binary buffer encoding."""
    view = default_view()
    arr = np.array([[1.0, 2.0, 3.0]], dtype='f4')
    view.set_coordinates({0: arr})
    aa_eq(view._coordinates_dict[0], arr)


def test_add_trajectory():
    """Adding a trajectory updates max_frame and component IDs."""
    view = NGLAnyWidget()
    traj = get_mocked_traj()
    view.add_trajectory(traj)
    assert view.max_frame == traj.n_frames - 1
    assert len(view._trajlist) == 1
    assert len(view._ngl_component_ids) == 1


def test_add_structure():
    """Adding a structure works."""
    from nglview.adaptor import FileStructure
    view = NGLAnyWidget()
    structure = FileStructure(datafiles.PDB)
    view.add_structure(structure)
    assert len(view._ngl_component_ids) == 1


def test_remote_call():
    """_remote_call produces correct message format."""
    view = NGLAnyWidget()
    msg = view._get_remote_call_msg(
        'loadFile', target='Stage', args=[{'type': 'blob', 'data': 'test'}],
        kwargs={'ext': 'pdb'}
    )
    assert msg['type'] == 'call_method'
    assert msg['methodName'] == 'loadFile'
    assert msg['target'] == 'Stage'
    assert msg['args'] == [{'type': 'blob', 'data': 'test'}]
    assert msg['kwargs'] == {'ext': 'pdb'}


def test_representations():
    """Setting representations."""
    view = default_view()
    view.add_representation('cartoon', selection='protein')
    view.add_representation('licorice', selection='*')
    view.clear_representations()


def test_update_representation():
    """Updating representation parameters."""
    view = default_view()
    view.update_representation(component=0, repr_index=0, opacity=0.5)


def test_remove_component():
    """Adding and removing components."""
    view = NGLAnyWidget()
    traj = get_mocked_traj()
    view.add_trajectory(traj)
    assert len(view._ngl_component_ids) == 1
    view.remove_component(traj.id)
    assert len(view._ngl_component_ids) == 0


def test_show_structure_file():
    """show_structure_file returns NGLAnyWidget."""
    view = show_structure_file(datafiles.PDB)
    assert isinstance(view, NGLAnyWidget)
    assert len(view._ngl_component_ids) == 1


def test_show_text():
    """show_text returns NGLAnyWidget."""
    view = show_text('ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N')
    assert isinstance(view, NGLAnyWidget)


def test_demo():
    """demo returns NGLAnyWidget."""
    view = demo()
    assert isinstance(view, NGLAnyWidget)
    assert len(view._ngl_component_ids) == 1


def test_camera_property():
    """Camera property get/set."""
    view = NGLAnyWidget()
    assert view.camera == 'orthographic'
    view.camera = 'perspective'
    assert view.camera == 'perspective'


def test_background_observer():
    """Background change triggers stage parameter update."""
    view = default_view()
    # Just verify no error is raised
    view._update_background_color(change=dict(new='black'))


def test_on_loaded():
    """on_loaded callback fires."""
    view = default_view()
    # Test both True and False
    view.on_loaded(change=dict(new=True))
    view.on_loaded(change=dict(new=False))


def test_handle_messages():
    """Message dispatch works correctly."""
    view = default_view()

    # request_frame
    msg = dict(type='request_frame', data=dict())
    view._handle_nglview_custom_msg(None, msg, [])

    # repr_parameters
    msg = dict(type='repr_parameters', data=dict(name='hello'))
    view._handle_nglview_custom_msg(None, msg, [])

    # request_loaded
    msg = dict(type='request_loaded', data=True)
    view._handle_nglview_custom_msg(None, msg, [])
    assert view.loaded is True

    # async_message
    msg = {'type': 'async_message', 'data': 'ok'}
    view._handle_nglview_custom_msg(None, msg, [])

    # stage_parameters
    msg = dict(type='stage_parameters', data=dict())
    view._handle_nglview_custom_msg(None, msg, [])


def test_trajectory_show_hide():
    """Showing/hiding trajectories affects coordinate sending."""
    view = default_view()
    traj = view._trajlist[0]
    assert traj.shown is True

    view.hide([0])
    assert traj.shown is False

    view.show_only([0])
    assert traj.shown is True


def test_trim_messages():
    """_trim_message removes paired loadFile/removeComponent messages."""
    view = NGLAnyWidget()
    messages = [
        {'methodName': 'loadFile', 'args': [{}], 'kwargs': {}},
        {'methodName': 'loadFile', 'args': [{}], 'kwargs': {}},
        {'methodName': 'removeComponent', 'args': [1], 'kwargs': {}},
    ]
    trimmed = view._trim_message(messages)
    assert len(trimmed) == 1


def test_ngl_msg_archive():
    """Messages are archived for serialization."""
    view = NGLAnyWidget()
    traj = get_mocked_traj()
    view.add_trajectory(traj)
    assert len(view._ngl_msg_archive) > 0


def test_queuing_messages():
    """Messages queue before loaded, dispatch after."""
    view = default_view()
    assert view.loaded is False
    # Messages should be queued
    assert len(view._callbacks_before_loaded) > 0

    # Simulate loaded
    view.loaded = True
    view._fire_callbacks(view._callbacks_before_loaded)


def test_component_viewer():
    """Indexing returns ComponentViewer."""
    from nglview.component import ComponentViewer
    view = default_view()
    c = view[0]
    assert isinstance(c, ComponentViewer)


def test_iter():
    """Iteration over components."""
    from nglview.component import ComponentViewer
    view = default_view()
    for c in view:
        assert isinstance(c, ComponentViewer)
