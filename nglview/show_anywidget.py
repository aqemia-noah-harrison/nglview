"""Convenience ``show_*`` functions that return :class:`NGLAnyWidget` instances.

These mirror the functions in :mod:`nglview.show` but produce an anywidget-based
widget suitable for marimo and other anywidget hosts.
"""

from io import StringIO

from . import datafiles
from .adaptor import (ASEStructure, ASETrajectory, BiopythonStructure,
                      FileStructure, HTMDTrajectory, IODataStructure,
                      IOTBXStructure, MDAnalysisTrajectory, MDTrajTrajectory,
                      OpenbabelStructure, ParmEdTrajectory, PdbIdStructure,
                      ProdyStructure, ProdyTrajectory, PyTrajTrajectory,
                      QCElementalStructure, RosettaStructure,
                      SchrodingerStructure, SchrodingerTrajectory,
                      RdkitStructure, TextStructure)
from .widget_anywidget import NGLAnyWidget

__all__ = [
    'demo',
    'show_pdbid',
    'show_url',
    'show_text',
    'show_ase',
    'show_asetraj',
    'show_structure_file',
    'show_file',
    'show_simpletraj',
    'show_mdtraj',
    'show_pytraj',
    'show_mdanalysis',
    'show_parmed',
    'show_rdkit',
    'show_htmd',
    'show_biopython',
    'show_schrodinger',
    'show_pymatgen',
    'show_iodata',
    'show_iotbx',
    'show_qcelemental',
    'show_openbabel',
    'show_psi4',
    'show_rosetta',
    'show_prody',
]


def show_pdbid(pdbid, **kwargs):
    structure = PdbIdStructure(pdbid)
    return NGLAnyWidget(structure, **kwargs)


def show_url(url, **kwargs):
    kwargs2 = {k: v for k, v in kwargs.items()}
    view = NGLAnyWidget()
    view.add_component(url, **kwargs2)
    return view


def show_text(text, **kwargs):
    structure = TextStructure(text)
    return NGLAnyWidget(structure, **kwargs)


def show_ase(ase_atoms, **kwargs):
    structure = ASEStructure(ase_atoms)
    return NGLAnyWidget(structure, **kwargs)


def show_asetraj(ase_traj, **kwargs):
    trajectory = ASETrajectory(ase_traj)
    return NGLAnyWidget(trajectory, **kwargs)


def show_structure_file(path, **kwargs):
    structure = FileStructure(path)
    return NGLAnyWidget(structure, **kwargs)


def show_file(path, **kwargs):
    view = NGLAnyWidget()
    view.add_component(path, **kwargs)
    return view


def show_simpletraj(traj, **kwargs):
    return NGLAnyWidget(traj, **kwargs)


def show_mdtraj(mdtraj_trajectory, **kwargs):
    structure_trajectory = MDTrajTrajectory(mdtraj_trajectory)
    return NGLAnyWidget(structure_trajectory, **kwargs)


def show_pytraj(pytraj_trajectory, **kwargs):
    trajlist = pytraj_trajectory if isinstance(pytraj_trajectory,
                                               (list, tuple)) else [
                                                   pytraj_trajectory,
                                               ]
    trajlist = [PyTrajTrajectory(traj) for traj in trajlist]
    return NGLAnyWidget(trajlist, **kwargs)


def show_mdanalysis(atomgroup, **kwargs):
    structure_trajectory = MDAnalysisTrajectory(atomgroup)
    return NGLAnyWidget(structure_trajectory, **kwargs)


def show_parmed(parmed_structure, **kwargs):
    structure_trajectory = ParmEdTrajectory(parmed_structure)
    return NGLAnyWidget(structure_trajectory, **kwargs)


def show_rdkit(rdkit_mol, **kwargs):
    ext = kwargs.pop("fmt", "pdb")
    conf_id = kwargs.pop("conf_id", -1)
    struc = RdkitStructure(rdkit_mol, ext=ext, conf_id=conf_id)
    return NGLAnyWidget(struc, **kwargs)


def show_htmd(mol, **kwargs):
    structure_trajectory = HTMDTrajectory(mol)
    return NGLAnyWidget(structure_trajectory, **kwargs)


def show_biopython(entity, **kwargs):
    entity = BiopythonStructure(entity)
    return NGLAnyWidget(entity, **kwargs)


def show_schrodinger(mol, traj=None, **kwargs):
    if traj is None:
        structure_trajectory = SchrodingerStructure(mol)
    else:
        structure_trajectory = SchrodingerTrajectory(mol, traj)
    return NGLAnyWidget(structure_trajectory, **kwargs)


def show_pymatgen(struct, **kwargs):
    from pymatgen.io.ase import AseAtomsAdaptor
    return show_ase(AseAtomsAdaptor().get_atoms(struct))


def show_iodata(obj, **kwargs):
    return NGLAnyWidget(IODataStructure(obj), **kwargs)


def show_iotbx(mol, **kwargs):
    structure = IOTBXStructure(mol)
    return NGLAnyWidget(structure, **kwargs)


def show_qcelemental(obj, **kwargs):
    return NGLAnyWidget(QCElementalStructure(obj), **kwargs)


def show_openbabel(obj, **kwargs):
    return NGLAnyWidget(OpenbabelStructure(obj), **kwargs)


def show_psi4(obj, **kwargs):
    return NGLAnyWidget(QCElementalStructure(obj), **kwargs)


def show_rosetta(pose, **kwargs):
    structure = RosettaStructure(pose)
    return NGLAnyWidget(structure, **kwargs)


def show_prody(obj, **kwargs):
    import prody
    if isinstance(obj, prody.Ensemble):
        view_obj = ProdyTrajectory(obj)
    else:
        view_obj = ProdyStructure(obj)
    return NGLAnyWidget(view_obj, **kwargs)


def demo(*args, **kwargs):
    return show_structure_file(datafiles.PDB, *args, **kwargs)
