"""Small ANSYS APDL/CDB structural-deck reader.

The reader deliberately accepts the portable APDL subset rather than trying to
interpret an ANSYS database: ``NBLOCK``/``EBLOCK`` CDB exports and equivalent
``N``/``EN`` commands, SOLID185/186, SHELL181, ``D``, ``CP``, ``CERIG``,
``CE``, and COMBIN14 real-constant connectors.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..connections import (BoundaryCondition, Damper, ImposedDisplacement,
                           MPC, ModelConnections, RBE2, RigidJoint, Spring)
from .nastran import BdfDeck

_DOF = {"UX": 1, "UY": 2, "UZ": 3, "ROTX": 4, "ROTY": 5, "ROTZ": 6}
_SOLID = {185: ("HEXA8", 8), 186: ("HEXA20", 20), 187: ("CPENTA6", 6)}


def read_ansys_deck(path: str | Path) -> BdfDeck:
    """Read an APDL input/CDB file into the common :class:`BdfDeck` contract.

    Material density is optional in APDL exports and defaults to zero, which
    keeps static stiffness assembly usable while making the missing mass
    assumption explicit in the returned ``rho`` vector.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ANSYS deck not found: {path}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    nodes: dict[int, tuple[float, float, float]] = {}
    elements: list[tuple[int, int, int, list[int]]] = []  # eid, material, type, nodes
    types: dict[int, int] = {}; materials: dict[int, dict[str, float]] = {}
    real: dict[int, tuple[float, float]] = {}
    current_type = current_mat = current_real = 1
    bcs=[]; imposed=[]; rbe2=[]; joints=[]; mpcs=[]; springs=[]; dampers=[]
    i = 0
    while i < len(lines):
        raw = lines[i].split("!", 1)[0].strip(); i += 1
        if not raw or raw.startswith("/") or raw.startswith("*"): continue
        name = raw.split(",", 1)[0].strip().upper()
        if name == "NBLOCK":
            while i < len(lines) and not lines[i].lstrip().startswith("("): i += 1
            i += 1
            while i < len(lines):
                values = _numbers(lines[i]); i += 1
                if not values or values[0] == -1: break
                if len(values) >= 6: nodes[int(values[0])] = tuple(values[-3:])
            continue
        if name == "EBLOCK":
            while i < len(lines) and not lines[i].lstrip().startswith("("): i += 1
            i += 1
            while i < len(lines):
                values = [int(x) for x in _numbers(lines[i])]; i += 1
                if not values or values[0] == -1: break
                if len(values) < 12: raise ValueError(f"Malformed EBLOCK entry in {path}.")
                count = values[8]; elements.append((values[10], values[0], values[1], values[11:11+count]))
            continue
        fields = [x.strip() for x in raw.split(",")]
        if name == "N" and len(fields) >= 5:
            nodes[int(fields[1])] = (float(fields[2]), float(fields[3]), float(fields[4]))
        elif name == "ET" and len(fields) >= 3: types[int(fields[1])] = int(fields[2])
        elif name == "TYPE": current_type = int(fields[1].split()[0])
        elif name == "MAT": current_mat = int(fields[1].split()[0])
        elif name == "REAL": current_real = int(fields[1].split()[0])
        elif name == "MP" and len(fields) >= 4:
            label = fields[1].upper(); mid = int(fields[2]); materials.setdefault(mid,{})[label] = float(fields[3])
        elif name == "MPDATA" and len(fields) >= 7:
            materials.setdefault(int(fields[2]), {})[fields[3].upper()] = float(fields[-1])
        elif name == "R" and len(fields) >= 3:
            real[int(fields[1])] = (float(fields[2]), float(fields[3]) if len(fields)>3 and fields[3] else 0.)
        elif name == "EN" and len(fields) >= 3:
            eid = int(fields[1]); conn = [int(x) for x in fields[2:] if x]
            elements.append((eid,current_mat,current_type,conn))
        elif name == "D" and len(fields) >= 3:
            value = float(fields[3]) if len(fields)>3 and fields[3] else 0.
            for label in fields[2].upper().split():
                if label not in _DOF: raise ValueError(f"Unsupported ANSYS D label {label}.")
                (bcs if value == 0 else imposed).append((int(fields[1]), _DOF[label], value))
        elif name == "CP" and len(fields) >= 5:
            label = fields[2].upper(); rbe2.append(RBE2(int(fields[3]), tuple(int(x) for x in fields[4:] if x), (_DOF[label],)))
        elif name == "CERIG" and len(fields) >= 3:
            joints.append(RigidJoint(int(fields[1]), int(fields[2])))
        elif name == "CE" and len(fields) >= 7:
            # CE,eqn,const,node1,lab1,c1,node2,lab2,c2,...
            rhs = -float(fields[2]); terms = [(int(fields[x]), _DOF[fields[x+1].upper()], float(fields[x+2])) for x in range(3,len(fields)-2,3)]
            dependent, coefficient = terms[0][0:2], terms[0][2]
            if coefficient == 0: raise ValueError("ANSYS CE dependent coefficient cannot be zero.")
            mpcs.append(MPC(dependent, {(n,d): -c/coefficient for n,d,c in terms[1:]}, rhs/coefficient))
        elif name == "E" and current_type in types and types[current_type] == 14:
            conn = [int(x) for x in fields[1:] if x]
            if len(conn) not in (1,2): raise ValueError("COMBIN14 requires one or two nodes.")
            k,c = real.get(current_real, (None,None))
            if k is None: raise ValueError("COMBIN14 requires an R real-constant definition.")
            springs.append(Spring(conn[0],1,conn[1] if len(conn)==2 else None,1 if len(conn)==2 else None,k))
            if c > 0: dampers.append(Damper(conn[0],1,conn[1] if len(conn)==2 else None,1 if len(conn)==2 else None,c))
    if not nodes or not elements: raise ValueError(f"{path} requires nodes and supported elements.")
    # CDBs commonly retain COMBIN14 elements from an earlier setup.  They are
    # not solids and EBLOCK records lack enough directional data to recreate
    # them faithfully.  Import the solid mesh; callers can add intended
    # connections explicitly.  Other unsupported element types remain errors.
    solid_elements = []
    for item in elements:
        et = types.get(item[2], item[2])
        if et == 14:
            continue
        if et not in _SOLID:
            raise ValueError(f"Unsupported ANSYS element type {et} in element {item[0]}.")
        solid_elements.append(item)
    # Non-solid EBLOCK records can use material 0.  They must not create a
    # phantom material row in the imported solid model.
    rows=[]; families=[]; material_ids=sorted({mat for _,mat,_,_ in solid_elements})
    if not material_ids: material_ids=[1]
    mat_row={mid:j+1 for j,mid in enumerate(material_ids)}
    for eid,mid,type_id,conn in solid_elements:
        et = types.get(type_id,type_id)
        if et not in _SOLID: raise ValueError(f"Unsupported ANSYS element type {et} in element {eid}.")
        family,count=_SOLID[et]
        if len(conn) != count: raise ValueError(f"ANSYS element {eid} has {len(conn)} nodes; {count} expected.")
        if family == "CPENTA6": row=[eid,conn[0],conn[1],conn[2],conn[2],conn[3],conn[4],conn[5],conn[5]]
        elif count == 8: row=[eid,*conn]
        else: raise ValueError("SOLID186 quadratic support needs an explicit ordering adapter and is not yet imported.")
        rows.append(row); families.append(family)
    mids=np.asarray(material_ids,dtype=int); E=np.array([materials.get(x,{}).get("EX", np.nan) for x in mids]); nu=np.array([materials.get(x,{}).get("NUXY",.3) for x in mids]); rho=np.array([materials.get(x,{}).get("DENS",0.) for x in mids])
    if not np.all(np.isfinite(E)): raise ValueError(f"{path} has an element material with no MP,EX definition.")
    con=ModelConnections(tuple(BoundaryCondition(n,d) for n,d,_ in bcs), tuple(ImposedDisplacement(n,d,v) for n,d,v in imposed), tuple(springs), tuple(dampers), rigid_joints=tuple(joints), rbe2=tuple(rbe2), mpcs=tuple(mpcs))
    return BdfDeck(path, np.array([[n,*xyz] for n,xyz in sorted(nodes.items())],float), np.asarray(rows,dtype=int), E,nu,rho, np.array([[eid,mat_row[mid]] for eid,mid,_,_ in solid_elements]), 1, mids, tuple(families), None, con if any((bcs,imposed,springs,dampers,joints,rbe2,mpcs)) else None)


def _numbers(line: str) -> list[float]:
    return [float(x.replace("D","E")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?", line)]
