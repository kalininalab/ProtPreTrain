from pathlib import Path
from typing import Union

import torch

ONE_TO_THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "MASK",
}

THREE_TO_ONE = {v: k for k, v in ONE_TO_THREE.items()}

THREE_TO_CODE = {v: i for i, (k, v) in enumerate(ONE_TO_THREE.items())}

CODE_TO_THREE = {v: k for k, v in THREE_TO_CODE.items()}


def aminoacids(value: Union[str, int], target: str) -> Union[str, int]:
    """Converts between one-letter, three-letter, and code representations of amino acids."""
    if isinstance(value, str):
        value = value.upper()
    # PDB oddities: selenocysteine is cysteine, pyrrolysine lysine, unknown and ambiguous residues are X
    value = {"SEC": "CYS", "PYL": "LYS", "UNK": "X", "ASX": "X", "GLX": "X"}.get(value, value)
    if target == "one":
        if len(value) == 1:
            return value
        elif len(value) == 3:
            return THREE_TO_ONE[value]
    elif target == "three":
        if isinstance(value, int):
            return CODE_TO_THREE[value]
        elif len(value) == 3:
            return value
        elif len(value) == 1:
            return ONE_TO_THREE[value]
    elif target == "code":
        if len(value) == 3:
            return THREE_TO_CODE[value]
        elif len(value) == 1:
            return THREE_TO_CODE[ONE_TO_THREE[value]]
    else:
        raise ValueError("Target must be one of ['one', 'three', 'code']")
    raise ValueError(f"cannot convert {value!r} to {target!r}")


class Residue:
    """One CA atom: residue name and coordinates."""

    def __init__(self, name: str, x: float, y: float, z: float):
        self.name = name.lower()
        self.x = x
        self.y = y
        self.z = z

    @classmethod
    def from_pdb_line(cls, line: str):
        return cls(
            name=line[17:20].strip(),
            x=float(line[30:38]),
            y=float(line[38:46]),
            z=float(line[46:54]),
        )


class ProtStructure:
    """Protein structure class."""

    def __init__(self, input_data: Union[str, Path]) -> None:
        self.residues = []
        content = Path(input_data).read_text() if check_path_valid(input_data) else input_data
        self.parse_pdb(content)

    def parse_pdb(self, content: str) -> None:
        """Parse the CA atoms of PDB text; of an NMR ensemble only the first model."""
        for line in content.splitlines():
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                self.residues.append(Residue.from_pdb_line(line))

    def get_coords(self) -> torch.Tensor:
        """Get coordinates of all atoms"""
        coords = [[res.x, res.y, res.z] for res in self.residues]
        return torch.tensor(coords)

    def get_graph(self) -> dict:
        """Get a point cloud representation of a protein."""
        nodes = []
        pos = []
        for res in self.residues:
            nodes.append(aminoacids(res.name, "code"))
            pos.append([res.x, res.y, res.z])
        return dict(x=torch.tensor(nodes), pos=torch.tensor(pos))

    def get_sequence(self) -> str:
        """Get sequence of a protein"""
        return "".join([aminoacids(res.name, "one") for res in self.residues])

    def __len__(self):
        return len(self.residues)


def check_path_valid(path: str, max_path_length: int = 512):
    """Whether ``path`` is an existing file (long strings are PDB text, not paths)."""
    if len(path) > max_path_length:
        return False
    p = Path(path)
    return p.is_file()
