"""Allen Mouse Brain CCFv3 annotation and region mapping.

The study uses the Allen Mouse Brain Common Coordinate Framework (CCFv3,
Wang et al., Cell 2020) to assign each axon's soma to an anatomical region.
This module reads the annotation volume and the matching structure hierarchy,
then maps coordinates in micrometres to region identifiers and acronyms.

The implementation follows the mapping convention in the reference analysis:

* the annotation volume uses ``[x, y, z]`` indexing;
* a coordinate is converted with ``floor(coordinate / spacing)``;
* if that voxel is unlabelled (value 0), the rounded voxel is tried;
* if the rounded voxel is also unlabelled, the configured fallback region
  (root, id 997 in CCFv3) is used;
* coordinates outside the volume map to id ``-1`` and acronym ``out_of_root``.

The annotation ids in the study's modified CCFv3 volume are not necessarily
the stock Allen ids.  The structure table *must* come from the same release as
the annotation volume; the module therefore performs no id remapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "CCFAtlas",
    "CCFRegion",
    "DEFAULT_FALLBACK_REGION_ID",
    "DEFAULT_MAJOR_REGION_ACRONYMS",
    "OUT_OF_BOUNDS_ACRONYM",
    "OUT_OF_BOUNDS_ID",
    "read_ccf_annotation",
    "read_ccf_structures",
]

DEFAULT_CCF_SPACING = (10.0, 10.0, 10.0)
DEFAULT_FALLBACK_REGION_ID = 997
OUT_OF_BOUNDS_ID = -1
OUT_OF_BOUNDS_ACRONYM = "out_of_root"

# Major classes reported in the manuscript's dataset table.
DEFAULT_MAJOR_REGION_ACRONYMS = (
    "Isocortex",
    "OLF",
    "HPF",
    "CTXsp",
    "CNU",
    "HY",
    "HB",
    "TH",
)

_UNSET = object()


@dataclass(frozen=True)
class CCFRegion:
    """One structure in the CCFv3 hierarchy."""

    id: int
    acronym: str
    name: str = ""
    parent_id: int | None = None


def read_ccf_annotation(
    annotation_path: str | Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a CCFv3 annotation volume.

    NRRD is the format distributed by the Allen Institute.  A plain ``.npy``
    array is accepted as a convenience for tests and derived volumes; in that
    case the returned header is empty.
    """
    path = Path(annotation_path)
    if not path.is_file():
        raise FileNotFoundError(f"CCF annotation not found: {path}")

    if path.suffix.lower() == ".npy":
        data = np.load(path)
        header: dict[str, Any] = {}
    else:
        # pynrrd is the package used by the pcskt_vis reference environment.
        try:
            import nrrd
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "pynrrd is required to read CCFv3 .nrrd annotations; "
                "install it with `pip install pynrrd`"
            ) from exc
        data, header = nrrd.read(str(path))

    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(
            f"CCF annotation must be 3-D, got shape {data.shape} from {path}"
        )
    return data, dict(header)


def _geometry_from_header(
    header: Mapping[str, Any],
    *,
    default_spacing: Sequence[float] = DEFAULT_CCF_SPACING,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    spacing: tuple[float, float, float] = tuple(
        float(v) for v in default_spacing
    )
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    directions = header.get("space directions")
    if directions is not None:
        matrix = np.asarray(directions, dtype=float)
        if matrix.ndim == 2 and matrix.shape[0] >= 3 and matrix.shape[1] >= 3:
            # CCF volumes are axis aligned; the norm of each direction row is
            # the voxel size along that axis.
            spacing = tuple(
                float(np.linalg.norm(matrix[i, :3])) for i in range(3)
            )
    elif header.get("spacings") is not None:
        values = np.asarray(header["spacings"], dtype=float).reshape(-1)
        if values.size == 3:
            spacing = tuple(float(v) for v in values)

    origin_value = header.get("space origin")
    if origin_value is not None:
        values = np.asarray(origin_value, dtype=float).reshape(-1)
        if values.size == 3:
            origin = tuple(float(v) for v in values)

    if any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError(f"invalid CCF voxel spacing: {spacing}")
    if any(not np.isfinite(v) for v in origin):
        raise ValueError(f"invalid CCF space origin: {origin}")
    return spacing, origin


def _json_records(payload: Any) -> list[dict[str, Any]]:
    """Extract structure records from the JSON shapes used by Allen tools."""
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("CCF structure JSON list must contain objects")
        return list(payload)

    if isinstance(payload, dict):
        # The Allen structure-graph endpoint wraps records under "msg".
        for key in ("msg", "data", "structures", "structure"):
            value = payload.get(key)
            if isinstance(value, list):
                return _json_records(value)
            if isinstance(value, dict):
                return _json_records(value)

        if payload and all(isinstance(value, dict) for value in payload.values()):
            records: list[dict[str, Any]] = []
            for key, value in payload.items():
                record = dict(value)
                record.setdefault("id", key)
                records.append(record)
            return records

    raise ValueError("unsupported CCF structure JSON layout")


def _parent_from_structure_path(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if pd.isna(value):
        return None
    parts = [part for part in str(value).split("/") if part.strip()]
    if len(parts) < 2:
        return None
    try:
        return int(parts[-2])
    except ValueError:
        return None


def _normalise_structures(structures: pd.DataFrame) -> pd.DataFrame:
    table = structures.copy()

    if "id" not in table.columns and "structure_id" in table.columns:
        table = table.rename(columns={"structure_id": "id"})
    if "acronym" not in table.columns and "structure_acronym" in table.columns:
        table = table.rename(columns={"structure_acronym": "acronym"})
    if "parent_structure_id" not in table.columns:
        if "parent_id" in table.columns:
            table = table.rename(columns={"parent_id": "parent_structure_id"})
        elif "structure_id_path" in table.columns:
            table["parent_structure_id"] = table["structure_id_path"].map(
                _parent_from_structure_path
            )
        else:
            table["parent_structure_id"] = pd.NA

    if "id" not in table.columns or "acronym" not in table.columns:
        raise ValueError(
            "CCF structure table needs at least `id` and `acronym` columns; "
            f"found {list(table.columns)}"
        )

    id_values = pd.to_numeric(table["id"], errors="raise")
    if id_values.isna().any():
        raise ValueError("CCF structure table contains empty ids")
    table["id"] = id_values.astype("int64")

    acronyms = table["acronym"].astype("string").str.strip()
    if acronyms.isna().any() or (acronyms == "").any():
        raise ValueError("CCF structure table contains empty acronyms")
    table["acronym"] = acronyms.astype(str)

    if "name" not in table.columns:
        table["name"] = table["acronym"]
    else:
        table["name"] = table["name"].fillna(table["acronym"]).astype(str)

    if "parent_structure_id" not in table.columns:
        table["parent_structure_id"] = pd.NA
    parent_values = pd.to_numeric(
        table["parent_structure_id"], errors="coerce"
    ).astype("Int64")
    table["parent_structure_id"] = parent_values

    if table["id"].duplicated().any():
        duplicates = sorted(
            table.loc[table["id"].duplicated(keep=False), "id"].unique().tolist()
        )
        raise ValueError(f"duplicate CCF structure ids: {duplicates[:10]}")

    # Keep source columns, but put the columns used by the mapper first.
    leading = ["id", "acronym", "name", "parent_structure_id"]
    other = [column for column in table.columns if column not in leading]
    return table[leading + other].reset_index(drop=True)


def read_ccf_structures(structures_path: str | Path) -> pd.DataFrame:
    """Read a CCFv3 structure table from CSV or JSON.

    The normalized table has ``id``, ``acronym``, ``name`` and
    ``parent_structure_id`` columns.  CSV files with the additional Allen
    columns (for example ``structure_id_path`` or ``graph_order``) are
    accepted unchanged.  Allen's structure-graph JSON, including the
    ``{"msg": [...]}`` wrapper, is also accepted.
    """
    path = Path(structures_path)
    if not path.is_file():
        raise FileNotFoundError(f"CCF structure table not found: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        records = _json_records(payload)
        table = pd.DataFrame(records)
    else:
        table = pd.read_csv(path)

    return _normalise_structures(table)


class CCFAtlas:
    """CCFv3 annotation volume plus its structure hierarchy.

    Parameters
    ----------
    annotation:
        A 3-D integer array indexed as ``[x, y, z]``.
    structures:
        A structure table (data frame, CSV path or JSON path) containing at
        least ``id`` and ``acronym``.  ``parent_structure_id`` is needed for
        hierarchy-based major-region assignment.
    spacing:
        Voxel size in micrometres along x, y and z.  Defaults to 10 um, the
        CCFv3 annotation resolution used by the reference analysis.
    origin:
        Physical coordinate of voxel ``(0, 0, 0)`` in micrometres.
    fallback_region_id:
        Region used when both the floor and rounded voxels are unlabelled.
        The reference analysis uses the CCFv3 root, id 997.
    """

    def __init__(
        self,
        annotation: np.ndarray,
        structures: pd.DataFrame | str | Path,
        *,
        spacing: Sequence[float] = DEFAULT_CCF_SPACING,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        fallback_region_id: int | None = DEFAULT_FALLBACK_REGION_ID,
        major_region_acronyms: Iterable[str] = DEFAULT_MAJOR_REGION_ACRONYMS,
    ) -> None:
        annotation = np.asarray(annotation)
        if annotation.ndim != 3:
            raise ValueError(
                f"CCF annotation must be 3-D, got shape {annotation.shape}"
            )
        if not np.issubdtype(annotation.dtype, np.integer):
            if not np.isfinite(annotation).all():
                raise ValueError("CCF annotation contains non-finite values")
            annotation = annotation.astype(np.int64)
        self.annotation = annotation

        spacing_array = np.asarray(tuple(spacing), dtype=float).reshape(-1)
        if spacing_array.size != 3 or (spacing_array <= 0).any():
            raise ValueError(f"spacing must contain three positive values: {spacing}")
        self.spacing = tuple(float(v) for v in spacing_array)

        origin_array = np.asarray(tuple(origin), dtype=float).reshape(-1)
        if origin_array.size != 3:
            raise ValueError(f"origin must contain three values: {origin}")
        self.origin = tuple(float(v) for v in origin_array)

        if isinstance(structures, (str, Path)):
            structures = read_ccf_structures(structures)
        elif not isinstance(structures, pd.DataFrame):
            structures = pd.DataFrame(structures)
        self.structures = _normalise_structures(structures)

        self.fallback_region_id = (
            None if fallback_region_id is None else int(fallback_region_id)
        )
        if isinstance(major_region_acronyms, str):
            major_region_acronyms = (major_region_acronyms,)
        self.major_region_acronyms = frozenset(str(v) for v in major_region_acronyms)

        regions: dict[int, CCFRegion] = {}
        acronym_to_id: dict[str, int] = {}
        for row in self.structures.itertuples(index=False):
            parent = row.parent_structure_id
            parent_id = None if pd.isna(parent) else int(parent)
            region = CCFRegion(
                id=int(row.id),
                acronym=str(row.acronym),
                name=str(row.name),
                parent_id=parent_id,
            )
            regions[region.id] = region
            acronym_to_id.setdefault(region.acronym, region.id)

        self._regions = regions
        self._acronym_to_id = acronym_to_id
        self._children: dict[int, list[int]] = {region_id: [] for region_id in regions}
        for region in regions.values():
            if region.parent_id is not None:
                self._children.setdefault(region.parent_id, []).append(region.id)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_files(
        cls,
        annotation_path: str | Path,
        structures_path: str | Path,
        *,
        spacing: Sequence[float] | None = None,
        origin: Sequence[float] | None = None,
        fallback_region_id: int | None = DEFAULT_FALLBACK_REGION_ID,
        major_region_acronyms: Iterable[str] = DEFAULT_MAJOR_REGION_ACRONYMS,
    ) -> "CCFAtlas":
        """Load an annotation NRRD/NPY and its matching structure table."""
        annotation, header = read_ccf_annotation(annotation_path)
        header_spacing, header_origin = _geometry_from_header(header)
        return cls(
            annotation,
            read_ccf_structures(structures_path),
            spacing=header_spacing if spacing is None else spacing,
            origin=header_origin if origin is None else origin,
            fallback_region_id=fallback_region_id,
            major_region_acronyms=major_region_acronyms,
        )

    # ------------------------------------------------------------------
    # Structure lookup
    # ------------------------------------------------------------------
    @property
    def regions(self) -> tuple[CCFRegion, ...]:
        return tuple(self._regions.values())

    def region(
        self, identifier: int | np.integer | str | CCFRegion
    ) -> CCFRegion | None:
        """Look up a region by id, acronym or ``CCFRegion`` instance."""
        if isinstance(identifier, CCFRegion):
            return self._regions.get(identifier.id)
        if isinstance(identifier, str):
            if identifier in self._acronym_to_id:
                return self._regions.get(self._acronym_to_id[identifier])
            try:
                identifier = int(identifier)
            except ValueError:
                return None
        try:
            return self._regions.get(int(identifier))
        except (TypeError, ValueError):
            return None

    def acronym_for_id(self, region_id: int | np.integer) -> str:
        """Return the acronym for an annotation id.

        Out-of-volume coordinates become ``out_of_root``; ids absent from the
        structure table are represented as ``unknown:<id>`` so that a mismatch
        between the volume and its hierarchy stays visible in outputs.
        """
        region_id = int(region_id)
        if region_id == OUT_OF_BOUNDS_ID:
            return OUT_OF_BOUNDS_ACRONYM
        region = self._regions.get(region_id)
        if region is None:
            return f"unknown:{region_id}"
        return region.acronym

    def parent_region(self, identifier: int | np.integer | str | CCFRegion) -> CCFRegion | None:
        region = self.region(identifier)
        if region is None or region.parent_id is None:
            return None
        return self._regions.get(region.parent_id)

    def child_regions(self, identifier: int | np.integer | str | CCFRegion) -> list[CCFRegion]:
        region = self.region(identifier)
        if region is None:
            return []
        return [self._regions[i] for i in self._children.get(region.id, [])]

    def ancestor_chain(
        self, identifier: int | np.integer | str | CCFRegion
    ) -> list[CCFRegion]:
        """Return the chain from ``identifier`` up to the root (inclusive)."""
        current = self.region(identifier)
        if current is None:
            return []
        chain: list[CCFRegion] = []
        seen: set[int] = set()
        while current is not None and current.id not in seen:
            chain.append(current)
            seen.add(current.id)
            if current.parent_id is None:
                break
            current = self._regions.get(current.parent_id)
        return chain

    def major_region(
        self, identifier: int | np.integer | str | CCFRegion
    ) -> str | None:
        """Map a region to one of the manuscript's major brain regions."""
        for region in self.ancestor_chain(identifier):
            if region.acronym in self.major_region_acronyms:
                return region.acronym
        return None

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------
    def _resolve_fallback(self, fallback_region_id: Any) -> int | None:
        if fallback_region_id is _UNSET:
            return self.fallback_region_id
        return None if fallback_region_id is None else int(fallback_region_id)

    def _voxel_indices(self, coordinates: np.ndarray) -> np.ndarray:
        return np.floor(
            (coordinates - np.asarray(self.origin, dtype=float))
            / np.asarray(self.spacing, dtype=float)
        ).astype(np.int64)

    def _inside(self, coordinates: np.ndarray) -> np.ndarray:
        shape = np.asarray(self.annotation.shape, dtype=np.int64)
        return np.all((coordinates >= 0) & (coordinates < shape), axis=1)

    def _map_ids(
        self, coordinates: np.ndarray, fallback_region_id: int | None
    ) -> np.ndarray:
        coords = np.asarray(coordinates, dtype=float)
        if coords.ndim == 1:
            coords = coords.reshape(1, 3)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(
                "coordinates must have shape (3,) or (N, 3), "
                f"got {coords.shape}"
            )

        n_points = coords.shape[0]
        ids = np.full(n_points, OUT_OF_BOUNDS_ID, dtype=np.int64)
        finite = np.all(np.isfinite(coords), axis=1)
        if not finite.any():
            return ids

        finite_indices = np.flatnonzero(finite)
        voxel = self._voxel_indices(coords[finite_indices])
        inside = self._inside(voxel)
        valid_indices = finite_indices[inside]
        if valid_indices.size:
            voxel_inside = voxel[inside]
            ids[valid_indices] = self.annotation[
                tuple(voxel_inside[:, i] for i in range(3))
            ]

        # Follow the reference fallback: retry at the rounded voxel when the
        # floor voxel is unlabelled, then use the configured root region.
        zero_mask = (ids == 0) & finite
        if zero_mask.any():
            zero_indices = np.flatnonzero(zero_mask)
            rounded = np.rint(
                (coords[zero_indices] - np.asarray(self.origin, dtype=float))
                / np.asarray(self.spacing, dtype=float)
            ).astype(np.int64)
            rounded_inside = self._inside(rounded)
            if rounded_inside.any():
                rounded_valid = rounded[rounded_inside]
                values = self.annotation[
                    tuple(rounded_valid[:, i] for i in range(3))
                ]
                target = zero_indices[rounded_inside]
                replace = values != 0
                ids[target[replace]] = values[replace]

        if fallback_region_id is not None:
            ids[ids == 0] = int(fallback_region_id)
        return ids

    def map_region_ids(
        self,
        coordinates: np.ndarray | Sequence[Sequence[float]],
        *,
        fallback_region_id: int | None | object = _UNSET,
    ) -> np.ndarray:
        """Map ``(N, 3)`` micrometre coordinates to annotation ids."""
        fallback = self._resolve_fallback(fallback_region_id)
        return self._map_ids(np.asarray(coordinates, dtype=float), fallback)

    def map_region_id(
        self,
        x: float,
        y: float,
        z: float,
        *,
        fallback_region_id: int | None | object = _UNSET,
    ) -> int:
        """Map one micrometre coordinate to an annotation id."""
        ids = self.map_region_ids(
            np.asarray([[x, y, z]], dtype=float),
            fallback_region_id=fallback_region_id,
        )
        return int(ids[0])

    def map_regions(
        self,
        coordinates: np.ndarray | Sequence[Sequence[float]],
    ) -> list[str]:
        """Map ``(N, 3)`` micrometre coordinates to region acronyms."""
        ids = self.map_region_ids(coordinates)
        return [self.acronym_for_id(int(region_id)) for region_id in ids]

    def map_region(self, x: float, y: float, z: float) -> str:
        """Map one micrometre coordinate to a region acronym."""
        region_id = self.map_region_id(x, y, z)
        return self.acronym_for_id(region_id)

    # Common aliases for callers that think in terms of coordinate arrays or
    # the reference ``get_rgn`` function.
    map_coordinates = map_regions
    region_at = map_region
    region_id_at = map_region_id
