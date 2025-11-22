# geojson_utils.py

import json
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional


def load_xview_geojson(path: str) -> List[dict]:
    """Load raw xView GeoJSON and return a list of features."""
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("features", [])


def _coords_to_bbox(coords: List[List[float]]) -> Tuple[float, float, float, float]:
    """
    Convert polygon coordinates to (xmin, ymin, xmax, ymax).
    coords: list of [x, y] points.
    """
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    return min(xs), min(ys), max(xs), max(ys)


def feature_to_bbox(feature: dict) -> Optional[Tuple[str, int, Tuple[float, float, float, float]]]:
    """
    Convert a single xView feature to (image_id, class_id, bbox).

    bbox is in pixel coordinates: (xmin, ymin, xmax, ymax).
    Returns None if geometry is not supported.
    """
    props = feature.get("properties", {})
    image_id = props.get("image_id")
    class_id = props.get("type_id")

    geom = feature.get("geometry", {})
    geom_type = geom.get("type")
    coords = geom.get("coordinates")

    if image_id is None or class_id is None or coords is None:
        return None

    if geom_type == "Polygon":
        # coords: [ [ [x, y], ... ] ]  -> exterior ring
        exterior = coords[0]
        bbox = _coords_to_bbox(exterior)
    elif geom_type == "MultiPolygon":
        # take union bbox over all polygons
        all_points = []
        for poly in coords:
            # poly: [ [ [x, y], ... ] ]
            exterior = poly[0]
            all_points.extend(exterior)
        bbox = _coords_to_bbox(all_points)
    else:
        # unsupported geometry
        return None

    return image_id, int(class_id), bbox


def build_image_index(features: List[dict]) -> Dict[str, List[dict]]:
    """
    Group raw features by image_id.
    Returns dict: image_id -> list[feature].
    """
    index = defaultdict(list)
    for feat in features:
        props = feat.get("properties", {})
        image_id = props.get("image_id")
        if image_id is not None:
            index[image_id].append(feat)
    return dict(index)


def build_annotation_index(features: List[dict]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build a simpler index:
      image_id -> list of {class_id, bbox}
    bbox is (xmin, ymin, xmax, ymax).
    """
    ann_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in features:
        res = feature_to_bbox(feat)
        if res is None:
            continue
        image_id, class_id, bbox = res
        ann_index[image_id].append({
            "class_id": class_id,
            "bbox": bbox
        })
    return dict(ann_index)
