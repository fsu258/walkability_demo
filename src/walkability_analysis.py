from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import libpysal
import mapclassify
import matplotlib
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import seaborn as sns
import yaml
from esda.moran import Moran
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from shapely.geometry import Point, box
from shapely.ops import unary_union

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
GEODATA_DIR = OUTPUT_DIR / "geodata"
FIGURE_DIR = OUTPUT_DIR / "figures"
MAP_DIR = OUTPUT_DIR / "maps"

DISTRICT_NAME_ALIASES = {
    "Huangpu District": "黄浦区",
    "Xuhui District": "徐汇区",
    "Changning District": "长宁区",
    "Jing'an District": "静安区",
    "Putuo District": "普陀区",
    "Hongkou District": "虹口区",
    "Yangpu District": "杨浦区",
}

PBF_PATH_CANDIDATES = [
    DATA_RAW_DIR / "shanghai-260422.osm.pbf",
    DATA_RAW_DIR / "shanghai-latest.osm.pbf",
]


class WalkabilityDataError(RuntimeError):
    """Raised when required real OSM data cannot be retrieved or processed."""


def set_output_directories(smoke: bool = False) -> None:
    global OUTPUT_DIR, TABLE_DIR, GEODATA_DIR, FIGURE_DIR, MAP_DIR
    OUTPUT_DIR = PROJECT_DIR / "outputs" if not smoke else PROJECT_DIR / "outputs" / "smoke"
    TABLE_DIR = OUTPUT_DIR / "tables"
    GEODATA_DIR = OUTPUT_DIR / "geodata"
    FIGURE_DIR = OUTPUT_DIR / "figures"
    MAP_DIR = OUTPUT_DIR / "maps"


def ensure_directories() -> None:
    for path in [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        TABLE_DIR,
        GEODATA_DIR,
        FIGURE_DIR,
        MAP_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shanghai central urban walkability workflow using real OSM data."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "config" / "walkability_config.yml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Process only a small number of grid cells for workflow validation.",
    )
    parser.add_argument(
        "--max-grid-cells",
        type=int,
        default=None,
        help="Optional maximum number of grid cells to process.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    required_sections = ["project", "study_area", "grid", "network", "weights", "poi_categories"]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Config is missing required sections: {', '.join(missing)}")
    return config


def setup_osmnx() -> None:
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(DATA_RAW_DIR / "osmnx_cache")
    ox.settings.log_console = False
    ox.settings.requests_timeout = 180


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(TABLE_DIR / f"{name}.csv", index=index, encoding="utf-8-sig")
    df.to_excel(TABLE_DIR / f"{name}.xlsx", index=index)


def save_gdf(gdf: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")


def geocode_districts(config: dict[str, Any]) -> gpd.GeoDataFrame:
    output_crs = config["project"]["output_crs"]
    districts = config["study_area"]["districts"]
    local_candidates = [
        DATA_RAW_DIR / "study_area.geojson",
        DATA_RAW_DIR / "上海市.geojson",
    ]

    for local_path in local_candidates:
        if not local_path.exists():
            continue
        local_gdf = gpd.read_file(local_path)
        if local_gdf.empty:
            continue
        if local_gdf.crs is None:
            raise WalkabilityDataError(
                f"Local boundary file has no CRS information: {local_path}"
            )
        if "name" not in local_gdf.columns:
            raise WalkabilityDataError(
                f"Local boundary file is missing required 'name' field: {local_path}"
            )

        target_names = {district.split(",")[0] for district in districts}
        candidate_names = target_names | {
            DISTRICT_NAME_ALIASES.get(name, name) for name in target_names
        }
        district_gdf = local_gdf[local_gdf["name"].isin(candidate_names)].copy()
        if district_gdf.empty:
            raise WalkabilityDataError(
                f"Local boundary file does not contain required districts: {sorted(candidate_names)}"
            )
        matched_names = set(district_gdf["name"].tolist())
        missing_names = {
            name
            for name in target_names
            if name not in matched_names and DISTRICT_NAME_ALIASES.get(name) not in matched_names
        }
        if missing_names:
            raise WalkabilityDataError(
                f"Local boundary file is missing required districts: {sorted(missing_names)}"
            )

        district_gdf = district_gdf[["name", "geometry"]].rename(columns={"name": "district"})
        district_gdf["district"] = district_gdf["district"].replace(
            {v: k for k, v in DISTRICT_NAME_ALIASES.items()}
        )
        district_gdf = district_gdf.to_crs(output_crs)
        district_gdf["geometry"] = district_gdf.geometry.buffer(0)
        district_gdf["area_km2"] = district_gdf.geometry.area / 1_000_000

        study_area = gpd.GeoDataFrame(
            {
                "name": ["Shanghai central districts"],
                "geometry": [unary_union(district_gdf.geometry)],
            },
            crs=output_crs,
        )
        save_gdf(district_gdf, GEODATA_DIR / "study_area.gpkg", "districts")
        study_area.to_file(GEODATA_DIR / "study_area.gpkg", layer="study_area", driver="GPKG")
        return district_gdf

    rows: list[gpd.GeoDataFrame] = []

    for district in districts:
        try:
            gdf = ox.geocode_to_gdf(district)
        except Exception as exc:
            raise WalkabilityDataError(
                f"Failed to geocode administrative boundary from OSM: {district}. "
                "Check network access, OSM/Nominatim availability, or district names."
            ) from exc
        if gdf.empty:
            raise WalkabilityDataError(f"OSM returned no boundary for: {district}")
        gdf = gdf[["geometry"]].copy()
        gdf["district"] = district.split(",")[0]
        rows.append(gdf)

    district_gdf = pd.concat(rows, ignore_index=True)
    district_gdf = gpd.GeoDataFrame(district_gdf, geometry="geometry", crs=rows[0].crs)
    district_gdf = district_gdf.to_crs(output_crs)
    district_gdf["geometry"] = district_gdf.geometry.buffer(0)
    district_gdf["area_km2"] = district_gdf.geometry.area / 1_000_000

    study_area = gpd.GeoDataFrame(
        {
            "name": ["Shanghai central districts"],
            "geometry": [unary_union(district_gdf.geometry)],
        },
        crs=output_crs,
    )
    save_gdf(district_gdf, GEODATA_DIR / "study_area.gpkg", "districts")
    study_area.to_file(GEODATA_DIR / "study_area.gpkg", layer="study_area", driver="GPKG")
    return district_gdf


def smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    smoke = dict(config)
    smoke["study_area"] = dict(config["study_area"])
    smoke["study_area"]["districts"] = config["study_area"]["districts"][:1]
    return smoke


def dissolve_study_area(district_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"name": ["Shanghai central districts"], "geometry": [unary_union(district_gdf.geometry)]},
        crs=district_gdf.crs,
    )


def local_pbf_path() -> Path | None:
    for candidate in PBF_PATH_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def extract_other_tags(raw_value: Any) -> dict[str, str]:
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return {}
    text = str(raw_value)
    pairs = re.findall(r'"([^"]+)"=>"([^"]*)"', text)
    return {key: value for key, value in pairs}


def pbf_required_tag_keys() -> set[str]:
    keys = {"foot"}
    for category in load_config(PROJECT_DIR / "config" / "walkability_config.yml")["poi_categories"].values():
        keys.update(category["tags"].keys())
    return keys


def merge_other_tags(
    gdf: gpd.GeoDataFrame, required_keys: set[str] | None = None
) -> gpd.GeoDataFrame:
    if "other_tags" not in gdf.columns:
        return gdf
    required_keys = required_keys or pbf_required_tag_keys()
    parsed = gdf["other_tags"].apply(extract_other_tags)
    keys = sorted(required_keys)
    extracted = {
        key: parsed.apply(lambda item: item.get(key))
        for key in keys
        if key not in gdf.columns
    }
    if extracted:
        gdf = pd.concat([gdf, pd.DataFrame(extracted, index=gdf.index)], axis=1)
    return gdf


def read_pbf_layer(path: Path, layer: str, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, layer=layer, bbox=bbox)
    if gdf.empty:
        return gdf
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = merge_other_tags(gdf)
    return gdf


def download_walk_network(
    study_area: gpd.GeoDataFrame, config: dict[str, Any]
) -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    output_crs = config["project"]["output_crs"]
    network_type = config["network"]["type"]
    pbf_path = local_pbf_path()
    area_wgs84 = study_area.to_crs("EPSG:4326")
    polygon = area_wgs84.geometry.iloc[0]
    bbox = tuple(area_wgs84.total_bounds.tolist())

    if pbf_path is not None:
        try:
            lines = read_pbf_layer(pbf_path, "lines", bbox=bbox)
            lines = lines[lines.geometry.notna()].copy()
            lines = lines[lines.intersects(polygon)].copy()
            walk_values = {
                "footway",
                "path",
                "pedestrian",
                "living_street",
                "residential",
                "service",
                "tertiary",
                "tertiary_link",
                "secondary",
                "secondary_link",
                "unclassified",
                "steps",
                "track",
                "cycleway",
                "primary",
                "primary_link",
            }
            blocked_values = {"motorway", "motorway_link", "trunk", "trunk_link"}
            access_mask = lines["highway"].isin(walk_values)
            if "foot" in lines.columns:
                access_mask = access_mask | lines["foot"].isin(["yes", "designated", "permissive"])
            lines = lines[access_mask & ~lines["highway"].isin(blocked_values)].copy()
            if lines.empty:
                raise WalkabilityDataError("Local PBF contains no walkable line features in the study area.")

            lines = gpd.overlay(
                lines[[col for col in ["geometry", "highway", "foot"] if col in lines.columns]].copy(),
                gpd.GeoDataFrame({"geometry": [polygon]}, crs="EPSG:4326"),
                how="intersection",
                keep_geom_type=False,
            )
            if lines.empty:
                raise WalkabilityDataError(
                    "Local PBF walk features do not intersect the study area after clipping."
                )
            lines = lines.to_crs(output_crs)
            lines["length"] = lines.geometry.length
            graph = nx.MultiDiGraph()
            node_map: dict[tuple[float, float], int] = {}
            next_node_id = 1

            def node_id_for(x: float, y: float) -> int:
                nonlocal next_node_id
                key = (round(x, 3), round(y, 3))
                if key not in node_map:
                    node_map[key] = next_node_id
                    graph.add_node(next_node_id, x=float(x), y=float(y))
                    next_node_id += 1
                return node_map[key]

            edge_records = []
            for row in lines.itertuples(index=False):
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
                for part in geoms:
                    coords = list(part.coords)
                    if len(coords) < 2:
                        continue
                    start = node_id_for(coords[0][0], coords[0][1])
                    end = node_id_for(coords[-1][0], coords[-1][1])
                    edge_geom = part
                    edge_length = float(edge_geom.length)
                    graph.add_edge(start, end, length=edge_length, geometry=edge_geom)
                    graph.add_edge(end, start, length=edge_length, geometry=edge_geom)
                    edge_records.append(
                        {
                            "u": start,
                            "v": end,
                            "key": 0,
                            "length": edge_length,
                            "highway": getattr(row, "highway", None),
                            "geometry": edge_geom,
                        }
                    )

            if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
                raise WalkabilityDataError("Local PBF walk network graph is empty after conversion.")

            graph.graph["crs"] = output_crs
            nodes = gpd.GeoDataFrame(
                [
                    {"node_id": node_id, "geometry": Point(data["x"], data["y"])}
                    for node_id, data in graph.nodes(data=True)
                ],
                geometry="geometry",
                crs=output_crs,
            )
            edges = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=output_crs)
            graph_path = DATA_PROCESSED_DIR / "walk_network.graphml"
            ox.save_graphml(graph, graph_path)
            save_gdf(nodes, GEODATA_DIR / "network_nodes.gpkg", "nodes")
            save_gdf(edges, GEODATA_DIR / "network_edges.gpkg", "edges")
            return graph, nodes, edges
        except Exception as exc:
            raise WalkabilityDataError(
                f"Failed to build walk network from local PBF: {pbf_path.name}"
            ) from exc

    try:
        graph = ox.graph_from_polygon(
            polygon,
            network_type=network_type,
            simplify=True,
            retain_all=False,
            truncate_by_edge=True,
        )
    except Exception as exc:
        raise WalkabilityDataError(
            "Failed to download real OSM walk network. "
            "Check Overpass connectivity or reduce the study area."
        ) from exc

    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise WalkabilityDataError("OSM walk network is empty for the selected study area.")

    graph = ox.project_graph(graph, to_crs=output_crs)
    graph_path = DATA_PROCESSED_DIR / "walk_network.graphml"
    ox.save_graphml(graph, graph_path)

    nodes, edges = ox.graph_to_gdfs(graph, nodes=True, edges=True)
    edges = edges.to_crs(output_crs)
    nodes = nodes.to_crs(output_crs)
    save_gdf(nodes.reset_index(), GEODATA_DIR / "network_nodes.gpkg", "nodes")
    save_gdf(edges.reset_index(), GEODATA_DIR / "network_edges.gpkg", "edges")
    return graph, nodes, edges


def osm_tags_for_category(category_config: dict[str, Any]) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    for key, value in category_config["tags"].items():
        tags[key] = value
    return tags


def representative_points(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    point_gdf = gdf.copy()
    point_gdf["source_geometry_type"] = point_gdf.geometry.geom_type
    point_gdf["geometry"] = point_gdf.geometry.representative_point()
    return point_gdf


def download_pois(
    study_area: gpd.GeoDataFrame, config: dict[str, Any]
) -> gpd.GeoDataFrame:
    output_crs = config["project"]["output_crs"]
    pbf_path = local_pbf_path()
    area_wgs84 = study_area.to_crs("EPSG:4326")
    polygon = area_wgs84.geometry.iloc[0]
    bbox = tuple(area_wgs84.total_bounds.tolist())
    poi_frames: list[gpd.GeoDataFrame] = []

    if pbf_path is not None:
        try:
            pbf_points = read_pbf_layer(pbf_path, "points", bbox=bbox)
            pbf_polygons = read_pbf_layer(pbf_path, "multipolygons", bbox=bbox)
            pbf_points = pbf_points[pbf_points.intersects(polygon)].copy()
            pbf_polygons = pbf_polygons[pbf_polygons.intersects(polygon)].copy()
            pbf_polygons = representative_points(pbf_polygons.to_crs(output_crs))
            pbf_points = pbf_points.to_crs(output_crs)

            for category, category_config in config["poi_categories"].items():
                category_frames = []
                for source in [pbf_points, pbf_polygons]:
                    if source.empty:
                        continue
                    mask = pd.Series(False, index=source.index)
                    for tag_key, tag_value in category_config["tags"].items():
                        if tag_key not in source.columns:
                            continue
                        if tag_value is True:
                            current = source[tag_key].notna()
                        elif isinstance(tag_value, list):
                            current = source[tag_key].isin(tag_value)
                        else:
                            current = source[tag_key] == tag_value
                        mask = mask | current
                    matched = source[mask].copy()
                    if not matched.empty:
                        category_frames.append(matched)

                if not category_frames:
                    continue

                pois = pd.concat(category_frames, ignore_index=True)
                keep_columns = [
                    col
                    for col in [
                        "osm_id",
                        "name",
                        "amenity",
                        "shop",
                        "leisure",
                        "landuse",
                        "natural",
                        "public_transport",
                        "railway",
                        "highway",
                        "tourism",
                        "geometry",
                    ]
                    if col in pois.columns
                ]
                pois = pois[keep_columns].copy()
                pois["category"] = category
                pois["category_label"] = category_config["label"]
                poi_frames.append(gpd.GeoDataFrame(pois, geometry="geometry", crs=output_crs))

            if poi_frames:
                all_pois = pd.concat(poi_frames, ignore_index=True)
                all_pois = gpd.GeoDataFrame(all_pois, geometry="geometry", crs=output_crs)
                all_pois["poi_id"] = np.arange(1, len(all_pois) + 1)
                save_gdf(all_pois, GEODATA_DIR / "poi_points.gpkg", "pois")
                return all_pois
        except Exception as exc:
            raise WalkabilityDataError(
                f"Failed to build POIs from local PBF: {pbf_path.name}"
            ) from exc

    for category, category_config in config["poi_categories"].items():
        tags = osm_tags_for_category(category_config)
        try:
            pois = ox.features_from_polygon(polygon, tags=tags)
        except Exception as exc:
            raise WalkabilityDataError(
                f"Failed to download real OSM POIs for category '{category}'. "
                "Check Overpass connectivity or category tags."
            ) from exc

        if pois.empty:
            continue

        pois = pois.reset_index()
        pois = pois[pois.geometry.notna()].copy()
        if pois.empty:
            continue
        pois = pois.to_crs(output_crs)
        pois = representative_points(pois)
        pois = pois[pois.within(study_area.geometry.iloc[0])].copy()
        if pois.empty:
            continue

        keep_columns = [col for col in ["osmid", "name", "amenity", "shop", "leisure", "landuse", "natural", "public_transport", "railway", "highway", "tourism"] if col in pois.columns]
        pois = pois[keep_columns + ["source_geometry_type", "geometry"]].copy()
        pois["category"] = category
        pois["category_label"] = category_config["label"]
        poi_frames.append(pois)

    if not poi_frames:
        raise WalkabilityDataError("No OSM POIs were downloaded for the configured categories.")

    all_pois = pd.concat(poi_frames, ignore_index=True)
    all_pois = gpd.GeoDataFrame(all_pois, geometry="geometry", crs=output_crs)
    all_pois["poi_id"] = np.arange(1, len(all_pois) + 1)
    save_gdf(all_pois, GEODATA_DIR / "poi_points.gpkg", "pois")
    return all_pois


def create_grid(
    study_area: gpd.GeoDataFrame,
    district_gdf: gpd.GeoDataFrame,
    config: dict[str, Any],
    smoke: bool = False,
    max_grid_cells: int | None = None,
) -> gpd.GeoDataFrame:
    cell_size = int(config["grid"]["cell_size_m"])
    minx, miny, maxx, maxy = study_area.total_bounds
    cells = []
    grid_ids = []
    idx = 1
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            geom = box(x, y, x + cell_size, y + cell_size)
            if geom.intersects(study_area.geometry.iloc[0]):
                clipped = geom.intersection(study_area.geometry.iloc[0])
                if not clipped.is_empty and clipped.area > cell_size * cell_size * 0.05:
                    cells.append(clipped)
                    grid_ids.append(idx)
                    idx += 1
            y += cell_size
        x += cell_size

    if not cells:
        raise WalkabilityDataError("No grid cells were generated for the selected study area.")

    grid = gpd.GeoDataFrame({"grid_id": grid_ids, "geometry": cells}, crs=study_area.crs)
    grid["area_km2"] = grid.geometry.area / 1_000_000
    grid["centroid_geometry"] = grid.geometry.representative_point()

    district_lookup = district_gdf[["district", "geometry"]].copy()
    grid_centroids = gpd.GeoDataFrame(
        grid[["grid_id"]],
        geometry=grid["centroid_geometry"],
        crs=grid.crs,
    )
    joined = gpd.sjoin(grid_centroids, district_lookup, how="left", predicate="within")
    grid = grid.merge(joined[["grid_id", "district"]], on="grid_id", how="left")
    grid["district"] = grid["district"].fillna("Unassigned")

    limit = max_grid_cells
    if smoke:
        limit = int(config["grid"].get("smoke_max_cells", 20)) if limit is None else limit
    if limit is not None:
        grid = grid.sort_values("grid_id").head(limit).copy()

    return grid.reset_index(drop=True)


def graph_node_points(graph: nx.MultiDiGraph) -> gpd.GeoDataFrame:
    nodes, _ = ox.graph_to_gdfs(graph, nodes=True, edges=True)
    nodes = nodes.reset_index().rename(columns={"osmid": "node_id"})
    if "node_id" not in nodes.columns:
        nodes = nodes.rename(columns={"index": "node_id"})
    return nodes


def nearest_graph_nodes(graph: nx.MultiDiGraph, points: gpd.GeoSeries) -> list[int]:
    xs = points.x.to_numpy()
    ys = points.y.to_numpy()
    nearest = ox.distance.nearest_nodes(graph, X=xs, Y=ys)
    if isinstance(nearest, np.ndarray):
        return nearest.tolist()
    if isinstance(nearest, list):
        return nearest
    return [int(nearest)]


def min_max(series: pd.Series, inverse: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = values.dropna()
    if valid.empty:
        return pd.Series(0.0, index=series.index)
    min_value = valid.min()
    max_value = valid.max()
    if math.isclose(float(max_value), float(min_value)):
        scaled = pd.Series(1.0, index=series.index)
    else:
        scaled = (values - min_value) / (max_value - min_value)
    scaled = scaled.fillna(0.0)
    return 1.0 - scaled if inverse else scaled


def compute_network_morphology(
    grid: gpd.GeoDataFrame,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    graph: nx.MultiDiGraph,
) -> gpd.GeoDataFrame:
    grid = grid.copy()
    node_degrees = pd.Series(dict(graph.degree()), name="node_degree")
    nodes_for_join = nodes.reset_index().copy()
    if "osmid" in nodes_for_join.columns:
        nodes_for_join["node_key"] = nodes_for_join["osmid"]
    elif "node_id" in nodes_for_join.columns:
        nodes_for_join["node_key"] = nodes_for_join["node_id"]
    else:
        nodes_for_join["node_key"] = nodes_for_join.index
    nodes_for_join["node_degree"] = nodes_for_join["node_key"].map(node_degrees).fillna(0)

    node_join = gpd.sjoin(
        nodes_for_join[["node_key", "node_degree", "geometry"]],
        grid[["grid_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    node_stats = node_join.groupby("grid_id").agg(
        node_count=("node_key", "count"),
        intersection_count=("node_degree", lambda x: int((x >= 3).sum())),
        avg_node_degree=("node_degree", "mean"),
    )

    edge_join = gpd.overlay(
        edges[["geometry"]].reset_index(drop=True),
        grid[["grid_id", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    edge_join["length_m"] = edge_join.geometry.length
    edge_stats = edge_join.groupby("grid_id").agg(walk_edge_length_m=("length_m", "sum"))

    grid = grid.merge(node_stats, on="grid_id", how="left")
    grid = grid.merge(edge_stats, on="grid_id", how="left")
    fill_columns = ["node_count", "intersection_count", "avg_node_degree", "walk_edge_length_m"]
    for col in fill_columns:
        grid[col] = grid[col].fillna(0.0)

    grid["intersection_density_per_km2"] = grid["intersection_count"] / grid["area_km2"].replace(0, np.nan)
    grid["walk_road_density_km_per_km2"] = (grid["walk_edge_length_m"] / 1000) / grid["area_km2"].replace(0, np.nan)
    grid["intersection_density_per_km2"] = grid["intersection_density_per_km2"].fillna(0.0)
    grid["walk_road_density_km_per_km2"] = grid["walk_road_density_km_per_km2"].fillna(0.0)

    grid["intersection_density_score"] = min_max(grid["intersection_density_per_km2"])
    grid["walk_road_density_score"] = min_max(grid["walk_road_density_km_per_km2"])
    grid["avg_node_degree_score"] = min_max(grid["avg_node_degree"])
    grid["network_morphology_score"] = grid[
        ["intersection_density_score", "walk_road_density_score", "avg_node_degree_score"]
    ].mean(axis=1)
    return grid


def graph_with_lengths(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    graph = graph.copy()
    for _, _, _, data in graph.edges(keys=True, data=True):
        if "length" not in data or pd.isna(data["length"]):
            geom = data.get("geometry")
            data["length"] = float(geom.length) if geom is not None else 0.0
    return graph


def compute_accessibility(
    grid: gpd.GeoDataFrame,
    pois: gpd.GeoDataFrame,
    graph: nx.MultiDiGraph,
    config: dict[str, Any],
) -> gpd.GeoDataFrame:
    graph = graph_with_lengths(graph)
    distances = [int(d) for d in config["network"]["distances_m"]]
    max_distance = max(distances)
    nearest_limit = int(config["network"].get("nearest_poi_max_distance_m", 5000))
    count_weight = float(config["weights"]["poi_count_component"])
    distance_weight = float(config["weights"]["nearest_distance_component"])

    grid = grid.copy()
    centroid_points = gpd.GeoSeries(grid["centroid_geometry"], crs=grid.crs)
    grid["nearest_node"] = nearest_graph_nodes(graph, centroid_points)
    pois = pois.copy()
    pois["nearest_node"] = nearest_graph_nodes(graph, pois.geometry)

    category_columns = []
    for category in config["poi_categories"].keys():
        category_pois = pois[pois["category"] == category].copy()
        poi_nodes = set(category_pois["nearest_node"].dropna().tolist())

        for distance in distances:
            grid[f"{category}_count_{distance}m"] = 0
        grid[f"{category}_nearest_distance_m"] = np.nan

        if not poi_nodes:
            grid[f"{category}_count_score"] = 0.0
            grid[f"{category}_nearest_score"] = 0.0
            grid[f"{category}_accessibility_score"] = 0.0
            category_columns.append(f"{category}_accessibility_score")
            continue

        rows = []
        for row in grid[["grid_id", "nearest_node"]].itertuples(index=False):
            lengths = nx.single_source_dijkstra_path_length(
                graph,
                row.nearest_node,
                cutoff=max(nearest_limit, max_distance),
                weight="length",
            )
            poi_distances = [dist for node, dist in lengths.items() if node in poi_nodes]
            result: dict[str, Any] = {"grid_id": row.grid_id}
            for distance in distances:
                result[f"{category}_count_{distance}m"] = sum(1 for dist in poi_distances if dist <= distance)
            result[f"{category}_nearest_distance_m"] = min(poi_distances) if poi_distances else np.nan
            rows.append(result)

        category_result = pd.DataFrame(rows)
        grid = grid.drop(columns=[col for col in category_result.columns if col != "grid_id" and col in grid.columns])
        grid = grid.merge(category_result, on="grid_id", how="left")

        count_col = f"{category}_count_{max_distance}m"
        nearest_col = f"{category}_nearest_distance_m"
        grid[f"{category}_count_score"] = min_max(np.log1p(grid[count_col]))
        grid[f"{category}_nearest_score"] = min_max(grid[nearest_col], inverse=True)
        grid[f"{category}_accessibility_score"] = (
            count_weight * grid[f"{category}_count_score"]
            + distance_weight * grid[f"{category}_nearest_score"]
        )
        category_columns.append(f"{category}_accessibility_score")

    grid["poi_accessibility_score"] = grid[category_columns].mean(axis=1)
    poi_weight = float(config["weights"]["poi_accessibility"])
    network_weight = float(config["weights"]["network_morphology"])
    grid["walkability_index"] = (
        poi_weight * grid["poi_accessibility_score"]
        + network_weight * grid["network_morphology_score"]
    )
    grid["walkability_index_norm"] = min_max(grid["walkability_index"])
    grid["walkability_class"] = classify_walkability(grid["walkability_index_norm"])
    return grid


def classify_walkability(series: pd.Series) -> pd.Series:
    labels = ["Very Low", "Low", "Medium", "High", "Very High"]
    valid = series.dropna()
    if valid.nunique() < 2:
        return pd.Series(["Medium"] * len(series), index=series.index)
    try:
        return pd.qcut(series, q=5, labels=labels, duplicates="drop").astype(str)
    except ValueError:
        bins = np.linspace(series.min(), series.max(), 6)
        return pd.cut(series, bins=bins, labels=labels, include_lowest=True).astype(str)


def poi_category_summary(pois: gpd.GeoDataFrame, config: dict[str, Any]) -> pd.DataFrame:
    summary = pois.groupby(["category", "category_label"]).size().reset_index(name="poi_count")
    configured = pd.DataFrame(
        [
            {"category": key, "category_label": value["label"]}
            for key, value in config["poi_categories"].items()
        ]
    )
    summary = configured.merge(summary, on=["category", "category_label"], how="left")
    summary["poi_count"] = summary["poi_count"].fillna(0).astype(int)
    return summary


def build_output_grid(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    output = grid.copy()
    if "centroid_geometry" in output.columns:
        output = output.drop(columns=["centroid_geometry"])
    return gpd.GeoDataFrame(output, geometry="geometry", crs=grid.crs)


def numeric_metric_columns(grid: gpd.GeoDataFrame) -> list[str]:
    excluded = {"grid_id", "nearest_node"}
    numeric_cols = [
        col
        for col in grid.select_dtypes(include=[np.number]).columns
        if col not in excluded
    ]
    return numeric_cols


def export_tables(
    grid: gpd.GeoDataFrame,
    district_gdf: gpd.GeoDataFrame,
    pois: gpd.GeoDataFrame,
    config: dict[str, Any],
) -> None:
    tabular = pd.DataFrame(grid.drop(columns=["geometry", "centroid_geometry"], errors="ignore"))
    save_table(tabular, "grid_walkability_metrics")

    metric_cols = [
        "walkability_index_norm",
        "poi_accessibility_score",
        "network_morphology_score",
        "intersection_density_per_km2",
        "walk_road_density_km_per_km2",
    ]
    district_summary = (
        tabular.groupby("district")[metric_cols]
        .agg(["mean", "median", "min", "max"])
        .reset_index()
    )
    district_summary.columns = [
        "_".join([part for part in col if part]).strip("_")
        if isinstance(col, tuple)
        else col
        for col in district_summary.columns
    ]
    save_table(district_summary, "district_summary")

    save_table(poi_category_summary(pois, config), "poi_category_summary")

    stats_cols = numeric_metric_columns(grid)
    desc = tabular[stats_cols].describe().T
    desc["missing_ratio"] = tabular[stats_cols].isna().mean()
    save_table(desc.reset_index().rename(columns={"index": "metric"}), "descriptive_statistics")

    corr_cols = [
        "walkability_index_norm",
        "poi_accessibility_score",
        "network_morphology_score",
        "intersection_density_per_km2",
        "walk_road_density_km_per_km2",
        "avg_node_degree",
    ]
    save_table(tabular[corr_cols].corr().reset_index().rename(columns={"index": "metric"}), "correlation_matrix")


def compute_spatial_autocorrelation(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    if len(grid) < 5:
        result = pd.DataFrame(
            [
                {
                    "metric": "walkability_index_norm",
                    "moran_i": np.nan,
                    "p_value": np.nan,
                    "note": "Not enough grid cells for Moran's I.",
                }
            ]
        )
        save_table(result, "spatial_autocorrelation")
        return result

    try:
        weights = libpysal.weights.Queen.from_dataframe(grid, ids=grid["grid_id"].tolist())
        weights.transform = "r"
        values = grid["walkability_index_norm"].fillna(0).to_numpy()
        moran = Moran(values, weights)
        result = pd.DataFrame(
            [
                {
                    "metric": "walkability_index_norm",
                    "moran_i": moran.I,
                    "p_value": moran.p_sim,
                    "note": "Queen contiguity weights.",
                }
            ]
        )
    except Exception as exc:
        result = pd.DataFrame(
            [
                {
                    "metric": "walkability_index_norm",
                    "moran_i": np.nan,
                    "p_value": np.nan,
                    "note": f"Moran's I failed: {type(exc).__name__}: {exc}",
                }
            ]
        )
    save_table(result, "spatial_autocorrelation")
    return result


def plot_network_structure(
    study_area: gpd.GeoDataFrame,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    grid: gpd.GeoDataFrame,
) -> None:
    district_path = GEODATA_DIR / "study_area.gpkg"
    districts = gpd.read_file(district_path, layer="districts") if district_path.exists() else None

    publication_edges = edges.copy()
    publication_edges["highway"] = publication_edges.get("highway", pd.Series(index=publication_edges.index)).fillna("unknown")
    primary_types = {
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "residential",
        "living_street",
        "pedestrian",
    }
    primary_edges = publication_edges[publication_edges["highway"].isin(primary_types)].copy()
    if primary_edges.empty:
        length_threshold = publication_edges["length"].quantile(0.75)
        primary_edges = publication_edges[publication_edges["length"] >= length_threshold].copy()

    edge_centroids = publication_edges[["u", "v", "key", "length", "highway", "geometry"]].copy()
    edge_centroids["geometry"] = edge_centroids.geometry.centroid
    edge_centroids = gpd.GeoDataFrame(edge_centroids, geometry="geometry", crs=publication_edges.crs)
    edge_scores = gpd.sjoin(
        edge_centroids,
        grid[["grid_id", "walkability_index_norm", "walkability_class", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")
    publication_edges = publication_edges.merge(
        edge_scores[["u", "v", "key", "grid_id", "walkability_index_norm", "walkability_class"]],
        on=["u", "v", "key"],
        how="left",
    )
    publication_edges["walkability_index_norm"] = publication_edges["walkability_index_norm"].fillna(
        publication_edges["walkability_index_norm"].median()
    )
    publication_edges["walkability_class"] = publication_edges["walkability_class"].fillna("Medium")
    primary_edges = publication_edges[publication_edges["highway"].isin(primary_types)].copy()

    node_samples = nodes.sample(min(len(nodes), 2000), random_state=42)
    minx, miny, maxx, maxy = study_area.total_bounds
    width = maxx - minx
    height = maxy - miny

    def add_north_arrow(ax: plt.Axes) -> None:
        arrow_x = minx + width * 0.93
        arrow_base_y = miny + height * 0.84
        arrow_tip_y = miny + height * 0.95
        arrow = FancyArrowPatch(
            (arrow_x, arrow_base_y),
            (arrow_x, arrow_tip_y),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.2,
            color="#111111",
        )
        ax.add_patch(arrow)
        ax.text(
            arrow_x,
            arrow_tip_y + height * 0.012,
            "N",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )

    def add_scale_bar(ax: plt.Axes, length_m: int = 2000) -> None:
        start_x = minx + width * 0.06
        y = miny + height * 0.05
        end_x = start_x + length_m
        ax.plot([start_x, end_x], [y, y], color="#111111", linewidth=2.0, solid_capstyle="butt")
        ax.plot([start_x, start_x], [y - height * 0.005, y + height * 0.005], color="#111111", linewidth=1.2)
        ax.plot([end_x, end_x], [y - height * 0.005, y + height * 0.005], color="#111111", linewidth=1.2)
        ax.text(start_x, y + height * 0.012, "0", ha="center", va="bottom", fontsize=9, color="#111111")
        ax.text(end_x, y + height * 0.012, f"{length_m/1000:.0f} km", ha="center", va="bottom", fontsize=9, color="#111111")

    fig = plt.figure(figsize=(15, 12), constrained_layout=True)
    gs = fig.add_gridspec(4, 5, width_ratios=[1.2, 1.2, 1.2, 0.85, 0.85], height_ratios=[1, 1, 1, 1])
    main_ax = fig.add_subplot(gs[:, :3])

    study_area.boundary.plot(ax=main_ax, linewidth=1.4, color="#23395B", zorder=4)
    publication_edges.plot(ax=main_ax, linewidth=0.18, color="#E5EEF5", alpha=0.75, zorder=0)
    primary_edges.plot(
        ax=main_ax,
        column="walkability_index_norm",
        cmap="YlGnBu",
        linewidth=1.0,
        alpha=0.96,
        zorder=2,
    )
    node_samples.plot(ax=main_ax, markersize=0.4, color="#D1495B", alpha=0.12, zorder=3)
    add_scale_bar(main_ax)
    add_north_arrow(main_ax)
    main_ax.set_title("Walkability Mapped to Primary Walking Network", fontsize=18, fontweight="bold", pad=12)
    main_ax.text(
        0.02,
        0.985,
        "Primary walkable segments colored by mapped 500 m grid walkability score",
        transform=main_ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color="#4A5568",
    )
    main_ax.set_axis_off()

    legend_items = [
        Line2D([0], [0], color="#2F6690", lw=2.0, label="Primary network, colored by walkability"),
        Line2D([0], [0], color="#E5EEF5", lw=1.2, label="Secondary walkable network"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D1495B", markersize=5, alpha=0.6, label="Sampled intersections"),
        Line2D([0], [0], color="#23395B", lw=1.6, label="Study area boundary"),
    ]
    main_ax.legend(handles=legend_items, loc="lower left", frameon=True, framealpha=0.95, fontsize=9)
    norm = Normalize(vmin=0, vmax=1)
    sm = ScalarMappable(norm=norm, cmap="YlGnBu")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=main_ax, fraction=0.03, pad=0.015)
    cbar.set_label("Mapped walkability score", fontsize=9)

    if districts is not None and not districts.empty:
        inset_grid = gs[:, 3:].subgridspec(4, 2, hspace=0.08, wspace=0.06)
        ordered = districts.sort_values("district").reset_index(drop=True)
        for idx, row in ordered.iterrows():
            inset_ax = fig.add_subplot(inset_grid[idx // 2, idx % 2])
            district_geom = gpd.GeoDataFrame([row], geometry="geometry", crs=districts.crs)
            district_mask = gpd.GeoDataFrame({"geometry": [row.geometry]}, crs=districts.crs)
            district_edges = publication_edges[publication_edges.intersects(row.geometry)].copy()
            district_primary = primary_edges[primary_edges.intersects(row.geometry)].copy()
            if not district_edges.empty:
                district_edges = gpd.clip(district_edges, district_mask, keep_geom_type=False)
            if not district_primary.empty:
                district_primary = gpd.clip(district_primary, district_mask, keep_geom_type=False)
            district_geom.boundary.plot(ax=inset_ax, linewidth=0.9, color="#23395B", zorder=3)
            if not district_edges.empty:
                district_edges.plot(ax=inset_ax, linewidth=0.1, color="#E5EEF5", alpha=0.65, zorder=1)
            if not district_primary.empty:
                district_primary.plot(
                    ax=inset_ax,
                    column="walkability_index_norm",
                    cmap="YlGnBu",
                    linewidth=0.55,
                    alpha=0.96,
                    zorder=2,
                )
            inset_ax.text(
                0.02,
                0.96,
                row["district"].replace(" District", ""),
                transform=inset_ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                fontweight="bold",
                color="#23395B",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
            )
            inset_ax.set_axis_off()

    fig.savefig(FIGURE_DIR / "network_structure.png", dpi=450, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_poi_distribution(study_area: gpd.GeoDataFrame, pois: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    study_area.boundary.plot(ax=ax, linewidth=1.2, color="#111111")
    sns.scatterplot(
        data=pd.DataFrame({"x": pois.geometry.x, "y": pois.geometry.y, "category": pois["category_label"]}),
        x="x",
        y="y",
        hue="category",
        s=6,
        alpha=0.7,
        linewidth=0,
        ax=ax,
    )
    ax.set_title("POI Distribution")
    ax.set_axis_off()
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "poi_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_walkability_index(grid: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    grid.plot(
        column="walkability_index_norm",
        cmap="YlGnBu",
        linewidth=0.05,
        edgecolor="#FFFFFF",
        legend=True,
        ax=ax,
    )
    study_area.boundary.plot(ax=ax, linewidth=1.2, color="#111111")
    ax.set_title("Walkability Index")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "walkability_index.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_interactive_map(grid: gpd.GeoDataFrame) -> None:
    map_grid = build_output_grid(grid).to_crs("EPSG:4326")
    centroid = map_grid.geometry.union_all().centroid
    fmap = folium.Map(location=[centroid.y, centroid.x], zoom_start=11, tiles="CartoDB positron")

    folium.Choropleth(
        geo_data=map_grid.to_json(),
        data=map_grid[["grid_id", "walkability_index_norm"]],
        columns=["grid_id", "walkability_index_norm"],
        key_on="feature.properties.grid_id",
        fill_color="YlGnBu",
        fill_opacity=0.75,
        line_opacity=0.15,
        legend_name="Walkability Index",
    ).add_to(fmap)

    tooltip_fields = [
        "grid_id",
        "district",
        "walkability_class",
        "walkability_index_norm",
        "poi_accessibility_score",
        "network_morphology_score",
    ]
    folium.GeoJson(
        map_grid,
        name="Walkability grid",
        style_function=lambda _: {"fillOpacity": 0, "color": "#333333", "weight": 0.2},
        tooltip=folium.features.GeoJsonTooltip(fields=tooltip_fields, aliases=tooltip_fields),
    ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(MAP_DIR / "walkability_index.html")


def export_geodata(grid: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame) -> None:
    output_grid = build_output_grid(grid)
    save_gdf(output_grid, GEODATA_DIR / "walkability_grid.gpkg", "grid")
    output_grid.to_crs("EPSG:4326").to_file(
        GEODATA_DIR / "walkability_grid.geojson", driver="GeoJSON"
    )
    study_area.to_crs("EPSG:4326").to_file(
        GEODATA_DIR / "study_area.geojson", driver="GeoJSON"
    )


def write_report(
    grid: gpd.GeoDataFrame,
    pois: gpd.GeoDataFrame,
    spatial_stats: pd.DataFrame,
    config: dict[str, Any],
    smoke: bool,
) -> None:
    top_district = (
        grid.groupby("district")["walkability_index_norm"].mean().sort_values(ascending=False)
    )
    class_counts = grid["walkability_class"].value_counts().to_dict()
    poi_summary = poi_category_summary(pois, config)
    moran_row = spatial_stats.iloc[0].to_dict()

    lines = [
        "# 上海中心城区城市可步行性评价报告",
        "",
        "## 数据与范围",
        "- 数据来源: OpenStreetMap 真实开放数据",
        "- 研究区: 黄浦、徐汇、长宁、静安、普陀、虹口、杨浦",
        f"- 分析单元: {config['grid']['cell_size_m']}m 网格",
        f"- 运行模式: {'烟测模式' if smoke else '完整模式'}",
        f"- 网格数量: {len(grid)}",
        f"- POI 数量: {len(pois)}",
        "",
        "## 指标体系",
        "- POI 可达性: 六类生活圈设施的网络距离可达性和最近距离。",
        "- 路网形态: 交叉口密度、步行道路密度和平均节点度。",
        "- 综合指数: 0.70 * POI 可达性 + 0.30 * 路网形态。",
        "",
        "## 主要结果",
        f"- 综合可步行性均值: {grid['walkability_index_norm'].mean():.4f}",
        f"- 综合可步行性中位数: {grid['walkability_index_norm'].median():.4f}",
        f"- 最高均值行政区: {top_district.index[0] if not top_district.empty else 'N/A'}",
        f"- Moran's I: {moran_row.get('moran_i', np.nan)}",
        f"- Moran's I p-value: {moran_row.get('p_value', np.nan)}",
        "",
        "## 可步行性等级分布",
    ]

    for label in ["Very Low", "Low", "Medium", "High", "Very High"]:
        lines.append(f"- {label}: {class_counts.get(label, 0)}")

    lines.extend(["", "## POI 分类统计"])
    for row in poi_summary.itertuples(index=False):
        lines.append(f"- {row.category_label}: {row.poi_count}")

    lines.extend(
        [
            "",
            "## 输出文件",
            "- 表格: outputs/tables/",
            "- 空间数据: outputs/geodata/",
            "- 静态图: outputs/figures/",
            "- 交互地图: outputs/maps/walkability_index.html",
            "",
            "## 局限性",
            "- OSM 数据由社区维护，部分 POI 或步行路径可能存在缺失。",
            "- v1 未引入人口、就业、街景安全性或环境舒适度指标。",
            "- 默认研究区不包含浦东新区，跨江联系和陆家嘴地区需后续自定义边界分析。",
        ]
    )

    (OUTPUT_DIR / "walkability_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_workflow(config: dict[str, Any], smoke: bool = False, max_grid_cells: int | None = None) -> None:
    set_output_directories(smoke=smoke)
    ensure_directories()
    setup_osmnx()
    sns.set_theme(style="whitegrid")
    if smoke:
        config = smoke_config(config)

    print("Step 1/10: geocoding administrative boundaries...", flush=True)
    district_gdf = geocode_districts(config)
    print("Step 2/10: dissolving study area...", flush=True)
    study_area = dissolve_study_area(district_gdf)
    print("Step 3/10: downloading OSM walk network...", flush=True)
    graph, nodes, edges = download_walk_network(study_area, config)
    print("Step 4/10: downloading OSM POIs...", flush=True)
    pois = download_pois(study_area, config)
    print("Step 5/10: generating analysis grid...", flush=True)
    grid = create_grid(study_area, district_gdf, config, smoke=smoke, max_grid_cells=max_grid_cells)
    print("Step 6/10: computing network morphology metrics...", flush=True)
    grid = compute_network_morphology(grid, nodes, edges, graph)
    print("Step 7/10: computing network accessibility metrics...", flush=True)
    grid = compute_accessibility(grid, pois, graph, config)

    print("Step 8/10: exporting tables and geodata...", flush=True)
    export_tables(grid, district_gdf, pois, config)
    spatial_stats = compute_spatial_autocorrelation(build_output_grid(grid))
    export_geodata(grid, study_area)
    print("Step 9/10: rendering maps and figures...", flush=True)
    output_grid = build_output_grid(grid)
    plot_network_structure(study_area, nodes, edges, output_grid)
    plot_poi_distribution(study_area, pois)
    plot_walkability_index(output_grid, study_area)
    create_interactive_map(grid)
    print("Step 10/10: writing report...", flush=True)
    write_report(grid, pois, spatial_stats, config, smoke)

    print("Walkability workflow completed.")
    print(f"Mode: {'smoke' if smoke else 'full'}")
    print(f"Outputs saved to: {OUTPUT_DIR}")


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        run_workflow(config, smoke=args.smoke, max_grid_cells=args.max_grid_cells)
    except WalkabilityDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("No synthetic spatial data was generated.", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
