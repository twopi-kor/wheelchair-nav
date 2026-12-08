"""길찾기 데이터 검사: python -m pytest tests -q"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely import LineString, Polygon, box, union_all

from scripts.build_nav_data import Cells, POSCO_ASSIST_EXEMPT_CELLS, POSCO_ROAD_CELLS
from scripts.build_slope_cells import estimate_bias
from navtools.campus_grid import load_campus_grid
from navtools.comfort_idw import fill_missing_comfort, network_distances
from navtools.osm_footways import SOURCE, add_footways, is_footway
from navtools.outdoor import OutdoorMap
from navtools.road_mask import crossing_lines, make_mask

ROOT = Path(__file__).resolve().parents[1]


def nav():
    text = (ROOT / "nav-data.js").read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().rstrip(";"))


def test_bias_ignores_ramps():
    assert abs(estimate_bias(np.concatenate([np.full(90, 6.0), np.full(10, 12.0)])) - 6.0) < 1e-9


def test_graph_consistent_and_avoids_obstacles():
    d = nav()
    nodes = {n["id"]: n for n in d["nodes"]}
    assert len(nodes) == len(d["nodes"])
    grid = load_campus_grid()
    outdoor = OutdoorMap(grid)
    assert abs(d["cell_size_m"] - 5) < 0.05
    for n in nodes.values():
        polygon = outdoor.polygon(n["corners"])
        for hole in n.get("holes", []):
            polygon = polygon.difference(outdoor.polygon(hole))
        assert polygon.intersection(outdoor.outdoor_obstacles).area < 0.001
        assert polygon.covers(outdoor.point(n["center"]))
    adj = {i: set() for i, n in nodes.items() if not n.get("wheelchair_blocked_reason")}
    for a, b, dist in d["edges"]:
        assert a in adj and b in adj and 0 < dist < 15
        assert outdoor.segment_clear(nodes[a]["center"], nodes[b]["center"])
        adj[a].add(b)
        adj[b].add(a)
    origin = max(adj, key=lambda i: len(adj[i]))
    seen, stack = set(), [origin]
    while stack:
        u = stack.pop()
        if u not in seen:
            seen.add(u); stack.extend(adj[u] - seen)
    assert len(seen) >= 0.9 * len(adj)
    assert all(e["outside_main_network"] == (e["target"] not in seen) for e in d["entrances"])
    for a, b, _ in d["pedestrian_only_edges"]:
        start, end = nodes[a]["center"], nodes[b]["center"]
        assert outdoor.segment_clear(start, end, wheelchair=False)
        assert a not in adj or b not in adj or not outdoor.segment_clear(start, end)


def test_expanded_road_display_avoids_obstacles_and_routing_nodes():
    data = nav()
    outdoor = OutdoorMap(load_campus_grid())
    road_ids = {n["id"] for n in data["nodes"]}
    display_ids = {n["id"] for n in data["road_display_cells"]}
    assert display_ids and display_ids.isdisjoint(road_ids)
    for cell in data["road_display_cells"]:
        shape = outdoor.polygon(cell["corners"])
        for hole in cell.get("holes", []):
            shape = shape.difference(outdoor.polygon(hole))
        assert shape.intersection(outdoor.barriers).area < 0.001


def test_jilli_ab_ramp_keeps_measured_route_without_osm_shortcut():
    data = nav()
    excluded = {4832, 5030, 5228, 5426}
    nodes = {n["id"]: n for n in data["nodes"]}
    assert excluded.isdisjoint(nodes)
    assert excluded.isdisjoint(cell["id"] for cell in data["road_display_cells"])

    ramp = [4829, 5027, 5225, 5423, 5621]
    assert all(nodes[gid]["slope"] >= 5 and nodes[gid]["slope_n"] > 0 for gid in ramp)
    edges = {tuple(sorted((a, b))) for a, b, _ in data["edges"]}
    approach = [4631, *ramp, 5820]
    assert all(tuple(sorted((a, b))) in edges for a, b in zip(approach, approach[1:]))


def test_jilli_a_northwest_ramp_keeps_both_measured_sides():
    data = nav()
    excluded = {5410, 5608, 5806, 6004, 6202, 6598, 6796}
    nodes = {n["id"]: n for n in data["nodes"]}
    assert excluded.isdisjoint(nodes)
    assert excluded.isdisjoint(cell["id"] for cell in data["road_display_cells"])

    edges = {tuple(sorted((a, b))) for a, b, _ in data["edges"]}
    for side in (
        [5212, 5409, 5607, 5805, 6003, 6201, 6399, 6597, 6795, 6994],
        [5212, 5411, 5609, 5807, 6005, 6203, 6401, 6599, 6797, 6994],
    ):
        assert all(nodes[gid]["slope_n"] > 0 for gid in side)
        assert all(tuple(sorted((a, b))) in edges for a, b in zip(side, side[1:]))


def test_field_walls_block_both_modes():
    data = nav()
    outdoor = OutdoorMap(load_campus_grid())
    nodes = {n["id"]: n for n in data["nodes"]}
    assert len(data["walls"]) == 2
    for wall in data["walls"]:
        centerline = [outdoor.grid.to_grid_offsets(*point) for point in wall["centerline"]]
        assert len(centerline) == 4
        for (x1, y1), (x2, y2) in zip(centerline, centerline[1:]):
            assert min(abs(x1 - x2), abs(y1 - y2)) < 0.002
    links = {tuple(sorted((a, b))) for a, b, _ in data["edges"] + data["pedestrian_only_edges"]}
    for a, b in ((8249, 8447), (10625, 10823)):
        assert not outdoor.segment_clear(nodes[a]["center"], nodes[b]["center"], wheelchair=False)
        assert (a, b) not in links


def test_dorm_b_sidewalks_join_at_marked_crossings():
    data = nav()
    outdoor = OutdoorMap(load_campus_grid())
    assert data["road_barriers"] and set(outdoor.protected_crossings) == {1094383299, 1095766733}
    links = {tuple(sorted((a, b))) for a, b, _ in data["edges"] + data["pedestrian_only_edges"]}
    assert (17865, 18063) not in links
    assert (17866, 18063) not in links
    for chain in ([17684, 17882, 18080, 18278, 18476], [17651, 17849, 18047, 18245, 18443]):
        assert all((a, b) in links for a, b in zip(chain, chain[1:]))


def test_measured_comfort_keeps_sensor_medians_for_the_map():
    data = nav()
    source = json.loads((ROOT / "data/comfort.geojson").read_text(encoding="utf-8"))
    grid = load_campus_grid()
    grid.init_grid()
    assert data["comfort_reference"] == source["properties"]["reference"]
    cell = next(n for n in data["nodes"] if n.get("comfort_from") == "측정" and n["comfort"] >= 1.4 and n["comfort_n"] > 1)
    windows = []
    for feature in source["features"]:
        lon, lat = feature["geometry"]["coordinates"][:2]
        try:
            gid = grid.grid[grid.get_grid(lat, lon)]["grid_id"]
        except ValueError:
            continue
        if gid == cell["id"]:
            windows.append(feature["properties"])
    assert len(windows) == cell["comfort_n"]
    for field in ("vertical_rms_mps2", "shocks_per_10m"):
        assert cell[field] == round(float(np.median([window[field] for window in windows])), 3)
        assert all(field not in n for n in data["nodes"] if n.get("comfort_from") != "측정")


def test_comfort_idw_only_fills_blank_cells_from_measured_neighbors():
    nodes = {1: {"comfort": 1, "comfort_from": "측정"},
             2: {"comfort": 2, "comfort_from": "측정"},
             3: {}, 4: {}, 5: {"comfort": 0.75, "comfort_from": "재질 추정"},
             6: {"wheelchair_blocked_reason": "계단"}, 7: {}}
    fill_missing_comfort(nodes, [(1, 3, 5), (2, 3, 10), (3, 4, 32), (3, 5, 12), (3, 6, 5), (3, 7, 25)])
    assert nodes[3] == {"comfort": 1.2, "comfort_from": "길망 IDW", "comfort_radius_m": 30}
    assert nodes[7]["comfort_radius_m"] == 40
    assert nodes[5] == {"comfort": 0.75, "comfort_from": "재질 추정"}
    assert "comfort" not in nodes[4] and "comfort" not in nodes[6]


def test_field_corrections():
    d = nav()
    stairs = [n for n in d["nodes"] if n["parent"] == 3686]
    assert len(stairs) == 4 and all(n.get("wheelchair_blocked_reason") for n in stairs)
    stair_ids = {n["id"] for n in stairs}
    assert stair_ids <= {i for a, b, _ in d["pedestrian_only_edges"] for i in (a, b)}
    ramp = [n for n in d["nodes"] if n["parent"] in {1227, 1326, 1425} and "slope" in n]
    outdoor = OutdoorMap(load_campus_grid())
    uphill = outdoor.uphill_sign * outdoor.ramp_reference_direction
    assert any(n["id"] == 5225 for n in ramp)
    assert all(n["dir_src"] == "현장 확인" and np.dot(n["up"], uphill) > 0.99 for n in ramp)
    assert all(n["up"][0] < 0 and n["up"][1] < 0 for n in ramp)


def test_all_entrances_included_with_targets():
    d = nav()
    raw = json.loads((ROOT / "entrances/entrances_raw.json").read_text(encoding="utf-8"))
    assert len(d["entrances"]) == len(raw)
    ids = {n["id"] for n in d["nodes"]}
    for e in d["entrances"]:
        assert e["target"] in ids
        if e["photo"]:
            assert (ROOT / e["photo"]).exists()


def test_y_plaza_passage_reaches_library_door():
    d = nav()
    entrance = next(e for e in d["entrances"]
                    if e["building"] == "언더우드 기념도서관" and e["name"] == "1층 출입문")
    node = next(n for n in d["nodes"] if n["id"] == entrance["target"])
    assert node["source"] == "OSM 보행통로(미주행)"
    assert not entrance["outside_main_network"]
    assert not entrance["outdoor_target_only"]


def test_ground_passages_below_buildings_are_open():
    grid = load_campus_grid()
    outdoor = OutdoorMap(grid)
    buildings = json.loads((ROOT / "data/buildings.json").read_text(encoding="utf-8"))["buildings"]
    footprints = {b["id"]: outdoor.polygon([(lat, lon) for lon, lat in b["outline"]])
                  for b in buildings if b.get("outline")}
    assert footprints["osm_relation_14607357"].area > 1000
    passages = [p for p in outdoor.mapped_passages if "건물 ID" in p]
    assert len(passages) == 4
    for passage in passages:
        line = LineString([outdoor.point(p).coords[0] for p in passage["중심선"]])
        assert any(line.intersection(footprints[id]).length > 1 for id in passage["건물 ID"])
        assert line.intersection(outdoor.buildings).length < 0.001


def test_osm_building_paths_follow_surface_footways():
    outdoor = OutdoorMap(load_campus_grid())
    sections = json.loads((ROOT / "data/osm_building_paths.json").read_text(encoding="utf-8"))["roads"]
    lines = {}
    for section in sections:
        way = section["osm_way"]
        line = LineString([outdoor.point(p).coords[0] for p in section["centerline"]])
        lines[way] = union_all([lines[way], line]) if way in lines else line
    nodes = [n for n in nav()["nodes"] if n.get("osm_way") is not None and n["source"] != SOURCE]
    assert nodes
    for node in nodes:
        assert "slope" not in node
        shape = outdoor.polygon(node["corners"])
        for hole in node.get("holes", []):
            shape = shape.difference(outdoor.polygon(hole))
        assert shape.distance(lines[node["osm_way"]]) <= 0.031


def test_campus_footways_repair_gaps_and_preserve_crossings():
    grid = load_campus_grid()
    outdoor = OutdoorMap(grid)
    ways = json.loads((ROOT / "data/osm_highways.json").read_text(encoding="utf-8"))["elements"]
    bounds, carriageways, openings, _ = make_mask(grid, ways)
    assert openings and all(carriageways.intersection(area).area < 0.001 for area in openings.values())
    eligible = {w["id"]: LineString([grid.to_grid_offsets(p["lat"], p["lon"]) for p in w["geometry"]])
                for w in ways if is_footway(w["tags"])}
    data = nav()
    marked = crossing_lines(grid, ways, bounds)
    assert {crossing["osm_way"] for crossing in data["crossings"]} == marked.keys()
    for crossing in data["crossings"]:
        for points in crossing["paths"]:
            line = LineString([outdoor.point(point) for point in points])
            assert line.difference(marked[crossing["osm_way"]].buffer(0.001)).length < 0.001
    nodes = {n["id"]: n for n in data["nodes"]}
    inferred = {i for i, n in nodes.items() if n["source"] == SOURCE}
    assert inferred and data["osm_footways"]["added_cells"] == len(inferred)
    shuttle_path = (17291, 17093, 16895, 16697, 16499, 16301, 16103, 15905, 15707)
    assert all(nodes[i]["osm_way"] == 479019939 and "slope" not in nodes[i] for i in shuttle_path)
    for i in inferred:
        node = nodes[i]
        assert "slope" not in node
        assert eligible[node["osm_way"]].distance(outdoor.point(node["center"])) < 0.031
    for node in [*(nodes[i] for i in inferred), *data["road_display_cells"]]:
        cell = outdoor.polygon(node["corners"])
        for ring in node.get("holes", []):
            cell = cell.difference(outdoor.polygon(ring))
        assert cell.intersection(carriageways).area < 0.001

    adj = defaultdict(dict)
    for a, b, distance in data["edges"]:
        adj[a][b] = adj[b][a] = distance
        if a in inferred or b in inferred:
            edge = LineString([outdoor.point(nodes[i]["center"]) for i in (a, b)])
            assert not edge.relate_pattern(carriageways, "T********")
    assert all(b in adj[a] for a, b in zip(shuttle_path, shuttle_path[1:]))
    for start, end, max_m in ((17687, 15509, 60), (14297, 14301, 25), (11763, 11769, 35)):
        assert network_distances(start, adj, max_m).get(end, math.inf) < max_m
    for start, end, max_m in ((18315, 18318, 17), (10495, 10891, 12), (4221, 4222, 2), (904, 1101, 8)):
        assert network_distances(start, adj, max_m).get(end, math.inf) < max_m
    assert 7 < adj[15701][15899] < 8
    assert network_distances(7194, adj, 280).get(16490, math.inf) < 280
    for way, a, b in ((1098140150, 18316, 18317), (1095783149, 904, 1101)):
        segment = LineString([outdoor.point(nodes[i]["center"]) for i in (a, b)])
        assert segment.intersection(openings[way]).length > 1


def test_truth_hall_corner_connects_only_the_reviewed_cells():
    data = nav()
    corner = 8976
    node = next(n for n in data["nodes"] if n["id"] == corner)
    assert node["source"] == "보행로 보완(미주행)"
    assert "slope" not in node
    lengths = {}
    for a, b, distance in data["edges"]:
        if a == corner:
            lengths[b] = distance
        elif b == corner:
            lengths[a] = distance
    assert lengths.keys() == {9174, 8778}
    assert 9 < sum(lengths.values()) < 11


def test_osm_parallel_footways_remain_separate():
    cells = Cells()
    grid = cells.grid
    ways = []
    for way_id, row in enumerate((5.5, 6.5), start=1):
        latlngs = [grid.to_geographic(row * grid.size, column * grid.size) for column in (8.5, 14.5)]
        ways.append({"id": way_id, "tags": {"highway": "footway"},
                     "geometry": [{"lat": lat, "lon": lon} for lat, lon in latlngs]})
    nodes = {}
    links, used = add_footways(cells, nodes, ways, box(0, 0, grid.map_length, grid.map_width), Polygon())
    assert used == 2
    assert len(links) == 12
    assert all(nodes[a]["osm_way"] == nodes[b]["osm_way"] for a, b in links)


def test_road_fill_only_for_its_building():
    d = nav()
    nodes = {n["id"]: n for n in d["nodes"]}
    corrections = json.loads((ROOT / "data/field_corrections.json").read_text(encoding="utf-8"))
    reviewed = {path["출입구 ID"]: path["칸"][-1] for path in corrections["보완 보행 연결"] if "출입구 ID" in path}
    for e in d["entrances"]:
        n = nodes[e["target"]]
        if e["id"] in reviewed:
            assert e["target"] == reviewed[e["id"]]
        elif n["source"] != "주행":
            assert n["fill_for"] == e["building"]


def test_power_plant_door_uses_the_sidewalk_approach():
    data = nav()
    entrance = next(e for e in data["entrances"] if e["building"] == "파워플랜트")
    assert entrance["target"] == 19101 and entrance["target_m"] < 1
    assert not entrance["outdoor_target_only"] and not entrance["outside_main_network"]
    assert entrance["recommended"] is False and entrance["threshold_cm"] == 2
    neighbors = defaultdict(set)
    for a, b, _ in data["edges"] + data["pedestrian_only_edges"]:
        neighbors[a].add(b)
        neighbors[b].add(a)
    assert 18910 in neighbors[19108]
    assert neighbors[19101] == {19102}
    for cell in range(19102, 19108):
        assert neighbors[cell] == {cell - 1, cell + 1}


def test_free_hall_a_stair_door_connects_only_for_pedestrians():
    data = nav()
    entrance = next(e for e in data["entrances"] if e["id"] == "eb578ea4-2c00-4d51-9fb7-91cbcb7198bf")
    assert entrance["target"] == 13724 and entrance["target_m"] < 1
    assert not entrance["pedestrian_outdoor_target_only"] and entrance["outdoor_target_only"]
    stair_cells = {13724, 13725}
    assert all(n.get("wheelchair_blocked_reason") and "comfort" not in n
               for n in data["nodes"] if n["id"] in stair_cells)
    assert all({a, b}.isdisjoint(stair_cells) for a, b, _ in data["edges"])
    assert {tuple(sorted((a, b))) for a, b, _ in data["pedestrian_only_edges"] if {a, b} & stair_cells} == {
        (13724, 13725), (13725, 13726),
    }


def test_slope_direction_units():
    cells = json.loads((ROOT / "data/slope_cells.json").read_text(encoding="utf-8"))
    assert set(cells["sign_by_day"].values()) <= {1, -1}
    assert cells["sign_by_day"]["12/01"] == nav()["slope_sign_by_day"]["12/01"] == 1
    for c in cells["cells"].values():
        if "up_east" in c:
            assert abs(np.hypot(c["up_east"], c["up_north"]) - 1) < 0.01
            assert c["dir_src"] in ("주행", "지형 가정", "현장 확인")


def test_dorm_gaps_filled_with_blocks():
    """기숙사 출입구 앞 빈 구간은 보도블록 칸으로 채운다 (11/30 현장 확인)."""
    d = nav()
    nodes = {n["id"]: n for n in d["nodes"]}
    for e in d["entrances"]:
        if (e["building"] or "").startswith("송도학사"):
            assert e["target_m"] <= 15
    for n in nodes.values():
        if (n.get("fill_for") or "").startswith("송도학사"):
            assert n["surface"] == "blocks" and n["source"] == "블록 채움(미주행)"


def test_posco_marked_assist_needed():
    """포스코그린빌딩 앞은 보도가 없어 도움 필요로 표시한다. 길은 막지 않는다."""
    d = nav()
    posco = [e for e in d["entrances"] if e["building"] == "포스코그린빌딩"]
    assert posco and all(e.get("assist") for e in posco)
    assert all(not e.get("assist") for e in d["entrances"] if e["building"] != "포스코그린빌딩")
    assist_cells = [n for n in d["nodes"] if n.get("assist")]
    assert set(POSCO_ROAD_CELLS) - POSCO_ASSIST_EXEMPT_CELLS <= {n["parent"] for n in assist_cells}
    exempt = [n for n in d["nodes"] if n["parent"] in POSCO_ASSIST_EXEMPT_CELLS]
    assert {15570, 16157} <= {n["id"] for n in exempt}
    assert all(not n.get("assist") for n in exempt)
    assert all(n.get("fill_for") == "포스코그린빌딩" or
               (n["source"] == "주행" and n["parent"] in POSCO_ROAD_CELLS) for n in assist_cells)
