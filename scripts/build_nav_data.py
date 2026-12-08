"""휴대폰 길찾기 화면(index.html)이 읽는 데이터 한 파일을 만든다.

    python -m scripts.build_nav_data          # → nav-data.js, data/entrance_gaps.json

칸(노드): 5m 실측 칸에 캠퍼스 전체 OSM 지상 보행로의 통과 칸을 더한다.
  - 재질: 11/27·12/01 관측 CSV의 바퀴 앞 영역 재질을 칸 안에서 다수결로 정한다.
  - 경사: data/slope_cells.json (scripts.build_slope_cells). 크기와 오르막 방향
  - 편안함: data/comfort.geojson 2초 창 편안함 비용의 칸 중앙값 (1 = 11/27 실험 전체 보통).
    같은 재질의 중앙값을 먼저 쓰고, 그래도 값이 없는 칸에 길망 IDW를 적용한다.
간선: 기존 통행 칸을 유지하고 OSM 중심선이 연속으로 지나는 칸을 추가로 잇는다.
  새 보행로에서 건물·식재·벽·계단·차도를 빼고, 차도의 OSM 표시 횡단보도는 열어 둔다.
  실측과 현장 보정 통행로의 연결을 유지한다. 계단 연결은 보행 전용으로 남긴다.
표시: 통행 칸 주변을 상하좌우 한 칸 넓히고 동일한 마스크로 잘라 낸다.

주행 기록 없이 채운 칸 (경사는 비워 둔다. 화면에서 미측정 가정값 5.2%를 쓴다):
  - 송도학사 F·G, 포스코그린빌딩: 마지막 주행 칸에서 80m 안팎 떨어져 있어 OpenStreetMap 길(data/osm_highways.json)을
    따라 칸을 더한다.
  - 기숙사(송도학사) 출입구가 마지막 칸에서 15m 넘게 떨어져 있으면, 다른 건물을 가로지르지 않는 가장 가까운
    주행 칸에서 출입구까지 직선으로 칸을 더한다.
  - 기숙사 길은 보도블록으로 채운다(11/30 현장 확인). source = '블록 채움(미주행)'.
  - 포스코그린빌딩 앞은 도로(아스팔트)로 두고 assist = true. 보도가 확보되지 않아 차도를 지나야 하므로 휠체어는
    도움이 필요하다(11/30 현장 확인). 길은 막지 않고 화면에서 경고한다.

출입구: entrances/entrances.geojson의 출입구와 장소 전체. 칸 경계까지 가장 가까운 칸을 도착 칸으로 쓴다.
  도로로 채운 칸은 그 건물 출입구에만 쓴다(다른 건물 앞 빈 구간은 보도블록이라 주행 기록으로 채운다).
  30m 넘게 떨어진 곳은 data/entrance_gaps.json에 남긴다(현장에서 칸을 채울 목록).
"""
from __future__ import annotations

import csv
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely import LineString, get_parts, union_all

from navtools.campus_grid import load_campus_grid
from navtools.comfort_idw import fill_missing_comfort
from navtools.geo import haversine_m
from navtools.osm_footways import add_footways
from navtools.outdoor import OutdoorMap
from navtools.road_mask import crossing_lines, make_mask

ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = (ROOT / "data/observations_2026-11-27_v3_wheel_ahead.csv",
                ROOT / "data/observations_2026-12-01_supabase.csv")
SLOPE = ROOT / "data/slope_cells.json"
COMFORT = ROOT / "data/comfort.geojson"
ENTRANCES = ROOT / "entrances/entrances.geojson"
ROADS = ROOT / "data/osm_highways.json"
BUILDING_PATHS = ROOT / "data/osm_building_paths.json"
OUT = ROOT / "nav-data.js"
GAPS = ROOT / "data/entrance_gaps.json"
ROAD_FILL_BUILDINGS = ("송도학사 F", "송도학사 G", "포스코그린빌딩")
BUILDINGS = ROOT / "data/buildings.json"
DORM_PREFIX = "송도학사"
STAIR_REASON = "계단 · 보행 가능 · 휠체어 통행 불가"
ASSIST = {"포스코그린빌딩": "진입로에 보도가 확보되지 않아 차도를 지나야 해요. 휠체어는 도움이 필요해요 (11/30 현장 확인)."}
# 11/30 지도에 기록된 차도 구간. 주행 측정으로 채움 칸이 바뀌어도 도움 필요 표시는 유지한다.
POSCO_ROAD_CELLS = (3924, 3925, 3926, 4020, 4224, 4324, 4423, 4522, 4621, 4720, 4814, 4815, 4816,
                    4817, 4818, 4819, 4911, 4912, 4913, 4915, 4916, 4917, 5013, 5014, 5111, 5112)
# 현장 확인으로 도움 필요 표시를 해제한 기존 10m 구간.
POSCO_ASSIST_EXEMPT_CELLS = {3924, 4020}
FILL_SOURCE = {"blocks": "블록 채움(미주행)", "asphalt": "OSM 도로(미주행)"}
GAP_M = 30.0
NEAR_GAP_M = 15.0    # 화면이 경고를 띄우는 거리
SURFACE_KO = {"blocks": "보도블록", "asphalt": "아스팔트(빨간 길 포함)", "cement": "시멘트", "urethane": "우레탄",
              "soil_stone": "흙·돌", "other": "판석 등 기타"}


class Cells:
    def __init__(self):
        self.grid = load_campus_grid()
        self.grid.init_grid()
        self.pos = {c["grid_id"]: ij for ij, c in self.grid.grid.items()}
        self.outdoor = OutdoorMap(self.grid)
        self.shapes = {}

    def id_of(self, lat, lon):
        return self.grid.grid[self.grid.get_grid(lat, lon)]["grid_id"]

    def node(self, gid, *, mask=None, center=None):
        i, j = self.pos[gid]
        corners = self.grid.get_cell_corners(i, j)
        shape = self.outdoor.clip(corners, mask=mask, center=center)
        if shape is None:
            return None
        self.shapes[gid] = shape
        center = shape.centroid if center is None else center
        if not shape.contains(center):
            center = shape.representative_point()
        node = {"id": gid, "r": i, "c": j, "parent": self.parent_of(i, j),
                "center": self.outdoor.latlng(center.coords[0]),
                "corners": [self.outdoor.latlng(p) for p in list(shape.exterior.coords)[:-1]]}
        if shape.interiors:
            node["holes"] = [[self.outdoor.latlng(p) for p in ring.coords] for ring in shape.interiors]
        if self.outdoor.stairs.covers(self.outdoor.polygon(corners).centroid):
            node["wheelchair_blocked_reason"] = STAIR_REASON
        return node

    def parent_of(self, row, column):
        return (row // 2) * (self.grid.columns // 2) + column // 2 + 1

    def gap_m(self, lat, lon, n):
        """출입구에서 칸 n의 경계까지 거리."""
        return self.shapes[n["id"]].distance(self.outdoor.point((lat, lon)))


def road_path(roads, start, end):
    """OSM 길 꼭짓점 그래프에서 start → end([위도, 경도])에 가장 가까운 꼭짓점 사이 최단 경로."""
    key = lambda p: (round(p["lat"], 7), round(p["lon"], 7))
    adj = defaultdict(list)
    for w in roads["elements"]:
        if w["tags"].get("highway") == "steps":
            continue
        pts = [key(p) for p in w["geometry"]]
        for a, b in zip(pts, pts[1:]):
            d = haversine_m(a[1], a[0], b[1], b[0])
            adj[a].append((b, d)); adj[b].append((a, d))
    nearest = lambda q: min(adj, key=lambda v: haversine_m(q[1], q[0], v[1], v[0]))
    src, dst = nearest(start), nearest(end)
    dist, prev, heap = {src: 0.0}, {}, [(0.0, src)]
    while heap:
        c, u = heapq.heappop(heap)
        if u == dst:
            break
        if c > dist[u]:
            continue
        for v, d in adj[u]:
            if c + d < dist.get(v, float("inf")):
                dist[v], prev[v] = c + d, u
                heapq.heappush(heap, (c + d, v))
    if dst not in dist:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return [list(start)] + [list(p) for p in reversed(path)] + [list(end)]


def is_dorm(building):
    return (building or "").startswith(DORM_PREFIX)


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(p, q, a, b):
    d1, d2, d3, d4 = _orient(a, b, p), _orient(a, b, q), _orient(p, q, a), _orient(p, q, b)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def _inside(pt, poly):
    x, y, hit = pt[0], pt[1], False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def line_hits(p, q, poly):
    """선분 p-q([경도, 위도])가 건물 윤곽 poly와 겹치는지."""
    if _inside(p, poly) or _inside(q, poly) or _inside(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), poly):
        return True
    return any(_segments_cross(p, q, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))


def inside_m(p, q, poly, d, step_m=1.0):
    """선분 p-q 중 건물 윤곽 안에 들어가는 길이(m)."""
    k = max(2, int(d / step_m))
    pts = [(p[0] + (q[0] - p[0]) * i / k, p[1] + (q[1] - p[1]) * i / k) for i in range(k + 1)]
    return sum(_inside(pt, poly) for pt in pts) * d / k


def straight_fill(nodes, lat, lon, building, polys, max_m=90.0, own_m=12.0):
    """다른 건물을 가로지르지 않는 가장 가까운 주행 칸 중심에서 출입구까지의 직선.
    출입구 핀이 건물 윤곽 안쪽에 찍힌 경우가 있어, 목적 건물 안으로는 own_m까지만 들어가도 된다."""
    best = None
    for n in nodes.values():
        if n["source"] != "주행" or n.get("wheelchair_blocked_reason"):
            continue
        c = n["center"]
        d = haversine_m(c[1], c[0], lon, lat)
        if d > max_m or (best and d >= best[0]):
            continue
        p, q = (c[1], c[0]), (lon, lat)
        if any(inside_m(p, q, poly, d) > own_m if name == building else line_hits(p, q, poly) for name, poly in polys):
            continue
        best = (d, [c, [lat, lon]])
    return best[1] if best else None


def sample(line, step_m=2.0):
    for (a, b) in zip(line, line[1:]):
        n = max(1, int(haversine_m(a[1], a[0], b[1], b[0]) / step_m))
        for k in range(n + 1):
            yield a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n


def road_display_cells(cells, nodes, mask, excluded):
    """기존 길 옆 한 칸을 표시용으로 확장한다. 이 칸은 길망에 넣지 않는다."""
    expanded = {}
    for n in nodes.values():
        if n.get("wheelchair_blocked_reason"):
            continue
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = cells.grid.grid.get((n["r"] + dr, n["c"] + dc))
            if neighbor is None:
                continue
            gid = neighbor["grid_id"]
            if gid in nodes or gid in expanded or gid in excluded:
                continue
            cell = cells.node(gid, mask=mask)
            if cell is None:
                continue
            line = LineString([cells.outdoor.point(n["center"]), cells.outdoor.point(cell["center"])])
            if not line.relate_pattern(mask, "T********"):
                expanded[gid] = {key: cell[key] for key in ("id", "corners", "holes") if key in cell}
    return list(expanded.values())


def add_corrected_paths(cells, nodes, links, mask):
    """지도 검토에서 지정한 칸을 확인하고 보완 연결만 추가한다."""
    added, entrance_targets = 0, {}
    for correction in cells.outdoor.path_connections:
        entrance_id = correction.get("출입구 ID")
        if entrance_id:
            entrance_targets[entrance_id] = None
        ids = correction["칸"]
        pedestrian_only = correction.get("보행 전용", False)
        candidates = {gid: nodes.get(gid) or cells.node(gid, mask=mask) for gid in ids}
        if any(n is None or n.get("wheelchair_blocked_reason") for n in candidates.values()):
            continue
        connections = list(zip(ids, ids[1:]))
        for a, b in connections:
            ra, ca = cells.pos[a]
            rb, cb = cells.pos[b]
            line = LineString([cells.outdoor.point(candidates[gid]["center"]) for gid in (a, b)])
            if max(abs(ra - rb), abs(ca - cb)) != 1 or line.relate_pattern(mask, "T********"):
                break
        else:
            for gid, node in candidates.items():
                if gid not in nodes:
                    node["source"] = "보행로 보완(미주행)"
                    nodes[gid] = node
                    added += 1
            if pedestrian_only:
                for gid in ids[1:]:
                    nodes[gid]["wheelchair_blocked_reason"] = STAIR_REASON
            links.update(tuple(sorted(edge)) for edge in connections)
            if entrance_id:
                entrance_targets[entrance_id] = (ids[-1], ids[0] if pedestrian_only else ids[-1])
    return added, entrance_targets


def main() -> int:
    cells = Cells()
    surf = defaultdict(Counter)
    for path in OBSERVATIONS:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["latitude"] and r["longitude"]:
                    try:
                        gid = cells.id_of(float(r["latitude"]), float(r["longitude"]))
                    except ValueError:
                        continue
                    surf[gid][r["surface_label"] or "unknown"] += 1
    slope_payload = json.loads(SLOPE.read_text(encoding="utf-8"))
    if slope_payload.get("cell_size_m") != cells.grid.size:
        raise ValueError("현재 격자로 python -m scripts.build_slope_cells 를 먼저 실행하세요.")
    slope = {int(k): v for k, v in slope_payload["cells"].items()}
    comfort = defaultdict(list)
    comfort_payload = json.loads(COMFORT.read_text(encoding="utf-8"))
    comfort_reference = comfort_payload.get("properties", {}).get("reference")
    for f in comfort_payload["features"]:
        lon, lat = f["geometry"]["coordinates"][:2]
        try:
            comfort[cells.id_of(lat, lon)].append(f["properties"])
        except ValueError:
            pass

    nodes = {}
    for gid in sorted(set(surf) | set(slope)):
        node = cells.node(gid)
        if node is None:
            continue
        node["source"] = "주행"
        known = Counter({k: v for k, v in surf[gid].items() if k != "unknown"})
        if known:
            label, n = known.most_common(1)[0]
            node.update(surface=label, surface_share=round(n / sum(surf[gid].values()), 2), obs=sum(surf[gid].values()))
        if gid in slope:
            s = slope[gid]
            node.update(slope=s["slope_abs_median_pct"], slope_p90=s["slope_abs_p90_pct"], slope_n=s["slope_n"])
            if "up_east" in s:
                node.update(up=[s["up_east"], s["up_north"]], dir_src=s["dir_src"])
        if comfort[gid]:
            windows = comfort[gid]
            node.update(comfort=round(float(np.median([w["comfort_cost"] for w in windows])), 3),
                        comfort_n=len(windows), comfort_from="측정")
            # 실측 칸에서 지수와 센서값의 칸별 중앙값을 함께 보여 준다.
            for field in ("vertical_rms_mps2", "shocks_per_10m"):
                values = [w[field] for w in windows if isinstance(w.get(field), (int, float))]
                if values:
                    node[field] = round(float(np.median(values)), 3)
        nodes[gid] = node
    by_surface = defaultdict(list)
    for n in nodes.values():
        if n.get("comfort_from") == "측정" and "surface" in n:
            by_surface[n["surface"]].append(n["comfort"])
    surface_comfort = {k: round(float(np.median(v)), 3) for k, v in by_surface.items()}

    feats = json.loads(ENTRANCES.read_text(encoding="utf-8"))["features"]

    def nearest(lat, lon, building=None):
        """도로로 채운 칸은 그 칸을 채운 건물의 출입구만 쓴다. 다른 건물의 빈 구간은 보도블록이라 현장 주행으로 채운다."""
        candidates = sorted((cells.gap_m(lat, lon, n), n["id"]) for n in nodes.values()
                            if not n.get("wheelchair_blocked_reason") and
                            (n["source"] == "주행" or n.get("fill_for") == building))
        door = cells.outdoor.point((lat, lon))
        for gap, gid in candidates:
            line = LineString([door, cells.outdoor.point(nodes[gid]["center"])])
            if not line.relate_pattern(cells.outdoor.snap_obstacles, "T********"):
                return gap, gid
        return candidates[0]

    # 주행 기록 없는 구간 채우기: 도로(OSM)를 따라가거나, 기숙사는 직선으로. 기숙사는 보도블록, 나머지는 아스팔트
    roads = json.loads(ROADS.read_text(encoding="utf-8"))
    buildings = json.loads(BUILDINGS.read_text(encoding="utf-8"))["buildings"]
    polys = [(b["name"], [tuple(pt) for pt in b["outline"][:-1]]) for b in buildings
             if b.get("outline")]
    filled, fill_surface = {}, {}
    # 10m 현장 조사 범위를 같은 지리적 위치의 5m 칸에 적용한다.
    for gid, (r, c) in cells.pos.items():
        parent = cells.parent_of(r, c)
        if gid not in nodes and cells.outdoor.stairs.covers(cells.outdoor.polygon(cells.grid.get_cell_corners(r, c)).centroid):
            n = cells.node(gid)
            if n:
                n["source"] = "현장 확인"
                nodes[gid] = n
        if parent not in POSCO_ROAD_CELLS:
            continue
        if gid not in nodes:
            n = cells.node(gid)
            if n is None:
                continue
            n.update(source=FILL_SOURCE["asphalt"], surface="asphalt", fill_for="포스코그린빌딩")
            nodes[gid] = n
            filled["포스코그린빌딩"] = filled.get("포스코그린빌딩", 0) + 1
            fill_surface["포스코그린빌딩"] = "asphalt"
        if parent not in POSCO_ASSIST_EXEMPT_CELLS:
            nodes[gid]["assist"] = True
    for f in feats:
        p = f["properties"]
        building = p["building_name"]
        lon, lat = f["geometry"]["coordinates"][:2]
        gap, gid = nearest(lat, lon)
        line = None
        if building in ROAD_FILL_BUILDINGS and gap > GAP_M:
            line = road_path(roads, nodes[gid]["center"], [lat, lon])
        # 기숙사는 15m 넘게 떨어진 출입구를 모두 직선 보도블록으로 잇는다 (도로 경로가 없을 때 포함)
        if line is None and is_dorm(building) and gap > NEAR_GAP_M:
            line = straight_fill(nodes, lat, lon, building, polys)
        if line is None:
            continue
        surface = "blocks" if is_dorm(building) else "asphalt"
        added = 0
        for a, b in sample(line):
            try:
                cid = cells.id_of(a, b)
            except ValueError:
                continue
            if cid not in nodes:
                n = cells.node(cid)
                if n is None or n.get("wheelchair_blocked_reason"):
                    continue
                n.update(source=FILL_SOURCE[surface], surface=surface, fill_for=building)
                if building in ASSIST and n["parent"] not in POSCO_ASSIST_EXEMPT_CELLS:
                    n["assist"] = True
                if surface in surface_comfort:
                    n.update(comfort=surface_comfort[surface], comfort_from="재질 추정")
                nodes[cid] = n
                added += 1
        filled[building] = filled.get(building, 0) + added
        fill_surface[building] = surface

    # Y플라자 통로와 건물 사이의 실외 보행로를 OSM 중심선에 맞춰 채운다.
    footways = json.loads(BUILDING_PATHS.read_text(encoding="utf8"))["roads"]
    for passage in cells.outdoor.mapped_passages:
        footways.append({"centerline": passage["중심선"], "building": passage["건물"]})
    for footway in footways:
        for lat, lon in sample(footway["centerline"], step_m=1.0):
            try:
                gid = cells.id_of(lat, lon)
            except ValueError:
                continue
            if gid in nodes:
                continue
            n = cells.node(gid)
            if n is None or n.get("wheelchair_blocked_reason"):
                continue
            if cells.shapes[gid].distance(cells.outdoor.point((lat, lon))) > 0.03:
                continue
            if "building" in footway:
                n.update(source="OSM 보행통로(미주행)", fill_for=footway["building"])
            else:
                n.update(source="OSM 건물 사이 보행로(미주행)", osm_way=footway["osm_way"])
            nodes[gid] = n

    existing = set(nodes)
    bounds, carriageways, openings, road_stats = make_mask(cells.grid, roads["elements"])
    footway_mask = union_all([cells.outdoor.clip_mask, cells.outdoor.stairs.buffer(0.002), carriageways.buffer(0.002)])
    walkway_links, osm_ways = add_footways(cells, nodes, roads["elements"], bounds, footway_mask)
    corrected_cells, approach_targets = add_corrected_paths(cells, nodes, walkway_links, footway_mask)
    # 경사로 옆 미측정 OSM 칸을 지름길로 쓰지 않게 한다. 새 실측이 있으면 그 칸을 사용한다.
    excluded_osm = {
        gid for gid, way in cells.outdoor.unmeasured_osm_exclusions
        if gid in nodes and nodes[gid].get("osm_way") == way and nodes[gid].get("slope") is None
    }
    for gid in excluded_osm:
        del nodes[gid]
    existing.difference_update(excluded_osm)

    for n in nodes.values():
        if "comfort" not in n and n.get("surface") in surface_comfort:
            n.update(comfort=surface_comfort[n["surface"]], comfort_from="재질 추정")
    edges, pedestrian_only_edges = [], []
    at = {(n["r"], n["c"]): n for n in nodes.values()}
    for (r, c), n in at.items():
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            m = at.get((r + dr, c + dc))
            if m is None:
                continue
            pair = tuple(sorted((n["id"], m["id"])))
            if (n["id"] not in existing or m["id"] not in existing) and pair not in walkway_links:
                continue
            start, end = n["center"], m["center"]
            edge = [n["id"], m["id"], round(haversine_m(start[1], start[0], end[1], end[0]), 2)]
            includes_stairs = n.get("wheelchair_blocked_reason") or m.get("wheelchair_blocked_reason")
            if not includes_stairs and cells.outdoor.segment_clear(start, end):
                edges.append(edge)
            elif cells.outdoor.segment_clear(start, end, wheelchair=False):
                pedestrian_only_edges.append(edge)

    # 장애물로 나뉜 구간은 다른 길과 합치지 않는다.
    adjacency = defaultdict(list)
    for a, b, _ in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    remaining = set(nodes) - {gid for gid, n in nodes.items() if n.get("wheelchair_blocked_reason")}
    components = []
    while remaining:
        start = min(remaining)
        component, pending = {start}, [start]
        remaining.remove(start)
        while pending:
            current = pending.pop()
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    pending.append(neighbor)
        components.append(component)
    main_component = max(components, key=len)

    entrances, gaps = [], []
    for f in feats:
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        if p["id"] in approach_targets:
            approach = approach_targets[p["id"]]
            if approach is None or approach[1] not in main_component:
                raise ValueError(f"출입구 보완 접근로가 길망에 연결되지 않았습니다. {p['building_name']}")
            gid, _ = approach
            connector = LineString([cells.outdoor.point(nodes[gid]["center"]), cells.outdoor.point((lat, lon))])
            if connector.relate_pattern(footway_mask, "T********"):
                raise ValueError(f"출입구 보완 접근로가 장애물을 지납니다. {p['building_name']}")
            gap = cells.gap_m(lat, lon, nodes[gid])
        else:
            gap, gid = nearest(lat, lon, p["building_name"])
        end = nodes[gid]["center"]
        w = p.get("wheelchair") or {}
        e = {"id": p["id"], "kind": p["kind"], "building": p["building_name"], "name": p.get("entrance_name") or "",
             "lat": lat, "lon": lon, "recommended": w.get("recommended"), "reasons": w.get("reasons") or [],
             "stairs": p["stairs"]["state"], "stairs_count": p["stairs"]["amount"],
             "threshold": p["threshold_cm"]["state"], "threshold_cm": p["threshold_cm"]["amount"],
             "ramp": p["ramp"], "door": p["door_type"], "hours": p.get("opening_hours"), "note": p.get("note"),
             "assumed": p.get("assumed") or [], "photo": p.get("photo_file"), "recorded_at": (p.get("recorded_at") or "")[:10],
             "target": gid, "target_m": round(gap, 1),
             "outdoor_target_only": bool(nodes[gid].get("wheelchair_blocked_reason")) or not cells.outdoor.segment_clear(end, (lat, lon)),
             "pedestrian_outdoor_target_only": not cells.outdoor.segment_clear(end, (lat, lon), wheelchair=False),
             "outside_main_network": gid not in main_component}
        if p["building_name"] in ASSIST:
            e["assist"] = ASSIST[p["building_name"]]
        entrances.append(e)
        if gap > NEAR_GAP_M:
            gaps.append({k: e[k] for k in ("building", "name", "kind", "lat", "lon", "target", "target_m")} |
                        {"fill": "보도블록 칸 현장 주행 필요" if gap > GAP_M else "화면 경고만 (15~30m)"})
    gaps.sort(key=lambda g: -g["target_m"])

    fill_missing_comfort(nodes, edges)
    display = road_display_cells(cells, nodes, footway_mask, excluded_osm)
    crossings = []
    for way, line in crossing_lines(cells.grid, roads["elements"], bounds).items():
        crossing = line.intersection(openings.get(way, bounds))
        paths = [[cells.outdoor.latlng(point) for point in part.coords] for part in get_parts(crossing)
                 if part.geom_type == "LineString" and part.length > 0.1]
        if paths:
            crossings.append({"osm_way": way, "paths": paths})
    building_key = lambda name: "".join(name.casefold().split())
    entrance_buildings = {building_key(e["building"]): e["building"] for e in entrances if e["kind"] == "entrance"}
    building_outlines = [{"name": entrance_buildings[building_key(b["name"])],
                          "outline": [[lat, lon] for lon, lat in b["outline"]]}
                         for b in buildings if b.get("outline") and building_key(b["name"]) in entrance_buildings]
    data = {"generated_from": {"observations": [path.name for path in OBSERVATIONS], "slope": SLOPE.name, "comfort": COMFORT.name, "entrances": "entrances/entrances.geojson",
                               "roads": ROADS.name, "building_paths": BUILDING_PATHS.name},
            "cell_size_m": cells.grid.size, "slope_sign_by_day": slope_payload["sign_by_day"], "surface_ko": SURFACE_KO, "surface_comfort": surface_comfort,
            "comfort_reference": comfort_reference,
            "osm_footways": {"ways": osm_ways, "added_cells": len(nodes) - len(existing) - corrected_cells,
                             "crossing_openings": road_stats["crossing_openings"]},
            "walls": [{"name": wall["이름"], "centerline": wall["중심선"]} for wall in cells.outdoor.field_walls],
            "road_barriers": [[cells.outdoor.latlng(point) for point in line.coords] for line in cells.outdoor.road_barriers],
            "crossings": crossings,
            "building_outlines": building_outlines,
            "nodes": list(nodes.values()), "road_display_cells": display, "edges": edges, "pedestrian_only_edges": pedestrian_only_edges,
            "entrances": entrances}
    OUT.write_text("window.NAV_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    GAPS.write_text(json.dumps({"rule": f"마지막 칸(칸 경계)에서 {GAP_M:g}m 넘게 떨어진 출입구", "road_filled": filled, "fill_surface": fill_surface, "assist": ASSIST,
                                "remaining": [g for g in gaps if g["target_m"] > GAP_M],
                                "warn_15_30m": [g for g in gaps if g["target_m"] <= GAP_M]}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = Counter(n["source"] for n in nodes.values())
    print(f"칸 {len(nodes)}개 {dict(src)}, 간선 {len(edges)}개, 출입구·장소 {len(entrances)}곳")
    print(f"OSM 전체 보행로 {osm_ways}개에서 통행 칸 {len(nodes) - len(existing) - corrected_cells}개 추가, "
          f"보행로 보완 {corrected_cells}칸, 횡단보도 {road_stats['crossing_openings']}곳 개방, 표시용 확장 {len(display)}칸")
    print("채운 칸", {k: f"{v}칸 {fill_surface[k]}" for k, v in filled.items()})
    print("도움 필요 칸", sum(1 for n in nodes.values() if n.get("assist")))
    print("오르막 방향", dict(Counter(n.get("dir_src") for n in nodes.values() if "slope" in n)))
    far = [g for g in gaps if g["target_m"] > GAP_M]
    print(f"{GAP_M:g}m 넘는 곳 {len(far)}곳:", [(g["building"], g["name"], g["target_m"]) for g in far])
    print(f"15~{GAP_M:g}m {len(gaps) - len(far)}곳:", [(g["building"], g["name"], g["target_m"]) for g in gaps if g not in far])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
