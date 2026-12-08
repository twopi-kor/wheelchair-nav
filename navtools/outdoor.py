"""실외 격자와 통행 장애물. 모든 도형 연산의 단위는 미터다."""
import json
from pathlib import Path

import numpy as np
from shapely import LineString, Point, Polygon, get_parts, make_valid, union_all

from navtools.road_mask import make_mask, way_line

DATA = Path(__file__).resolve().parents[1] / "data"


class OutdoorMap:
    def __init__(self, grid):
        self.grid = grid
        buildings = json.loads((DATA / "buildings.json").read_text(encoding="utf8"))["buildings"]
        field = json.loads((DATA / "field_corrections.json").read_text(encoding="utf8"))
        self.path_connections = field.get("보완 보행 연결", [])
        self.unmeasured_osm_exclusions = {
            (gid, rule["OSM 길"])
            for rule in field.get("미측정 OSM 칸 제외", [])
            for gid in rule["칸"]
        }
        footprints = {b["id"]: make_valid(self.polygon([(lat, lon) for lon, lat in b["outline"]]))
                      for b in buildings if b.get("outline")}
        self.mapped_passages = []
        for passage in field.get("건물 아래 지상 통로", []):
            opening = self.passage_area(passage)
            for building_id in passage["건물 ID"]:
                footprints[building_id] = footprints[building_id].difference(opening)
            self.mapped_passages.append(passage)
        extra_footprints = []
        for mask in field.get("추가 건물 마스크", []):
            footprint = self.polygon(mask["경계"])
            passage = mask.get("통로")
            if passage:
                footprint = footprint.difference(self.passage_area(passage))
                self.mapped_passages.append(passage)
            extra_footprints.append(footprint)
        self.buildings = union_all([*footprints.values(), *extra_footprints])
        planting = json.loads((DATA / "planting_areas.json").read_text(encoding="utf8"))["areas"]
        self.planting_areas = union_all([self.polygon(area["outline"]) for area in planting])
        self.field_walls = field.get("현장 확인 벽", [])
        self.walls = union_all([LineString([grid.to_grid_offsets(*point) for point in wall["중심선"]]).buffer(
            wall["마스크 폭_m"] / 2, cap_style="flat") for wall in self.field_walls])
        protected_ways = set(field.get("횡단보도 외 차도 통과 제한", []))
        ways = json.loads((DATA / "osm_highways.json").read_text(encoding="utf8"))["elements"]
        _, self.protected_carriageway, self.protected_crossings, _ = make_mask(grid, ways, road_way_ids=protected_ways)
        self.road_barriers = [part for way in ways if way["id"] in protected_ways
                              for part in get_parts(way_line(grid, way).intersection(self.protected_carriageway))
                              if part.geom_type == "LineString" and part.length > 0.1]
        self.snap_obstacles = self.walls.union(self.protected_carriageway)
        self.outdoor_obstacles = union_all([self.buildings, self.planting_areas, self.snap_obstacles])
        self.slope_sign_overrides = field.get("경사 부호", {})
        self.uphill_sign = field.get("전체 오르막 부호", 1)
        if self.uphill_sign not in (-1, 1):
            raise ValueError("전체 오르막 부호는 -1 또는 1이어야 합니다.")
        self.stairs = self.polygon(field["계단"]["경계"])
        ramp = field["오르막"]
        self.ramp = self.polygon(ramp["경계"])
        lat, lon = np.subtract(ramp["기준 끝점"], ramp["기준 시작점"])
        vector = np.array([lon * grid.longitude_scale, lat * grid.latitude_scale])
        self.ramp_reference_direction = vector / np.linalg.norm(vector)
        self.barriers = self.outdoor_obstacles.union(self.stairs)
        # 출력 좌표를 반올림한 뒤에도 격자가 장애물 내부와 겹치지 않게 한다.
        self.clip_mask = self.outdoor_obstacles.buffer(0.002)

    def polygon(self, latlngs):
        return Polygon([self.grid.to_grid_offsets(*p) for p in latlngs])

    def point(self, latlng):
        return Point(self.grid.to_grid_offsets(*latlng))

    def passage_area(self, passage):
        line = LineString([self.grid.to_grid_offsets(*p) for p in passage["중심선"]])
        return line.buffer(passage["표시 폭_m"] / 2, cap_style="flat")

    def latlng(self, xy):
        return [round(v, 10) for v in self.grid.to_geographic(*xy)]

    def clip(self, corners, *, mask=None, center=None):
        square = self.polygon(corners)
        mask = self.clip_mask if mask is None else mask
        if not mask.intersects(square):
            return square
        parts = [p for p in get_parts(square.difference(mask))
                 if p.geom_type == "Polygon" and p.area > 0.001 and (center is None or p.covers(center))]
        # 분리된 조각 사이를 한 칸 내부의 통로로 연결하지 않는다.
        return max(parts, key=lambda p: p.area, default=None)

    def segment_clear(self, a, b, *, wheelchair=True):
        line = LineString([self.grid.to_grid_offsets(*a), self.grid.to_grid_offsets(*b)])
        obstacles = self.barriers if wheelchair else self.outdoor_obstacles
        return not line.relate_pattern(obstacles, "T********")
