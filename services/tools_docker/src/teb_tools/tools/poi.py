"""POI search and geocoding: AMap (Gaode) Web Service API when AMAP_KEY is set, OpenStreetMap otherwise."""

import math
import threading
import time
from typing import Annotated, Literal

from pydantic import Field

from teb_tools.core import config
from teb_tools.core.errors import ToolError, require
from teb_tools.core.netcache import http_get
from teb_tools.core.registry import tool

AMAP = "https://restapi.amap.com"
NOMINATIM = "https://nominatim.openstreetmap.org"
PHOTON = "https://photon.komoot.io"
OVERPASS = "https://overpass-api.de/api/interpreter"

# ---------------------------------------------------------------------------- WGS-84 / GCJ-02 / BD-09
_A, _EE = 6378245.0, 0.00669342162296594323


def _outside_china(lon: float, lat: float) -> bool:
    return not (73.66 < lon < 135.05 and 3.86 < lat < 53.55)


def _transform_lat(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lon(x: float, y: float) -> float:
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lon: float, lat: float) -> tuple[float, float]:
    if _outside_china(lon, lat):
        return lon, lat
    dlat, dlon = _transform_lat(lon - 105.0, lat - 35.0), _transform_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = 1 - _EE * math.sin(radlat) ** 2
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (_A / sqrtmagic * math.cos(radlat) * math.pi)
    return lon + dlon, lat + dlat


def gcj02_to_wgs84(lon: float, lat: float) -> tuple[float, float]:
    """Iterative inverse (accuracy well below 1 m)."""
    if _outside_china(lon, lat):
        return lon, lat
    wlon, wlat = lon, lat
    for _ in range(10):
        glon, glat = wgs84_to_gcj02(wlon, wlat)
        wlon, wlat = wlon - (glon - lon), wlat - (glat - lat)
    return wlon, wlat


def gcj02_to_bd09(lon: float, lat: float) -> tuple[float, float]:
    z = math.sqrt(lon * lon + lat * lat) + 0.00002 * math.sin(lat * math.pi * 3000.0 / 180.0)
    theta = math.atan2(lat, lon) + 0.000003 * math.cos(lon * math.pi * 3000.0 / 180.0)
    return z * math.cos(theta) + 0.0065, z * math.sin(theta) + 0.006


def bd09_to_gcj02(lon: float, lat: float) -> tuple[float, float]:
    x, y = lon - 0.0065, lat - 0.006
    z = math.sqrt(x * x + y * y) - 0.00002 * math.sin(y * math.pi * 3000.0 / 180.0)
    theta = math.atan2(y, x) - 0.000003 * math.cos(x * math.pi * 3000.0 / 180.0)
    return z * math.cos(theta), z * math.sin(theta)


def convert(lon: float, lat: float, source: str, target: str) -> tuple[float, float]:
    if source == target:
        return lon, lat
    to_gcj = {"wgs84": wgs84_to_gcj02, "gcj02": lambda a, b: (a, b), "bd09": bd09_to_gcj02}[source]
    from_gcj = {"wgs84": gcj02_to_wgs84, "gcj02": lambda a, b: (a, b), "bd09": gcj02_to_bd09}[target]
    return from_gcj(*to_gcj(lon, lat))


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


# ----------------------------------------------------------------------------------------- providers
_osm_lock = threading.Lock()
_osm_last = [0.0]


def _osm_get(namespace: str, url: str, params: dict) -> dict | list:
    # Nominatim usage policy: at most one request per second. Cached replays skip the wait.
    with _osm_lock:
        wait = 1.1 - (time.monotonic() - _osm_last[0])
        if wait > 0 and config.NET_MODE != "replay":
            time.sleep(wait)
        reply = http_get(namespace, url, params, timeout=40)
        if reply.cache != "hit":
            _osm_last[0] = time.monotonic()
    if reply.status != 200:
        raise ToolError("UPSTREAM_ERROR", f"{url} returned HTTP {reply.status}")
    return reply.json()


def _amap_get(path: str, params: dict) -> dict:
    require(config.AMAP_KEY is not None, "AMAP_KEY is not configured; use provider=osm", "TOOL_FAILED")
    reply = http_get("poi_amap", f"{AMAP}{path}", {**params, "key": config.AMAP_KEY, "output": "JSON"},
                     timeout=20, redact_params=("key",))
    if reply.status != 200:
        raise ToolError("UPSTREAM_ERROR", f"AMap returned HTTP {reply.status}")
    payload = reply.json()
    if str(payload.get("status")) != "1":
        raise ToolError("UPSTREAM_ERROR", f"AMap error {payload.get('infocode')}: {payload.get('info')}")
    return payload


def _lonlat(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    try:
        lon, lat = (float(v) for v in str(text).split(","))
        return lon, lat
    except ValueError:
        return None


def _amap_poi(p: dict) -> dict:
    loc = _lonlat(p.get("location"))
    wgs = gcj02_to_wgs84(*loc) if loc else None
    return {
        "id": p.get("id") or None, "name": p.get("name"), "type": p.get("type"), "typecode": p.get("typecode"),
        "address": p.get("address") if isinstance(p.get("address"), str) else None,
        "province": p.get("pname") or None, "city": p.get("cityname") or None, "district": p.get("adname") or p.get("district") or None,
        "adcode": p.get("adcode") or None, "tel": p.get("tel") if isinstance(p.get("tel"), str) else None,
        "distance_m": float(p["distance"]) if p.get("distance") not in (None, "", []) else None,
        "location_gcj02": list(loc) if loc else None,
        "location_wgs84": [round(wgs[0], 7), round(wgs[1], 7)] if wgs else None,
    }


def _nominatim_poi(p: dict) -> dict:
    lon, lat = float(p["lon"]), float(p["lat"])
    return {
        "id": f"{p.get('osm_type', '')[:1].upper()}{p.get('osm_id')}", "name": p.get("name") or p.get("display_name", "").split(",")[0],
        "type": f"{p.get('category') or p.get('class')}:{p.get('type')}", "address": p.get("display_name"),
        "address_parts": p.get("address"), "location_wgs84": [lon, lat],
    }


_PROVIDER = Literal["auto", "amap", "osm"]


@tool("poi_search", """
Points of interest and geocoding on a real map service. provider=auto uses AMap (Gaode, best for China; returns
GCJ-02 coordinates plus converted WGS-84) when an API key is configured, otherwise OpenStreetMap (Photon,
Nominatim, Overpass; WGS-84).
ops:
- input_tips: autocomplete suggestions for a partial keyword (optionally biased to city/location).
- text_search: search POIs by keyword (and city).
- around_search: POIs matching keyword within radius_m of location.
- detail: full record for a POI id returned by a previous call.
- reverse_geocode: address and nearby context for a location.
- convert_coords: convert a location between wgs84 (GPS/EXIF), gcj02 (AMap/Tencent) and bd09 (Baidu). No network.
Locations are "lon,lat" strings; set coord_system for inputs (EXIF GPS is wgs84).
""", kind="network")
def poi_search(
    op: Annotated[Literal["input_tips", "text_search", "around_search", "detail", "reverse_geocode", "convert_coords"],
                  Field(description="Operation")],
    keywords: Annotated[str | None, Field(description="Keyword / partial name")] = None,
    city: Annotated[str | None, Field(description="City name or adcode to restrict/bias results")] = None,
    location: Annotated[str | None, Field(description="'lon,lat'")] = None,
    coord_system: Annotated[Literal["wgs84", "gcj02", "bd09"], Field(description="Coordinate system of `location`")] = "wgs84",
    target_coord_system: Annotated[Literal["wgs84", "gcj02", "bd09"], Field(description="convert_coords target")] = "gcj02",
    radius_m: Annotated[int, Field(ge=10, le=50000)] = 1000,
    poi_id: Annotated[str | None, Field(description="detail: id from a previous result")] = None,
    limit: Annotated[int, Field(ge=1, le=25)] = 10,
    provider: Annotated[_PROVIDER, Field(description="auto = amap if configured else osm")] = "auto",
) -> dict:
    point = _lonlat(location)
    if location is not None:
        require(point is not None, "location must be 'lon,lat'")
        require(-180 <= point[0] <= 180 and -90 <= point[1] <= 90, "location out of range (did you swap lat/lon?)")

    if op == "convert_coords":
        require(point is not None, "convert_coords needs location")
        lon, lat = convert(point[0], point[1], coord_system, target_coord_system)
        return {"input": {"location": list(point), "coord_system": coord_system},
                "output": {"location": [round(lon, 8), round(lat, 8)], "coord_system": target_coord_system},
                "shift_m": round(haversine_m(point[0], point[1], lon, lat), 2),
                "note": "offsets apply only inside mainland China; elsewhere coordinates are unchanged"}

    chosen = ("amap" if config.AMAP_KEY else "osm") if provider == "auto" else provider
    base = {"op": op, "provider": chosen}

    if chosen == "amap":
        gcj = convert(point[0], point[1], coord_system, "gcj02") if point else None
        gcj_text = f"{gcj[0]:.6f},{gcj[1]:.6f}" if gcj else None
        if op == "input_tips":
            require(bool(keywords), "input_tips needs keywords")
            payload = _amap_get("/v3/assistant/inputtips", {"keywords": keywords, "city": city, "location": gcj_text,
                                                            "datatype": "all"})
            tips = [_amap_poi(t) for t in payload.get("tips", [])[:limit]]
            return {**base, "coord_system": "gcj02", "results": tips}
        if op == "text_search":
            require(bool(keywords), "text_search needs keywords")
            payload = _amap_get("/v3/place/text", {"keywords": keywords, "city": city, "offset": limit, "page": 1,
                                                   "extensions": "base"})
            return {**base, "coord_system": "gcj02", "total": int(payload.get("count", 0)),
                    "results": [_amap_poi(p) for p in payload.get("pois", [])[:limit]]}
        if op == "around_search":
            require(gcj_text is not None, "around_search needs location")
            payload = _amap_get("/v3/place/around", {"location": gcj_text, "keywords": keywords, "radius": radius_m,
                                                     "offset": limit, "page": 1, "sortrule": "distance"})
            return {**base, "coord_system": "gcj02", "center_gcj02": list(gcj), "total": int(payload.get("count", 0)),
                    "results": [_amap_poi(p) for p in payload.get("pois", [])[:limit]]}
        if op == "detail":
            require(bool(poi_id), "detail needs poi_id")
            payload = _amap_get("/v3/place/detail", {"id": poi_id})
            pois = payload.get("pois", [])
            require(bool(pois), f"no POI with id {poi_id}", "INVALID_ARGS")
            return {**base, "coord_system": "gcj02", "result": {**_amap_poi(pois[0]), "business_area": pois[0].get("business_area")}}
        if op == "reverse_geocode":
            require(gcj_text is not None, "reverse_geocode needs location")
            payload = _amap_get("/v3/geocode/regeo", {"location": gcj_text, "extensions": "all", "radius": min(radius_m, 3000)})
            regeo = payload.get("regeocode", {})
            component = regeo.get("addressComponent", {})
            return {**base, "coord_system": "gcj02", "query_gcj02": list(gcj),
                    "formatted_address": regeo.get("formatted_address"),
                    "province": component.get("province"), "city": component.get("city") or None,
                    "district": component.get("district"), "township": component.get("township"),
                    "adcode": component.get("adcode"),
                    "nearby_pois": [_amap_poi(p) for p in regeo.get("pois", [])[:limit]]}

    # ------------------------------------------------------------------------------------ OpenStreetMap
    wgs = convert(point[0], point[1], coord_system, "wgs84") if point else None
    if op == "input_tips":
        require(bool(keywords), "input_tips needs keywords")
        params = {"q": f"{keywords} {city}" if city else keywords, "limit": limit}
        if wgs:
            params.update(lon=wgs[0], lat=wgs[1])
        payload = _osm_get("poi_osm_photon", f"{PHOTON}/api/", params)
        results = []
        for feature in payload.get("features", []):
            props, coords = feature.get("properties", {}), feature.get("geometry", {}).get("coordinates", [None, None])
            results.append({"id": f"{props.get('osm_type', '')}{props.get('osm_id')}", "name": props.get("name"),
                            "type": f"{props.get('osm_key')}:{props.get('osm_value')}",
                            "address": ", ".join(str(props[k]) for k in ("housenumber", "street", "district", "city", "state", "country") if props.get(k)),
                            "location_wgs84": coords})
        return {**base, "coord_system": "wgs84", "results": results}
    if op == "text_search":
        require(bool(keywords), "text_search needs keywords")
        payload = _osm_get("poi_osm_nominatim", f"{NOMINATIM}/search",
                           {"q": f"{keywords}, {city}" if city else keywords, "format": "jsonv2", "addressdetails": 1,
                            "limit": limit, "accept-language": "zh-CN,en"})
        return {**base, "coord_system": "wgs84", "results": [_nominatim_poi(p) for p in payload]}
    if op == "around_search":
        require(wgs is not None, "around_search needs location")
        name_filter = f'["name"~"{keywords.replace(chr(34), "")}",i]' if keywords else '["name"]'
        query = (f"[out:json][timeout:25];nwr(around:{radius_m},{wgs[1]},{wgs[0]}){name_filter};"
                 f"out center {max(limit * 3, 30)};")
        payload = _osm_get("poi_osm_overpass", OVERPASS, {"data": query})
        results = []
        for element in payload.get("elements", []):
            lat = element.get("lat", element.get("center", {}).get("lat"))
            lon = element.get("lon", element.get("center", {}).get("lon"))
            if lat is None:
                continue
            tags = element.get("tags", {})
            results.append({"id": f"{element['type'][:1].upper()}{element['id']}", "name": tags.get("name"),
                            "name_zh": tags.get("name:zh"), "name_en": tags.get("name:en"),
                            "type": next((f"{k}:{tags[k]}" for k in ("amenity", "shop", "tourism", "leisure", "railway", "highway", "building") if k in tags), None),
                            "address": " ".join(tags[k] for k in ("addr:city", "addr:street", "addr:housenumber") if k in tags) or None,
                            "opening_hours": tags.get("opening_hours"),
                            "location_wgs84": [lon, lat], "distance_m": round(haversine_m(wgs[0], wgs[1], lon, lat), 1)})
        results.sort(key=lambda r: r["distance_m"])
        return {**base, "coord_system": "wgs84", "center_wgs84": list(wgs), "total": len(results), "results": results[:limit]}
    if op == "detail":
        require(bool(poi_id) and poi_id[:1].upper() in "NWR", "detail needs an OSM id such as N123456 or W42")
        payload = _osm_get("poi_osm_nominatim", f"{NOMINATIM}/lookup",
                           {"osm_ids": poi_id.upper(), "format": "jsonv2", "addressdetails": 1, "extratags": 1, "namedetails": 1})
        require(bool(payload), f"no OSM object {poi_id}", "INVALID_ARGS")
        record = payload[0]
        return {**base, "coord_system": "wgs84", "result": {**_nominatim_poi(record), "extratags": record.get("extratags"),
                                                             "namedetails": record.get("namedetails")}}
    if op == "reverse_geocode":
        require(wgs is not None, "reverse_geocode needs location")
        payload = _osm_get("poi_osm_nominatim", f"{NOMINATIM}/reverse",
                           {"lat": wgs[1], "lon": wgs[0], "format": "jsonv2", "addressdetails": 1, "zoom": 18,
                            "accept-language": "zh-CN,en"})
        if "error" in payload:
            raise ToolError("UPSTREAM_ERROR", f"Nominatim: {payload['error']}")
        return {**base, "coord_system": "wgs84", "query_wgs84": list(wgs), "formatted_address": payload.get("display_name"),
                "address_parts": payload.get("address"), "matched": _nominatim_poi(payload)}
    raise ToolError("INVALID_ARGS", f"unknown op {op}")
