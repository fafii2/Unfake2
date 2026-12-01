"""Build backend/data/ph_gazetteer.json from PSA PSGC data via psgc.cloud API."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import httpx

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_PATH = DATA_DIR / "ph_gazetteer.json"

# Non-NCR Highly Urbanized Cities / Independent Component Cities whose PSGC code[:5]
# differs from their geographic province code.
HUC_PROVINCE_MAP = {
    "03301": "Pampanga",           # City of Angeles
    "03314": "Zambales",           # City of Olongapo
    "04312": "Quezon",             # City of Lucena
    "17315": "Palawan",            # City of Puerto Princesa
    "06310": "Iloilo",             # City of Iloilo
    "06302": "Negros Occidental",  # City of Bacolod
    "07306": "Cebu",               # City of Cebu
    "07311": "Cebu",               # City of Lapu-Lapu
    "07313": "Cebu",               # City of Mandaue
    "08316": "Leyte",              # City of Tacloban
    "09317": "Zamboanga del Sur",  # City of Zamboanga
    "09901": "Basilan",            # City of Isabela
    "10309": "Lanao del Norte",    # City of Iligan
    "10305": "Misamis Oriental",   # City of Cagayan De Oro
    "11307": "Davao del Sur",      # City of Davao
    "12308": "South Cotabato",     # City of General Santos
    "14303": "Benguet",            # City of Baguio
    "16304": "Agusan del Norte",   # City of Butuan
}


def _strip_city_prefix(name: str) -> str:
    clean = " ".join(name.split())
    if clean.lower().startswith("city of "):
        return clean[8:].strip()
    if clean.lower().endswith(" city"):
        return clean[:-5].strip()
    return clean


def _normalize_key(text: str) -> str:
    clean = re.sub(r"[^\w\s]", " ", text.casefold())
    return " ".join(clean.split())


def build() -> dict:
    with httpx.Client(timeout=20) as client:
        regions_raw = client.get("https://psgc.cloud/api/regions").json()
        provinces_raw = client.get("https://psgc.cloud/api/provinces").json()
        cities_muns_raw = client.get("https://psgc.cloud/api/cities-municipalities").json()

    regions = []
    region_by_prefix: dict[str, dict] = {}
    for reg in regions_raw:
        name = " ".join(reg["name"].split())
        code = reg["code"]
        aliases = [name]
        if code.startswith("13"):
            aliases.extend(["NCR", "Metro Manila", "National Capital Region", "Kalakhang Maynila"])
        entry = {"code": code, "name": name, "level": "region", "aliases": list(dict.fromkeys(aliases))}
        regions.append(entry)
        region_by_prefix[code[:2]] = entry

    provinces = []
    prov_by_prefix: dict[str, dict] = {}
    prov_by_name: dict[str, dict] = {}
    for prov in provinces_raw:
        name = " ".join(prov["name"].split())
        code = prov["code"]
        aliases = [name, f"{name} Province", f"Province of {name}"]
        if name.lower().startswith("cotabato"):
            aliases.append("North Cotabato")
        entry = {
            "code": code,
            "name": name,
            "level": "province",
            "region_code": region_by_prefix.get(code[:2], {}).get("code", ""),
            "aliases": list(dict.fromkeys(aliases)),
        }
        provinces.append(entry)
        prov_by_prefix[code[:5]] = entry
        prov_by_name[_normalize_key(name)] = entry

    cities_municipalities = []
    bare_name_counts: dict[str, list[str]] = defaultdict(list)

    for cm in cities_muns_raw:
        name = " ".join(cm["name"].split())
        code = cm["code"]
        cm_type = cm.get("type", "Mun")
        prefix5 = code[:5]
        parent_prov = prov_by_prefix.get(prefix5)
        if not parent_prov and prefix5 in HUC_PROVINCE_MAP:
            parent_prov = prov_by_name.get(_normalize_key(HUC_PROVINCE_MAP[prefix5]))

        parent_code = parent_prov["code"] if parent_prov else ("1300000000" if code.startswith("13") else "")
        parent_name = parent_prov["name"] if parent_prov else ("Metro Manila" if code.startswith("13") else "")
        reg_code = region_by_prefix.get(code[:2], {}).get("code", "")

        bare = _strip_city_prefix(name)
        aliases = [name]
        if cm_type == "City":
            aliases.extend([f"{bare} City", f"City of {bare}"])
            # Allow bare name for city unless it collides with a same-named province (Cebu, Cavite, Batangas, Iloilo, Davao, Tarlac, Quezon)
            if _normalize_key(bare) not in prov_by_name:
                aliases.append(bare)
        else:
            aliases.append(bare)

        if bare == "Quezon" and code == "1381300000":
            aliases = ["Quezon City", "QC"]
        if parent_name:
            aliases.append(f"{bare}, {parent_name}")
            aliases.append(f"{bare} {parent_name}")
            if cm_type == "City":
                aliases.append(f"{bare} City, {parent_name}")
                aliases.append(f"{bare} City {parent_name}")

        # Common Filipino/English spelling variants
        if bare.startswith("Santo "):
            aliases.append("Sto. " + bare[6:])
            aliases.append("Sto " + bare[6:])
        elif bare.startswith("Sto. "):
            aliases.append("Santo " + bare[5:])
        if bare.startswith("Santa "):
            aliases.append("Sta. " + bare[6:])
            aliases.append("Sta " + bare[6:])
        elif bare.startswith("Sta. "):
            aliases.append("Santa " + bare[5:])

        entry = {
            "code": code,
            "name": name,
            "bare_name": bare,
            "level": "city_mun",
            "type": cm_type,
            "parent_province_code": parent_code,
            "parent_province_name": parent_name,
            "region_code": reg_code,
            "aliases": list(dict.fromkeys(aliases)),
        }
        cities_municipalities.append(entry)
        bare_name_counts[_normalize_key(bare)].append(code)

    ambiguous_names = sorted(
        key for key, codes in bare_name_counts.items() if len(codes) > 1
    )

    payload = {
        "metadata": {
            "source": "Philippine Statistics Authority (PSA) PSGC via psgc.cloud API v1",
            "source_url": "https://psgc.cloud/api",
            "version": "psgc-cloud-v1",
            "retrieved_date": date.today().isoformat(),
            "counts": {
                "regions": len(regions),
                "provinces": len(provinces),
                "cities_municipalities": len(cities_municipalities),
            },
        },
        "regions": regions,
        "provinces": provinces,
        "cities_municipalities": cities_municipalities,
        "ambiguous_bare_names": ambiguous_names,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = build()
    print("Built ph_gazetteer.json:", data["metadata"]["counts"], "ambiguous:", len(data["ambiguous_bare_names"]))
