from functools import lru_cache

from backend import vocabulary

KEY_RATE = "key_rate"
FX = "fx"
FOREIGN_TRADE = "foreign_trade"
SANCTIONS = "sanctions"
LABOR = "labor_market"
CONSUMER = "consumer_demand"
INFLATION = "inflation"
REAL_ESTATE = "real_estate"
PUBLIC_PROCUREMENT = "public_procurement"
LOGISTICS = "logistics"
ENERGY_TARIFFS = "energy_tariffs"
EXPORT = "export"
OIL_GAS = "commodities:oil_gas"
METALS = "commodities:metals"
AGRI = "commodities:agri"
GOLD = "commodities:gold"
IT_REGULATION = "it_regulation"
TOURISM = "tourism"
HEALTHCARE = "healthcare_regulation"
TAXES = "taxes"
REGULATION = "regulation"

MACRO = {key: entry["description"] for key, entry in vocabulary.load()["topics"].items()}


def industry(key):
    return f"industry:{key}"


def region(name):
    return f"region:{name}"


def country(name):
    return f"country:{name}"


@lru_cache(maxsize=None)
def industry_of(okved_code):
    if not okved_code:
        return None
    matches = [(len(prefix), key) for key, entry in vocabulary.load()["industries"].items()
               for prefix in entry["okved"] if okved_code.startswith(prefix)]
    return max(matches)[1] if matches else None


def industry_label(key):
    return vocabulary.load()["industries"][key]["name"] if key else None


def industry_factors(key):
    return vocabulary.load()["industries"][key]["factors"] if key else []


def industries():
    return [{"industry": key, "name": entry["name"], "okved": entry["okved"], "factors": entry["factors"]}
            for key, entry in vocabulary.load()["industries"].items()]
