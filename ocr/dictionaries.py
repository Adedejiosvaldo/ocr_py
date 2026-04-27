"""
Domain dictionaries for Nigerian vehicle license OCR post-correction.

These sets/maps back the fuzzy-matching and validation logic in
`ocr.validators`.  Keep entries uppercase and space-free where possible
(plate prefixes, make tokens) so equality/fuzzy comparisons are cheap.
"""

from __future__ import annotations

KNOWN_COLORS: frozenset[str] = frozenset({
    "WHITE", "RED", "BLUE", "BLACK", "SILVER", "GREY", "GRAY", "GREEN",
    "YELLOW", "BROWN", "ORANGE", "PURPLE", "GOLD", "CUSTOM", "MAROON",
    "BEIGE", "CREAM", "PINK", "BRONZE", "CHAMPAGNE", "NAVY", "WINE",
})


KNOWN_MAKES: frozenset[str] = frozenset({
    "TOYOTA", "DAF", "HONDA", "NISSAN", "MERCEDES", "MERCEDES-BENZ",
    "LEXUS", "KIA", "HYUNDAI", "FORD", "MAZDA", "MITSUBISHI", "VOLVO",
    "MAN", "SCANIA", "IVECO", "PEUGEOT", "RENAULT", "SUZUKI", "ISUZU",
    "LANDROVER", "LAND ROVER", "BMW", "AUDI", "VOLKSWAGEN", "VW",
    "ACURA", "INFINITI", "JEEP", "CHEVROLET", "DODGE", "FIAT",
    "PORSCHE", "SUBARU", "TATA", "ASHOK LEYLAND", "HINO", "SINOTRUK",
    "HOWO", "SHACMAN", "DONGFENG", "FOTON", "JAC", "CHANGAN",
    "GEELY", "GREAT WALL", "INNOSON", "IVM",
})


KNOWN_VEHICLE_TYPES: frozenset[str] = frozenset({
    "TRUCK", "SEDAN", "SUV", "BUS", "VAN", "WAGON", "PICKUP",
    "COUPE", "HATCHBACK", "MINIBUS", "TRAILER", "MOTORCYCLE",
    "TRICYCLE", "TANKER", "LORRY", "SALOON", "JEEP", "ESTATE",
    "CONVERTIBLE", "TIPPER", "TRACTOR",
})


# Nigerian state code prefixes that commonly appear in the first 3 letters
# of a plate.  This is used only as a soft bonus on plate confidence - an
# unknown prefix is NOT rejected.
NG_PLATE_STATE_PREFIXES: frozenset[str] = frozenset({
    # Federal
    "FG", "FGN",
    # Lagos State — standard and older commercial formats
    # LSD / LS prefix: older Lagos commercial plates (e.g. LSD682YK)
    # FST / FS prefix: FRSC-issued commercial fleet plates (e.g. FST720YK)
    # SMK / SM: older Lagos format plates
    "LSD", "LS", "LSR", "LSA",
    "FST", "FS", "FSA", "FSB", "FSR",
    "SMK", "SM",
    # States (partial but representative set; add more as encountered).
    "LAG", "LND", "EPE", "IKJ", "IKD", "MUS", "APP", "KJA", "BDG", "AGL",
    "ABJ", "FCT", "GWA", "KUJ", "WUS",
    "KAN", "KNO", "KNK",
    "OYO", "IBD",
    "PHC", "RSH",
    "ENU", "ENG",
    "ABA", "ABS",
    "EKY", "EKI",
    "OND",
    "OGN", "OGS", "OGB",
    "EDO", "BEN",
    "DLT", "DTA", "WRR",
    "KWR", "KWA",
    "PLT", "JOS",
    "BAU",
    "GOM",
    "TRB", "TRA",
    "YOB", "DMT",
    "BOR", "MAI",
    "ADM",
    "NSR",
    "BNU", "BEN",
    "KAD", "KDS",
    "KTS", "KTN",
    "SOK",
    "ZMF",
    "ANA", "ANM",
    "IMO", "OWR",
    "CRS", "CAL",
    "AKW", "UYO",
    "KBS", "BRN",
    "NIG", "MIN",
    "OSN", "OSH",
})


# Make -> set of common models (uppercase, no internal spaces collapsed).
# Used only as a soft bonus: if OCR gives "HILUX" and make is TOYOTA, we
# lift model confidence.  Unknown model is NOT rejected.
MAKE_TO_MODELS: dict[str, frozenset[str]] = {
    "TOYOTA": frozenset({
        "HILUX", "COROLLA", "CAMRY", "HIACE", "AVENSIS", "HIGHLANDER",
        "RAV4", "LAND CRUISER", "LANDCRUISER", "PRADO", "SIENNA", "YARIS",
        "MATRIX", "VENZA", "SEQUOIA", "TUNDRA", "TACOMA", "4RUNNER",
        "FORTUNER", "COASTER", "DYNA", "PICNIC", "PREVIA",
    }),
    "HONDA": frozenset({
        "ACCORD", "CIVIC", "CRV", "CR-V", "PILOT", "ODYSSEY",
        "FIT", "JAZZ", "CITY", "HRV", "HR-V", "RIDGELINE", "PASSPORT",
    }),
    "NISSAN": frozenset({
        "ALTIMA", "SENTRA", "MAXIMA", "PATHFINDER", "ARMADA", "MURANO",
        "ROGUE", "XTERRA", "PATROL", "FRONTIER", "TITAN", "QASHQAI",
        "X-TRAIL", "XTRAIL", "JUKE", "PRIMERA", "NAVARA",
    }),
    "MERCEDES": frozenset({
        "C180", "C200", "C220", "C230", "C240", "C250", "C280", "C300",
        "E200", "E220", "E240", "E250", "E280", "E300", "E320", "E350",
        "S320", "S350", "S400", "S500", "S550",
        "ML320", "ML350", "ML500", "GLE", "GLK", "GLC", "GLS", "GL450",
        "SPRINTER", "VITO", "ACTROS", "AXOR", "ATEGO",
    }),
    "MERCEDES-BENZ": frozenset({
        "C180", "C200", "C220", "C250", "C300",
        "E200", "E240", "E250", "E300", "E350",
        "S350", "S400", "S500",
        "ML320", "ML350", "GLE", "GLK", "GLC", "GLS",
        "SPRINTER", "ACTROS", "AXOR", "ATEGO",
    }),
    "LEXUS": frozenset({
        "ES300", "ES330", "ES350", "GX460", "GX470", "LX470", "LX570",
        "RX300", "RX330", "RX350", "RX400", "RX450",
        "IS250", "IS300", "IS350", "LS430", "LS460",
    }),
    "KIA": frozenset({
        "RIO", "PICANTO", "CERATO", "OPTIMA", "SORENTO", "SPORTAGE",
        "CARENS", "CARNIVAL", "SOUL", "MOHAVE", "TELLURIDE",
    }),
    "HYUNDAI": frozenset({
        "ACCENT", "ELANTRA", "SONATA", "TUCSON", "SANTA FE", "SANTAFE",
        "I10", "I20", "I30", "GETZ", "VERNA", "CRETA", "KONA", "H100",
    }),
    "FORD": frozenset({
        "FOCUS", "FIESTA", "FUSION", "ESCAPE", "EDGE", "EXPLORER",
        "EXPEDITION", "F150", "F-150", "RANGER", "TRANSIT", "MUSTANG",
    }),
    "MAZDA": frozenset({
        "3", "6", "CX5", "CX-5", "CX7", "CX-7", "CX9", "CX-9",
        "MAZDA3", "MAZDA6", "DEMIO", "TRIBUTE",
    }),
    "MITSUBISHI": frozenset({
        "LANCER", "PAJERO", "OUTLANDER", "MONTERO", "L200", "CANTER",
        "SPACE WAGON", "GALANT", "ASX",
    }),
    "PEUGEOT": frozenset({
        "206", "207", "208", "301", "307", "308", "406", "407", "408",
        "508", "607", "806", "807", "2008", "3008", "5008", "PARTNER",
        "BOXER", "EXPERT",
    }),
    "VOLKSWAGEN": frozenset({
        "GOLF", "JETTA", "PASSAT", "POLO", "TIGUAN", "TOUAREG", "BEETLE",
        "TRANSPORTER", "CADDY", "AMAROK",
    }),
    "VW": frozenset({
        "GOLF", "JETTA", "PASSAT", "POLO", "TIGUAN", "TOUAREG",
        "TRANSPORTER", "CADDY", "AMAROK",
    }),
    "BMW": frozenset({
        "318", "320", "325", "328", "330", "520", "525", "528", "530",
        "535", "730", "740", "750", "X1", "X3", "X5", "X6", "X7",
    }),
    "DAF": frozenset({"XF", "CF", "LF", "XF105", "XF106", "XF95", "CF85"}),
    "MAN": frozenset({"TGX", "TGS", "TGA", "TGM", "TGL", "DIESEL"}),
    "SCANIA": frozenset({"P380", "P420", "R380", "R420", "R440", "R500"}),
    "IVECO": frozenset({"DAILY", "STRALIS", "TRAKKER", "EUROCARGO"}),
    "ISUZU": frozenset({"NPR", "NKR", "NQR", "FRR", "FSR", "GIGA", "DMAX", "D-MAX"}),
    "HINO": frozenset({"300", "500", "700", "FM", "FG", "FL"}),
    "HOWO": frozenset({"A7", "T7", "T5G", "ZZ3257", "SINOTRUK"}),
    "SHACMAN": frozenset({"F3000", "F2000", "X3000", "M3000"}),
    "INNOSON": frozenset({"IVM", "G5", "G6", "G80", "CAROUSEL", "FOX"}),
    "IVM": frozenset({"G5", "G6", "G80", "CAROUSEL", "FOX"}),
}


LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "owner_name": (
        "owner's name", "owners name", "owner name", "name of owner",
        "holder's name", "holder name", "owner", "name",
    ),
    "address": ("address", "addr"),
    "file_number": (
        "file no", "file number", "file#", "file num", "filenumber",
        # OCR variants commonly observed in the wild:
        "fie number", "fife number", "flle number", "fle number",
        "filenum", "fi1e number", "fl1e number",
    ),
    "registration_number": (
        "registration no", "registration number", "reg no", "reg number",
        "reg.", "registration", "regno",
    ),
    "engine_number": (
        "engine no", "engine number", "eng no", "eng. no", "engine#",
        "engine num",
    ),
    "chassis_number": (
        "chassis no", "chassis number", "chasis no", "chasis number",
        "vin", "frame no", "frame number", "chassis", "chasis",
    ),
    "vehicle_make": ("vehicle make", "make", "manufacturer"),
    "vehicle_type": ("vehicle type", "type", "body type"),
    "vehicle_model": ("vehicle model", "model"),
    "colour": ("vehicle colour", "vehicle color", "colour", "color"),
    "contact": ("phone", "contact", "gsm", "tel", "mobile", "telephone"),
    "engine_capacity": (
        "engine capacity", "capacity", "cc", "engine cap", "displacement",
    ),
    "license_fee": ("licence fee", "license fee", "licfee", "lic fee"),
    "sms_renewal_fee": (
        "sms renewal", "sms fee", "renewal fee", "smsf", "sms-f", "sms",
    ),
    "net_weight": (
        "net weight", "unladen weight", "unladen wt", "net wt", "tare weight",
    ),
    "load_weight": (
        "weight of load", "gross weight", "laden weight",
        "load weight", "max load",
    ),
    "persons": (
        "no of persons", "number of persons", "seating capacity",
        "persons to carry", "passengers", "seats",
    ),
    "evreg": ("evreg", "e-vreg", "evreg no", "e-vreg number", "evreg number"),
    "date_issued": ("date issued", "issue date", "date of issue", "issued"),
    "expiry_date": (
        "expiry date", "expire date", "expiration date",
        "valid until", "valid thru", "expiry",
    ),
    "old_reg": (
        "old reg", "old reg no", "previous reg",
        "former reg", "previous registration",
    ),
}
