"""Classes, folder-name mapping and domain ids for the WBC cross-device study."""
CLASSES = ("neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil")

# folder name (lower-case, plural 's' stripped) -> class index. Matek (AML-Cytomorphology_LMU) codes included;
# NGB (band neutrophil) is merged into neutrophil, LYA (atypical lymphocyte) and all blast/immature codes are excluded.
FOLDER_MAP = {
    "neutrophil": 0, "lymphocyte": 1, "monocyte": 2, "eosinophil": 3, "basophil": 4,
    "ngs": 0, "ngb": 0, "lyt": 1, "mon": 2, "eos": 3, "bas": 4,
}

# domain ids stored in meta['hospital'] (name kept for compatibility with cam17 tools)
DOMAINS = {"raabin": 0, "pbc": 1, "matek": 2, "raabin_testb": 3, "lisc": 4}
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def folder_class(name):
    n = name.strip().lower()
    if n in FOLDER_MAP:
        return FOLDER_MAP[n]
    if n.endswith("s") and n[:-1] in FOLDER_MAP:
        return FOLDER_MAP[n[:-1]]
    return None
