"""
Constants for Hybrid-RAG Medical Report Generation.

Centralized definition of disease labels and other constants.
"""

# CheXbert labels (14 disease categories)
CHEXBERT_LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Airspace Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

# Number of disease classes
NUM_DISEASE_CLASSES = len(CHEXBERT_LABELS)

# Label name aliases (for compatibility)
LABEL_NAMES = CHEXBERT_LABELS
