"""Catalog vocabulary shared by the app and the offline pipeline.

The values are the catalog's own Spanish labels: they are compared against the snapshot.
"""

# Thesis roles, from the most to the least direct.
ROLES = ["Director 1", "Director 2", "Comité tutorial"]
# OpenAlex work types never shown: there the author of a dissertation is usually the student.
HIDDEN_WORK_TYPES = ["dissertation"]
