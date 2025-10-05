#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json

with open('Sleep_Health_Analysis_Kaggle.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
print(f"Nbformat: {nb['nbformat']}.{nb.get('nbformat_minor', 0)}")

missing_ids = []
for i, cell in enumerate(nb['cells']):
    if 'id' not in cell:
        missing_ids.append(i)
        print(f"Cell {i} missing id")

if not missing_ids:
    print("\nAll cells have IDs: YES")
    print("\nFirst 5 cell IDs:")
    for i in range(min(5, len(nb['cells']))):
        print(f"  Cell {i}: {nb['cells'][i].get('id', 'NONE')}")
else:
    print(f"\nCells missing IDs: {missing_ids}")
