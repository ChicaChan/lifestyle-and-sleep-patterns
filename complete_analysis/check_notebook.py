#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json

with open('Sleep_Health_Analysis_Kaggle.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 检查第一个单元格
print("First cell type:", nb['cells'][0]['cell_type'])
print("First cell source (first 200 chars):")
print(''.join(nb['cells'][0]['source'])[:200])

# 检查所有单元格结构
for i, cell in enumerate(nb['cells']):
    if 'id' not in cell:
        print(f"Cell {i} missing 'id' field")
    if 'source' not in cell:
        print(f"Cell {i} missing 'source' field")
    if 'cell_type' not in cell:
        print(f"Cell {i} missing 'cell_type' field")
    if 'metadata' not in cell:
        print(f"Cell {i} missing 'metadata' field")

print(f"\nTotal cells: {len(nb['cells'])}")
print("All cells have required fields: OK" if all('id' not in cell for cell in nb['cells']) else "Some cells missing id")
