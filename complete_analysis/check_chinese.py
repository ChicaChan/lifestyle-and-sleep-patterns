#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check for Chinese characters in notebook"""
import json
import re

with open('Sleep_Health_Analysis_Kaggle.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
chinese_found = []

for i, cell in enumerate(nb['cells']):
    content = ''.join(cell.get('source', []))
    matches = chinese_pattern.findall(content)
    if matches:
        chinese_found.append({
            'cell_id': cell.get('id', 'unknown'),
            'cell_index': i,
            'cell_type': cell.get('cell_type'),
            'chinese_text': matches[:3]  # Show first 3 matches
        })

if chinese_found:
    print(f'Found Chinese characters in {len(chinese_found)} cells:')
    for item in chinese_found:
        print(f"  Cell {item['cell_index']} ({item['cell_id']}): {item['chinese_text']}")
else:
    print('No Chinese characters found!')
    print('Notebook is fully in English.')

print(f'\nTotal cells checked: {len(nb["cells"])}')
