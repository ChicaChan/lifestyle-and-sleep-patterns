#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证Jupyter Notebook文件"""
import json

try:
    with open('Sleep_Health_Analysis_Kaggle.ipynb', 'r', encoding='utf-8') as f:
        notebook = json.load(f)

    print('JSON format: OK')
    print(f'Total cells: {len(notebook["cells"])}')
    print(f'Nbformat: {notebook["nbformat"]}.{notebook["nbformat_minor"]}')

    # 统计单元格类型
    markdown_cells = sum(1 for c in notebook['cells'] if c['cell_type'] == 'markdown')
    code_cells = sum(1 for c in notebook['cells'] if c['cell_type'] == 'code')

    print(f'Markdown cells: {markdown_cells}')
    print(f'Code cells: {code_cells}')

    # 检查代码单元格是否都有错误处理
    code_with_try = 0
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            if 'try:' in source or 'if not data.empty' in source:
                code_with_try += 1

    print(f'Code cells with error handling: {code_with_try}/{code_cells}')
    print('\nNotebook validation: SUCCESS')

except json.JSONDecodeError as e:
    print(f'JSON ERROR: {e}')
except Exception as e:
    print(f'ERROR: {e}')
