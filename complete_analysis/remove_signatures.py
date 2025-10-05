#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量清除所有文件中的署名信息
"""
import os
import re

# 定义需要删除的署名模式
SIGNATURE_PATTERNS = [
    # 中文署名
    r'作者[：:]\s*Claude.*',
    r'作者[：:]\s*Data Science Team.*',
    r'分析师[：:]\s*Claude.*',
    r'执行人[：:]\s*Claude.*',
    r'检查人员[：:]\s*Claude.*',
    r'质量检查人员[：:]\s*Claude.*',
    r'项目负责人[：:]\s*Claude.*',
    r'生成工具[：:]\s*Claude.*',
    r'报告生成[：:]\s*Claude.*',
    r'报告编写[：:]\s*Claude.*',
    r'主要开发[：:]\s*Claude.*',
    r'特征工程负责人[：:]\s*Claude.*',
    r'验证人[：:]\s*Claude.*',
    r'\*本报告由Claude.*自动生成\*',

    # 英文署名
    r'Author[：:]\s*Claude.*',
    r'Author[：:]\s*Data Science Team.*',
    r'Analyst[：:]\s*Claude.*',
    r'\*\*Author\*\*[：:]\s*Data Science Team',
    r'\*\*作者\*\*[：:]\s*Data Science Team',
    r'\*\*作者\*\*[：:]\s*Claude Data Analysis Assistant',

    # 完整行署名
    r'^作者：.*Claude.*$',
    r'^Author:.*$',
    r'^##\s*作者信息.*',
    r'^质量检查执行者[：:].*Claude.*$',
    r'项目负责人[：:]\s*Data Science Team',
    r'\*\*分析团队\*\*[：:]\s*Data Science Team',
]

# 需要完全删除的独立行
LINES_TO_REMOVE = [
]

def clean_file(filepath):
    """清除单个文件中的署名"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        original_content = content
        modified = False

        # 删除匹配模式的行
        lines = content.split('\n')
        cleaned_lines = []

        for line in lines:
            # 检查是否是需要完全删除的行
            should_remove = False
            for remove_line in LINES_TO_REMOVE:
                if remove_line in line:
                    should_remove = True
                    modified = True
                    break

            # 检查是否匹配删除模式
            if not should_remove:
                for pattern in SIGNATURE_PATTERNS:
                    if re.search(pattern, line, re.IGNORECASE):
                        should_remove = True
                        modified = True
                        break

            if not should_remove:
                cleaned_lines.append(line)

        if modified:
            new_content = '\n'.join(cleaned_lines)

            # 清理多余的空行（最多保留2个连续空行）
            new_content = re.sub(r'\n\n\n+', '\n\n', new_content)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)

            return True, filepath

        return False, None

    except Exception as e:
        return False, f"Error: {filepath} - {str(e)}"

def main():
    """主函数"""
    base_dir = '.'
    extensions = ['.py', '.md']

    modified_files = []
    error_files = []

    # 遍历所有文件
    for root, dirs, files in os.walk(base_dir):
        # 跳过特殊目录
        if '.git' in root or '__pycache__' in root:
            continue

        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                filepath = os.path.join(root, file)
                modified, info = clean_file(filepath)

                if modified:
                    if isinstance(info, str) and info.startswith('Error'):
                        error_files.append(info)
                    else:
                        modified_files.append(info)

    # 输出结果
    print(f'Total files processed: {len(modified_files) + len(error_files)}')
    print(f'Modified files: {len(modified_files)}')

    if modified_files:
        print('\nModified files:')
        for f in modified_files[:10]:  # 只显示前10个
            print(f'  - {f}')
        if len(modified_files) > 10:
            print(f'  ... and {len(modified_files) - 10} more')

    if error_files:
        print(f'\nErrors: {len(error_files)}')
        for e in error_files:
            print(f'  - {e}')

    print('\n✓ Signature removal complete!')

if __name__ == '__main__':
    main()
