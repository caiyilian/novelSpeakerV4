# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

path = r'E:\projects\novelSpeakerV4\backup_run.py'

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

replacements = [
    ('\u23ed\ufe0f  \u4fdd\u7559', '[保留]'),
    ('\u2705 \u5df2\u79fb\u52a8', '[已移动]'),
    ('\u274c data/ \u76ee\u5f55\u4e0d\u5b58\u5728', 'data/ 目录不存在'),
    ('\U0001f389 \u5907\u4efd\u5b8c\u6210', '备份完成'),
]

for old, new in replacements:
    if old in content:
        content = content.replace(old, new)
        print(f'Replaced: {old!r} -> {new!r}')

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')
