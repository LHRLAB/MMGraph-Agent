"""Local-only fallback for hdfs_io (HDFS not used in this project)."""

import os
import shutil


def copy(src, dst):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def exists(path):
    return os.path.exists(path)


def makedirs(path, exist_ok=True):
    os.makedirs(path, exist_ok=exist_ok)
