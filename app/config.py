"""Config loader - single YAML source of tunables, read once into CFG.

Access with dotted keys:  CFG["lidar"]["range_max"]  or  cfg_get("lidar.range_max").
Paths in the YAML are relative to the PROJECT ROOT (one level above app/).
"""
import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

with open(_CFG_PATH) as f:
    CFG = yaml.safe_load(f)


def cfg_get(dotted, default=None):
    node = CFG
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def abspath(rel):
    """Resolve a config path (relative to project root) to an absolute path."""
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
