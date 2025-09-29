import pathlib, sys, yaml, json, os
import importlib

mod = importlib.import_module('config_loader')
print('module file:', mod.__file__)
root = pathlib.Path(mod.__file__).parent
cfg = root / 'config.yaml'
print('cfg path:', cfg)
print('exists:', cfg.exists())
if cfg.exists():
    try:
        b = cfg.read_bytes()
        print('size:', len(b))
        txt = b.decode('utf-8', errors='replace')
        print('head:', txt[:200].replace('\n','\\n'))
        data = yaml.safe_load(txt)
        print('yaml type:', type(data).__name__)
        print('yaml keys:', list(data.keys()) if isinstance(data, dict) else None)
    except Exception as e:
        print('read error:', e)
else:
    print('config.yaml missing at', cfg)

print('load_config(force=True):', mod.load_config(force=True))
