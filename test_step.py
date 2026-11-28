"""Отладка одного шага на машине: python test_step.py hero"""
import asyncio
import sys
import time

import steps

PAYLOADS = {
    "hero": {"hero_look": "a fluffy orange tabby cat in a silver space suit with a transparent helmet",
             "style": "colorful 3D animated cartoon, soft cinematic lighting"},
}
step = sys.argv[1]
t = time.time()
r = asyncio.run(steps.STEPS[step](PAYLOADS[step], lambda m: print("  …", m, flush=True)))
print(f"STEP OK {step} {time.time() - t:.1f}s {r.get('files')}", flush=True)
