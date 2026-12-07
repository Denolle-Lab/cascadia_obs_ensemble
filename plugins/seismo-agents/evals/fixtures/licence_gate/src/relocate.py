"""Relocation driver (calls the external tomoDD binary)."""
import subprocess


def run(cfg):
    return subprocess.run([cfg['tomodd'], cfg['inp']], check=True)
