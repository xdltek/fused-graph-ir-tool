#!/usr/bin/env python3
"""Executable CLI checks; never construct a device or launch graph work."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument('--tool', type=Path, required=True)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--ut', type=Path, required=True)
a = p.parse_args()
with tempfile.TemporaryDirectory(prefix='fgt-cli-') as tmp:
    tmp = Path(tmp)

    def invoke(binary, *args, success=True, contains=None):
        r = subprocess.run([str(binary), *args], cwd=tmp, capture_output=True, text=True, timeout=10)
        text = r.stdout + r.stderr
        assert (r.returncode == 0) == success, (binary, args, r.returncode, text)
        if contains:
            assert contains in text, (binary, args, text)
        return text

    helps = [invoke(binary, '--help') for binary in (a.tool, a.run, a.ut)]
    assert len(set(helps)) == 3
    assert 'fused-native' not in helps[1] and '--variants' not in helps[1]
    assert '--variant' not in helps[2] and '--level' not in helps[2]
    for binary in (a.tool, a.run, a.ut):
        assert invoke(binary) == invoke(binary, '-h') == invoke(binary, '--help')
    invoke(a.tool, 'export', '--help', contains='--variants')
    invoke(a.tool, 'run', '--help', contains='fused-native')
    invoke(a.tool, 'compare', '--help', contains='baseline-native')
    for variant in ('fused-native', 'baseline-native'):
        # Must reject the role-incompatible variant before inspecting this path.
        invoke(a.run, '--package', '/nonexistent-fgt-cli-package', '--variant', variant,
               success=False, contains='cli: Invalid --variant')
    invoke(a.run, 'export', success=False, contains='cli: Unexpected argument export')
    invoke(a.run, '--variants', 'all', success=False, contains='not supported')
    invoke(a.ut, '--variant', 'fused-ir', success=False, contains='not supported')
    invoke(a.tool, 'compare', '--variant', 'fused-ir', success=False, contains='not supported')
    invoke(a.tool, 'export', '--variant', 'fused-ir', success=False, contains='not supported')
    for variant in ('fused-ir', 'baseline-ir'):
        text = invoke(a.run, '--package', '/nonexistent-fgt-cli-package', '--variant', variant,
                      success=False)
        assert not text.startswith('cli:'), text
    # Build roles must remain correct after renaming or symlinking executables.
    for binary, expected in ((a.run, helps[1]), (a.ut, helps[2])):
        renamed = tmp / (binary.name + '-renamed')
        renamed.symlink_to(binary.resolve())
        assert invoke(renamed, '--help') == expected
        if binary == a.run:
            invoke(renamed, '--variant', 'fused-native', success=False, contains='cli: Invalid --variant')
print('Distinct executable help, subcommand help, early rejection and renamed binary roles PASS')
