import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'SHA256SUMS.json').read_text());bad=[k for k,v in manifest.items() if not (root/k).is_file() or hashlib.sha256((root/k).read_bytes()).hexdigest()!=v]
if bad:raise SystemExit('FAIL: '+str(bad))
print(f'PASS: {len(manifest)} files verified; this is file integrity, not runtime acceptance.')
