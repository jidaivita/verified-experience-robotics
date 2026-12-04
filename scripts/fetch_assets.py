"""Download the exact original CaP assets; weights and assets are not vendored."""
import hashlib,json,urllib.request,zipfile,io
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'reference';out=r/'assets';out.mkdir(exist_ok=True)
for a in json.loads((r/'asset_manifest.json').read_text())['assets']:
    print('Fetching',a['name'],flush=True)
    with urllib.request.urlopen(a['url'],timeout=90) as response:data=response.read()
    assert hashlib.sha256(data).hexdigest()==a['sha256'],a['name']+' checksum mismatch'
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.infolist():
            p=Path(member.filename)
            assert not p.is_absolute() and '..' not in p.parts
        z.extractall(out)
print('Asset hashes verified')
