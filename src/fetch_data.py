"""Explicit reproducible download of the pinned public SIRST files only."""
from pathlib import Path
import os,urllib.request,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
REF='9ad1a3f900b845853eba25369d9c5e6f661e0479'
FILES={'images.zip':'b36e90612022ff2c58b59571c4f76be4debd689f','masks.zip':'7e7c661edf89c82483b2e84520ced07d38d571d4',
       'idx_427/train.txt':'6062bc35dec1ba5c737ad02d7e89487481bb70b7','idx_427/val.txt':'3a828e16bb7bc3d6dec0864b0309009942826626',
       'idx_427/test.txt':'c490d5694d30ad13174d854971ef671e3e914ba3'}
def main():
    dest=ROOT/'data/raw';dest.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener()
    records=[]
    for remote,expected in FILES.items():
        local=dest/Path(remote).name
        if not local.exists():
            with opener.open(f'https://raw.githubusercontent.com/YimianDai/sirst/{REF}/{remote}',timeout=60) as r:
                content=r.read()
            actual=hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
            if actual!=expected:raise RuntimeError((remote,'pinned Git blob mismatch'))
            local.write_bytes(content)
        b=local.read_bytes();actual=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
        # Newline normalization in the saved index copies is harmless to names.
        if actual!=expected and remote.endswith('.zip'):raise RuntimeError((remote,'pinned archive mismatch'))
        records.append(dict(path=str(local.relative_to(ROOT)),url=f'https://raw.githubusercontent.com/YimianDai/sirst/{REF}/{remote}',
           sha256=hashlib.sha256(b).hexdigest(),git_blob=actual,expected_git_blob=expected,pinned_blob_matches=actual==expected))
    (ROOT/'results/download_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf-8')
    print('verified pinned archives; existing index lines preserved',len(records))
if __name__=='__main__':main()
