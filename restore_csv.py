from pathlib import Path
import csv,gzip,shutil,hashlib
root=Path(__file__).resolve().parent
for r in csv.DictReader((root/'FILE_INVENTORY.csv').open(encoding='utf-8-sig')):
 if r['storage']!='gzip':continue
 p=root/r['repository_path'];out=p.with_suffix('')
 if not out.exists():
  with gzip.open(p,'rb') as a,out.open('wb') as b:shutil.copyfileobj(a,b)
 with out.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256'],out
print('All CSV files verified.')
