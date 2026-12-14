from pathlib import Path
import requests,concurrent.futures as cf
out=Path(__file__).resolve().parents[1]/'data/2mass'
out.mkdir(exist_ok=True,parents=True)
root='https://irsa.ipac.caltech.edu/'
links={'metadata.csv':root+'ibe/search/twomass/allsky/allsky?POS=282.0,-6.25&ct=csv',
'ji0120021.fits.gz':root+'ibe/data/twomass/allsky/allsky/990820s/s012/image/ji0120021.fits.gz',
'psc.tbl':root+'cgi-bin/Gator/nph-query?catalog=fp_psc&spatial=cone&radius=600&radunits=arcsec&objstr=282.058011%20-6.260596&outfmt=1&selcols=designation,ra,dec,j_m,j_snr,ph_qual,cc_flg,rd_flg'}
def fetch(name):
 if (out/name).exists():return
 r=requests.get(links[name],timeout=180);r.raise_for_status()
 if name.endswith('.tbl'):assert b'|       designation|' in r.content
 if name.endswith('.gz'):assert r.content.startswith(b'\x1f\x8b')
 print(name,len(r.content))
 (out/name).write_bytes(r.content)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,links))
