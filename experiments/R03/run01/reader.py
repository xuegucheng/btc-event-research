from pathlib import Path
import time,zipfile,numpy as np,pyarrow.csv as csv,pyarrow as pa
def read(path):
    with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as f:
        table=csv.read_csv(f,read_options=csv.ReadOptions(autogenerate_column_names=True,use_threads=False),
              convert_options=csv.ConvertOptions(include_columns=["f0","f1","f2","f5","f6"],
              column_types={"f0":pa.int64(),"f1":pa.float64(),"f2":pa.float64(),"f5":pa.int64(),"f6":pa.bool_()}))
    return [c.to_numpy() for c in table.columns]
if __name__=="__main__":
    t=time.perf_counter()
    ids,p,q,us,m=read(Path("data/r03/2025-03-12.zip"))
    sec=us//1000000%86400
    a=np.bincount(sec,weights=q)
    print(len(p),np.sum(np.diff(ids)!=1),np.sum(a>0),time.perf_counter()-t,pa.__version__)
