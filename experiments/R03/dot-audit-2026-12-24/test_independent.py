import unittest, tempfile, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from independent import *
class AuditTests(unittest.TestCase):
    def test_calendar(self):
        p=days();self.assertEqual([len(p[k]) for k in ["train","validation","holdout","new"]],[12,12,36,286])
        self.assertEqual(len(set(sum(p.values(),[]))),346)
    def test_units_and_boundaries(self):
        e=day_epoch("2026-01-01")
        sec=np.array([0,59,60,86399])
        for scale in (1000,1000000):
            got,u=seconds_for_day((e+sec)*scale+1,"2026-01-01")
            np.testing.assert_array_equal(got,sec);self.assertEqual(u,scale)
        with self.assertRaises(ValueError):seconds_for_day(np.array([(e+86400)*1000000]),"2026-01-01")
    def test_volume_sign_features(self):
        e=day_epoch("2026-01-01")
        d=dict(time=np.array([e,e,e+1,e+60])*1000000,qty=np.array([2.,.1,.2,1.]),price=np.array([100.,101.,102.,103.]),maker=np.array([False,True,True,True]))
        f,u=make_features(d,"2026-01-01")
        self.assertAlmostEqual(f.V.iloc[0],1.7/2.3);self.assertAlmostEqual(f.C.iloc[0],-1/3)
        self.assertEqual(f.active.iloc[0],2);self.assertEqual(f.n.iloc[0],3)
        self.assertEqual(f.V.iloc[1],-1);self.assertTrue(np.isnan(f.V.iloc[2]))
    def test_exact_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"x.zip"
            first=b"1,100,1,1,1,1767225600000000,false,true\n";second=b"2,100,1,2,2,1767225601000000,true,true\n"
            with zipfile.ZipFile(path,"w") as z:z.writestr("x.csv",first+first+second)
            d=raw(path);d,n=clean(d,path);self.assertEqual(n,1);self.assertEqual(len(d["id"]),2)
            with zipfile.ZipFile(path,"w") as z:z.writestr("x.csv",first+first.replace(b"100,1",b"101,1")+second)
            with self.assertRaises(AssertionError):clean(raw(path),path)
    def test_entry_exit(self):
        day="2026-01-01"; e=day_epoch(day)//60
        a=pd.DataFrame(dict(day=[day,day],minute=[0,1425]))
        p=pd.Series(np.arange(1440,dtype=float)+100,index=np.arange(e,e+1440))
        p.loc[e+12]=p.loc[e+2] # tie at 1-minute delay, +10
        g=clock_labels(a,p);self.assertEqual(g.r0.iloc[0],1);self.assertEqual(g.r1.iloc[0],0)
        self.assertEqual(g.r3.iloc[1],1)
        dropped=clock_labels(a,p.drop(e+12));self.assertTrue(np.isnan(dropped.r1.iloc[0]))
    def test_missing_endpoint_changes_retrospective_selection(self):
        a=pd.DataFrame(dict(day=["2026-01-01"]*3,minute=[100,104,113],r0=[1,1,1],r1=[-1,1,1],r3=[np.nan,1,1]))
        np.testing.assert_array_equal(a.loc[select_nonoverlap(a),"minute"],[100,113])
        eligible=a.dropna(subset=["r0","r1","r3"])
        np.testing.assert_array_equal(eligible.loc[select_nonoverlap(eligible),"minute"],[104])
    def test_exact_balance_is_not_directional(self):
        from exact_continuity import exact_minute_continuity
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"balance.zip"
            e=day_epoch("2026-01-01")*1000000
            rows=[f"1,100,0.1,1,1,{e},false,true",f"2,100,0.2,2,2,{e},false,true",f"3,100,0.3,3,3,{e},true,true",f"4,100,0.1,4,4,{e+1000000},false,true"]
            with zipfile.ZipFile(p,"w") as z:z.writestr("x.csv","\n".join(rows)+"\n")
            c,n,res=exact_minute_continuity(p,"2026-01-01");self.assertEqual(n,1);self.assertEqual(c[0],.5)
    def test_matching_and_tie(self):
        # One discord win, one discord loss and tie, matching cell control is 1/2;
        # unsupported discord must not enter matched P&L.
        g=pd.DataFrame(dict(day=["2026-01-01"]*6,cell=[0,0,0,0,0,1],against=[True,True,True,False,False,True],V=[1]*6,r1=[1,-1,0,1,-1,1]))
        r,mask,_=matched(g,1);self.assertEqual(r["n"],3);self.assertEqual(r["tie"],1)
        self.assertAlmostEqual(r["control"],.5);self.assertAlmostEqual(r["net"],-.2/3)
if __name__=="__main__":unittest.main()
