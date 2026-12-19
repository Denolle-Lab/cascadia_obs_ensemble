"""Shared settings of the regional relocation (D-B232): model, anchor catalog and reach of each region."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/v4b_reloc_1219/code")
from r0_common import *
PR=O+"production/"; REGS=["AX","NK","GO"]; MODEL={"AX":"v0.5.2","NK":"v0.5.2","GO":"v0.5.3-B"}; ANCHOR={"AX":("mldd",2.,10e3),"NK":("hutchinson",10.,50e3),"GO":("gong",10.,50e3)}; REACH={"AX":5.,"NK":50.,"GO":30.}
km=lambda la,lo,a,b: np.hypot((np.asarray(la)-a)*111.2,(np.asarray(lo)-b)*111.2*np.cos(np.radians(a)))
